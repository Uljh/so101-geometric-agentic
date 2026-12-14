"""Standalone Real-Robot Policy Evaluator for SO-101 (ACT / Diffusion Policy / SmolVLA).

Features:
  - Supports ACT Temporal Ensembling (--temporal-ensemble 0.01) without retraining!
  - Always starts from exact training frame-0 rest pose (VLA_REST_START_NORM) to avoid OOD start bias.
  - Native Tkinter dual-view GUI (TOP + WRIST) with [s] swap cameras, [h] fold rest pose,
    [Space] start trial, [e] stop early, [y]/[n] score & archive _success/_fail MP4s.
  - Saves trial_results.jsonl and 评测汇总.txt into ./eval_result\.

Example (ACT 20k with Temporal Ensembling):
  python hand_eye/08_eval_policy_standalone.py \
      --model-dir /path/to/act_pretrained_model \
      --temporal-ensemble 0.01 --trials 10 --seconds 22
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import time
import cv2
import numpy as np

SO101_ROOT = Path(os.environ.get("SO101_ROOT", str(Path(__file__).resolve().parent.parent)))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_LEROBOT_CALIBRATION", str(Path.home() / ".cache/huggingface/lerobot/calibration"))

import torch  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: E402
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
from lerobot.utils.control_utils import predict_action  # noqa: E402

from config import open_camera  # noqa: E402
from gui_window import TkVideoWindow  # noqa: E402
from primitives import GRIP_OPEN, GeometricPrimitives  # noqa: E402
from robot_io import SafeSO101Arm  # noqa: E402

TASK_TEXT = "Pick up the sponge and place it into the pen holder."
# Exact frame-0 rest start pose measured from 50 training demos:
VLA_REST_START_NORM = np.array([-3.7, -99.2, 97.8, 73.0, -1.4, 1.8], dtype=float)

POLICY_CLASSES = {
    "act": ACTPolicy,
    "diffusion": DiffusionPolicy,
    "smolvla": SmolVLAPolicy,
}


def load_policy(model_dir: Path, temporal_ensemble: float | None, n_action_steps: int | None):
    print(f"Loading policy from {model_dir} ...", flush=True)
    torch.set_num_threads(8)
    cfg = PreTrainedConfig.from_pretrained(model_dir, local_files_only=True)
    ptype = cfg.type
    if ptype not in POLICY_CLASSES:
        raise ValueError(f"Unsupported policy type: {ptype}")

    if ptype == "act":
        if temporal_ensemble is not None:
            cfg.temporal_ensemble_coeff = float(temporal_ensemble)
            cfg.n_action_steps = 1
        elif n_action_steps is not None:
            cfg.temporal_ensemble_coeff = None
            cfg.n_action_steps = int(n_action_steps)
    elif n_action_steps is not None and hasattr(cfg, "n_action_steps"):
        cfg.n_action_steps = int(n_action_steps)

    policy_cls = POLICY_CLASSES[ptype]
    policy = policy_cls.from_pretrained(model_dir, config=cfg, local_files_only=True, strict=True)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(model_dir),
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    info = f"type={ptype}"
    if ptype == "act":
        info += f", chunk_size={policy.config.chunk_size}, n_action_steps={policy.config.n_action_steps}, TE={policy.config.temporal_ensemble_coeff}"
    elif ptype == "diffusion":
        info += f", horizon={policy.config.horizon}, n_action_steps={policy.config.n_action_steps}, backbone={policy.config.vision_backbone}, pretrained={policy.config.pretrained_backbone_weights}"
    print(f"Loaded on CUDA cleanly! ({info})", flush=True)
    return policy, pre, post, info


def compose_side_by_side(top_bgr: np.ndarray, wrist_bgr: np.ndarray, banner: str, banner_color=(40, 140, 220)) -> np.ndarray:
    t = top_bgr.copy()
    w = wrist_bgr.copy()
    cv2.putText(t, "TOP", (10, 466), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(w, "WRIST", (10, 466), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    combined = np.hstack([t, w])
    cv2.rectangle(combined, (0, 0), (1280, 34), (20, 20, 20), -1)
    cv2.rectangle(combined, (0, 0), (10, 34), banner_color, -1)
    cv2.putText(combined, banner[:115], (18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return combined


def write_summary(out_dir: Path, records: list[dict], args, policy_info: str):
    n = len(records)
    if n == 0:
        return
    ok_cnt = sum(1 for r in records if r["success"])
    lines = [
        f"SO-101 Standalone Policy Evaluation Summary ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})",
        "=" * 72,
        f"Model  : {args.model_dir}",
        f"Config : {policy_info}",
        f"Trials : {n} | Budget: {args.seconds}s | StartPose: Exact Training Frame-0 Rest",
        "-" * 72,
        f"Total Task Success : {ok_cnt}/{n} ({ok_cnt/n*100:.1f}%)",
        "-" * 72,
        "Per-Trial Breakdown:",
    ]
    for r in records:
        lines.append(
            f"  Trial {r['trial']:02d}: success={r['success']} | duration={r['duration_s']:.1f}s | "
            f"steps={r['steps']} | avg_hz={r['avg_hz']:.1f} | video={r['video']}"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "评测汇总.txt").write_text(text, encoding="utf-8")
    print("\n" + text, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Standalone SO-101 Policy Evaluator (ACT / Diffusion / SmolVLA)")
    parser.add_argument("--model-dir", required=True, help="Path to pretrained_model directory")
    parser.add_argument("--label", default="", help="Custom run folder label (optional)")
    parser.add_argument("--temporal-ensemble", type=float, default=None, help="ACT temporal_ensemble_coeff (e.g. 0.01; auto sets n_action_steps=1)")
    parser.add_argument("--n-action-steps", type=int, default=None, help="Override n_action_steps (ignored if --temporal-ensemble is set)")
    parser.add_argument("--trials", type=int, default=10, help="Number of trials")
    parser.add_argument("--seconds", type=float, default=22.0, help="Max rollout duration per trial (s)")
    parser.add_argument("--max-step-delta", type=float, default=25.0, help="Per-step safety clip in norm units (prevents violent jumps)")
    parser.add_argument("--top-cam", type=int, default=None, help="Override TOP camera index (default from hand-eye calibration)")
    parser.add_argument("--wrist-cam", type=int, default=None, help="Override WRIST camera index")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    if not (model_dir / "config.json").exists():
        raise SystemExit(f"config.json not found in {model_dir}")

    prim = GeometricPrimitives()
    top_idx = args.top_cam if args.top_cam is not None else prim.camera_index
    wrist_idx = args.wrist_cam if args.wrist_cam is not None else (1 if top_idx == 0 else 0)

    policy, pre, post, policy_info = load_policy(model_dir, args.temporal_ensemble, args.n_action_steps)
    device = torch.device("cuda")

    cap_top = open_camera(top_idx, lock_focus=True)
    cap_wrist = open_camera(wrist_idx, lock_focus=False)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.label:
        run_tag = args.label
    else:
        parent_name = model_dir.parent.name
        if args.temporal_ensemble is not None:
            run_tag = f"{parent_name}_TE{args.temporal_ensemble}"
        elif args.n_action_steps is not None:
            run_tag = f"{parent_name}_steps{args.n_action_steps}"
        else:
            run_tag = parent_name
    out_dir = SO101_ROOT / "eval_result" / f"{run_tag}_{args.trials}次_{stamp}"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / "trial_results.jsonl"

    win = TkVideoWindow(
        f"SO-101 独立策略评测 ({run_tag})",
        width=1280,
        height=480,
        buttons=[
            ("开始本轮 [空格]", " "),
            ("提前结束 [e]", "e"),
            ("判成功 [y]", "y"),
            ("判失败 [n]", "n"),
            ("回训练初始位 [h]", "h"),
            ("换左右相机 [s]", "s"),
            ("退出 [q]", "q"),
        ],
    )

    def read_pair():
        ok1, f_top = cap_top.read()
        ok2, f_wrist = cap_wrist.read()
        if not ok1 or not ok2:
            return None, None
        return f_top, f_wrist

    def move_to_rest(arm: SafeSO101Arm):
        prim.move_home(arm, gripper_norm=GRIP_OPEN, duration_s=1.0)
        q_rest_rad = arm.conv.arm_norm_to_rad(VLA_REST_START_NORM[:5])
        arm.move_smooth_rad(q_rest_rad, target_gripper_norm=float(VLA_REST_START_NORM[5]), duration_s=1.3)
        time.sleep(0.25)

    records: list[dict] = []

    try:
        with SafeSO101Arm() as arm:
            print("Moving to exact training frame-0 rest pose ...", flush=True)
            move_to_rest(arm)
            msg = f"就绪 ({policy_info}) | 放好海绵，按 [空格] 开始第 1/{args.trials} 轮"

            while not win.closed and len(records) < args.trials:
                f_top, f_wrist = read_pair()
                if f_top is None:
                    time.sleep(0.02)
                    continue
                trial_num = len(records) + 1
                ok_so_far = sum(1 for r in records if r["success"])
                banner = f"READY Trial {trial_num}/{args.trials} ({run_tag}) | Score: {ok_so_far}/{len(records)}"
                win.show(compose_side_by_side(f_top, f_wrist, banner, (70, 130, 210)), status_text=msg)

                key = win.poll_key()
                if key is None:
                    time.sleep(0.015)
                    continue

                if key == "q":
                    break
                elif key == "s":
                    cap_top, cap_wrist = cap_wrist, cap_top
                    top_idx, wrist_idx = wrist_idx, top_idx
                    msg = f"已交换相机! 现在 TOP={top_idx}, WRIST={wrist_idx}"
                elif key == "h":
                    move_to_rest(arm)
                    msg = "已回到训练初始折叠位!"
                elif key == " ":
                    tmp_vid = vid_dir / f"trial_{trial_num:02d}.mp4"
                    writer = cv2.VideoWriter(str(tmp_vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (1280, 480))
                    frame_n = 0

                    def show_and_rec(ft, fw, ban, col):
                        nonlocal frame_n
                        comb = compose_side_by_side(ft, fw, ban, col)
                        win.show(comb, status_text=ban)
                        frame_n += 1
                        if frame_n % 2 == 1:
                            writer.write(comb)

                    try:
                        # Ensure exact rest start
                        cur = arm.read_norm()
                        if float(np.max(np.abs(cur[:5] - VLA_REST_START_NORM[:5]))) > 8.0:
                            move_to_rest(arm)

                        policy.reset()
                        pre.reset()
                        post.reset()
                        while win.poll_key() is not None:
                            pass

                        t_start = time.perf_counter()
                        steps = 0
                        while not win.closed:
                            t0 = time.perf_counter()
                            elapsed = t0 - t_start
                            if elapsed >= args.seconds:
                                break
                            ft, fw = read_pair()
                            if ft is None:
                                continue
                            state_norm = arm.read_norm().astype(np.float32)
                            obs = {
                                "observation.state": state_norm,
                                "observation.images.top": cv2.cvtColor(ft, cv2.COLOR_BGR2RGB),
                                "observation.images.wrist": cv2.cvtColor(fw, cv2.COLOR_BGR2RGB),
                            }
                            with torch.inference_mode():
                                act_t = predict_action(
                                    observation=obs,
                                    policy=policy,
                                    device=device,
                                    preprocessor=pre,
                                    postprocessor=post,
                                    use_amp=True,
                                    task=TASK_TEXT,
                                    robot_type="so101_follower",
                                )
                            act = act_t.detach().cpu().numpy().reshape(-1)
                            # Safety rate-limit per step to prevent violent jerk
                            if args.max_step_delta > 0:
                                delta = np.clip(act[:5] - state_norm[:5], -args.max_step_delta, args.max_step_delta)
                                act[:5] = state_norm[:5] + delta
                            act[:5] = np.clip(act[:5], -100.0, 100.0)
                            act[5] = np.clip(act[5], 0.0, 100.0)
                            arm.send_norm(act)
                            steps += 1

                            ban = f"Trial {trial_num:02d} | RUNNING {run_tag} ({elapsed:4.1f}/{args.seconds:.0f}s) | [e]=Stop"
                            show_and_rec(ft, fw, ban, (220, 150, 40))

                            stop_early = False
                            while True:
                                k2 = win.poll_key()
                                if k2 is None:
                                    break
                                if k2 == "e":
                                    stop_early = True
                                elif k2 == "q":
                                    raise KeyboardInterrupt("User aborted trial")
                            if stop_early:
                                break

                            dt_sleep = (1.0 / 30.0) - (time.perf_counter() - t0)
                            if dt_sleep > 0:
                                time.sleep(dt_sleep)

                        dur_s = time.perf_counter() - t_start
                        avg_hz = steps / max(dur_s, 1e-3)

                        # Fold cleanly back to rest so camera sees clear result
                        move_to_rest(arm)

                        # Wait for y/n score
                        while win.poll_key() is not None:
                            pass
                        success = None
                        while not win.closed and success is None:
                            ft, fw = read_pair()
                            if ft is not None:
                                ban = f"Trial {trial_num:02d} DONE ({dur_s:.1f}s, {avg_hz:.1f}Hz) | Press [y]=SUCCESS / [n]=FAIL"
                                show_and_rec(ft, fw, ban, (40, 170, 80))
                            ks = win.poll_key()
                            if ks == "y":
                                success = True
                            elif ks == "n":
                                success = False
                            elif ks == "q":
                                raise KeyboardInterrupt("User quit during scoring")
                            time.sleep(0.02)
                    finally:
                        writer.release()

                    if success is not None:
                        suffix = "success" if success else "fail"
                        final_vid = vid_dir / f"trial_{trial_num:02d}_{suffix}.mp4"
                        if tmp_vid.exists():
                            tmp_vid.replace(final_vid)
                        rec = {
                            "trial": trial_num,
                            "success": bool(success),
                            "duration_s": round(dur_s, 2),
                            "steps": steps,
                            "avg_hz": round(avg_hz, 2),
                            "video": final_vid.name,
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                        }
                        records.append(rec)
                        with results_file.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        write_summary(out_dir, records, args, policy_info)
                        msg = f"第 {trial_num} 轮已记录: {'成功' if success else '失败'}! 放好海绵按 [空格] 测下一轮"
    except KeyboardInterrupt:
        print("Stopped by user.", flush=True)
    finally:
        win.close()
        cap_top.release()
        cap_wrist.release()
        write_summary(out_dir, records, args, policy_info)
        print(f"Results saved to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
