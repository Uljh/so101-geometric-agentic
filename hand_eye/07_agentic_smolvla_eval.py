"""Stage 5: Calibrated Geometric-Agentic + SmolVLA 16k Closed-Loop Evaluation on SO-101.

Supports two supervision modes:
  --agent-mode online (default):
      Real multimodal LLM/VLM Agent brain (e.g. Gemini 4 Neon online) inspects annotated
      TOP (with 50px coordinate grid + 3D candidate proposals) & WRIST images via
      ./hand_eye\exchange\request_XXXX\ and issues structured Tool Calls:
        - {"tool": "finish", "reason": "..."}
        - {"tool": "geometric_pick_and_place", "u": <px>, "v": <px>, "grasp_h_mm": 14, "reason": "..."}
        - {"tool": "retry_vla", "reason": "..."}
  --agent-mode rule:
      Fast local background-diff state machine (useful as rule-only ablation).

Usage:
  python 07_agentic_smolvla_eval.py --agent-mode online --trials 10 --vla-seconds 22
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import threading
import time
import cv2
import numpy as np

SO101_ROOT = Path(os.environ.get("SO101_ROOT", str(Path(__file__).resolve().parent.parent)))
MODEL_DIR = Path(os.environ.get("SMOLVLA_MODEL_DIR", str(SO101_ROOT / "models" / "smolvla_16k" / "pretrained_model")))
os.environ.setdefault("HF_HOME", str(SO101_ROOT / r"models\smolvla_sponge_b96_20k\hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_LEROBOT_CALIBRATION", str(Path.home() / ".cache/huggingface/lerobot/calibration"))

import torch  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
from lerobot.utils.control_utils import predict_action  # noqa: E402

from config import DATA_DIR, ROOT as HAND_EYE_ROOT, open_camera  # noqa: E402
from gui_window import TkVideoWindow  # noqa: E402
from primitives import (  # noqa: E402
    DEFAULT_DROP_H_M,
    DEFAULT_OBJECT_VIEW_H_M,
    GRIP_CLOSE,
    GRIP_OPEN,
    HOME_ARM_DEG,
    GeometricPrimitives,
    detect_yellow_sponge_top,
)
from robot_io import SafeSO101Arm  # noqa: E402
from vlm_client import FastVLMClient  # noqa: E402

TASK_TEXT = "Pick up the sponge and place it into the pen holder."
BG_CACHE_PATH = DATA_DIR / "bg_table_clean.png"
HOLDER_CACHE_PATH = DATA_DIR / "pen_holder_pixel.json"
EXCHANGE_DIR = HAND_EYE_ROOT / "exchange"

# Exact frame-0 rest start pose measured from 50 training demos & 11/24 4/10 formal eval:
#   train mean = [-3.7, -99.3, +97.8, +73.0, -1.4, 1.8] (std < 2.5)
VLA_REST_START_NORM = np.array([-3.7, -99.2, 97.8, 73.0, -1.4, 1.8], dtype=float)


def build_workspace_mask(prim: GeometricPrimitives, shape_hw: tuple[int, int]) -> np.ndarray:
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    for v in range(0, h, 4):
        for u in range(0, w, 4):
            p = prim.pixel_to_table_xyz(u, v, height_m=prim.sponge_top_h_m)
            if p is None:
                continue
            ok, _ = prim.validate_target_xyz(p)
            if ok:
                mask[v : v + 4, u : u + 4] = 255
    # Dilate mask slightly so sponges near the boundary are never sliced in half
    return cv2.dilate(mask, np.ones((25, 25), np.uint8))


def detect_sponge_bg_diff(
    bgr_frame: np.ndarray,
    bg_bgr: np.ndarray | None,
    ws_mask: np.ndarray,
    holder_uv: tuple[int, int] | None = None,
    holder_exclude_r: int = 62,
) -> dict:
    return detect_yellow_sponge_top(
        bgr_frame,
        bg_bgr=bg_bgr,
        ws_mask=ws_mask,
        holder_uv=holder_uv,
        holder_exclude_r=holder_exclude_r,
        min_area=500.0,
    )


def render_grid_for_vlm(
    top_bgr: np.ndarray,
    det: dict,
    holder_uv: tuple[int, int] | None,
    holder_r: int,
    prim: GeometricPrimitives,
) -> np.ndarray:
    """Draw a clean 50px coordinate grid + candidate 3D annotation so the VLM brain can inspect or override (u, v)."""
    vis = top_bgr.copy()
    h, w = vis.shape[:2]
    for x in range(50, w, 50):
        cv2.line(vis, (x, 0), (x, h), (110, 110, 110), 1)
        cv2.putText(vis, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)
    for y in range(50, h, 50):
        cv2.line(vis, (0, y), (w, y), (110, 110, 110), 1)
        cv2.putText(vis, str(y), (4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)

    if holder_uv is not None:
        cv2.circle(vis, (int(holder_uv[0]), int(holder_uv[1])), holder_r, (255, 160, 0), 2)
        cv2.drawMarker(vis, (int(holder_uv[0]), int(holder_uv[1])), (255, 160, 0), cv2.MARKER_CROSS, 12, 2)
        cv2.putText(vis, f"HOLDER ({holder_uv[0]},{holder_uv[1]})", (max(4, holder_uv[0] - 50), max(28, holder_uv[1] - holder_r - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 2)

    if det.get("detected"):
        x, y, bw, bh = det["bbox"]
        cx, cy = det["center"]
        p3 = prim.pixel_to_table_xyz(cx, cy, height_m=prim.sponge_top_h_m)
        xyz_s = f"[{p3[0]*1000:.0f},{p3[1]*1000:.0f}]mm" if p3 is not None else "OOB"
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
        cv2.drawMarker(vis, (int(round(cx)), int(round(cy))), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(vis, f"CAND ({int(round(cx))},{int(round(cy))}) {xyz_s}",
                    (max(4, x - 10), min(h - 8, y + bh + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2)
    return vis


def compose_side_by_side(
    top_bgr: np.ndarray,
    wrist_bgr: np.ndarray,
    banner: str,
    banner_color: tuple[int, int, int] = (40, 180, 40),
    det: dict | None = None,
    holder_uv: tuple[int, int] | None = None,
    holder_r: int = 58,
) -> np.ndarray:
    t = top_bgr.copy()
    w = wrist_bgr.copy()
    if holder_uv is not None:
        cv2.circle(t, (int(holder_uv[0]), int(holder_uv[1])), holder_r, (255, 160, 0), 2)
        cv2.drawMarker(t, (int(holder_uv[0]), int(holder_uv[1])), (255, 160, 0), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(t, "HOLDER", (int(holder_uv[0]) - 28, max(16, int(holder_uv[1]) - holder_r - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 160, 0), 2)
    if det is not None and det.get("detected"):
        x, y, bw, bh = det["bbox"]
        cx, cy = int(round(det["center"][0])), int(round(det["center"][1]))
        cv2.rectangle(t, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
        cv2.circle(t, (cx, cy), 5, (0, 255, 255), -1)
        cv2.putText(t, f"SPONGE area={int(det['area'])}", (x, max(18, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    cv2.putText(t, "TOP", (10, 466), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(w, "WRIST", (10, 466), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    combined = np.hstack([t, w])
    cv2.rectangle(combined, (0, 0), (1280, 34), (20, 20, 20), -1)
    cv2.rectangle(combined, (0, 0), (10, 34), banner_color, -1)
    cv2.putText(combined, banner[:115], (18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return combined


def load_smolvla_16k():
    print(f"Loading SmolVLA 16k from {MODEL_DIR} ...", flush=True)
    torch.set_num_threads(8)
    policy = SmolVLAPolicy.from_pretrained(MODEL_DIR, local_files_only=True, strict=True)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(MODEL_DIR),
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    print("SmolVLA 16k loaded cleanly on CUDA!", flush=True)
    return policy, pre, post


def write_summary(out_dir: Path, records: list[dict], args):
    n = len(records)
    if n == 0:
        return
    vla_auto = sum(1 for r in records if r["outcome"] == "vla_success")
    geo_rec = sum(1 for r in records if r["outcome"] == "recovered_success")
    total_ok = sum(1 for r in records if r["success"])
    vla_fail_cnt = n - vla_auto
    rec_rate = (geo_rec / vla_fail_cnt * 100.0) if vla_fail_cnt > 0 else 0.0

    agent_desc = (
        f"api ({args.api_model})"
        if args.agent_mode == "api"
        else ("online (Gemini 4 Neon online VLM)" if args.agent_mode == "online" else "local rule verifier")
    )
    lines = [
        f"SO-101 Calibrated Geometric-Agentic ({args.agent_mode}) + SmolVLA 16k Evaluation Summary",
        f"Created: {datetime.now().isoformat(timespec='seconds')}",
        f"Model  : {MODEL_DIR}",
        f"Agent  : {agent_desc}",
        f"Trials : {n} | VLA window: {args.vla_seconds}s | Max recoveries: {args.max_recoveries}",
        "-" * 72,
        f"Phase 1 Pure SmolVLA 16k Autonomous Success : {vla_auto}/{n} ({vla_auto/n*100:.1f}%)",
        f"Phase 3 Calibrated Geometric Recovery Saves : {geo_rec}/{vla_fail_cnt} failed VLA trials ({rec_rate:.1f}%)",
        f"Total End-to-End Task Success               : {total_ok}/{n} ({total_ok/n*100:.1f}%)",
        "-" * 72,
        "Per-Trial Breakdown:",
    ]
    for r in records:
        lines.append(
            f"  Trial {r['trial']:02d}: success={r['success']} | outcome={r['outcome']} | "
            f"vla_s={r['vla_seconds']:.1f}s | recoveries={r['recovery_attempts']} | "
            f"brain_wait={r.get('brain_wait_seconds', 0.0):.1f}s"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "评测汇总.txt").write_text(text, encoding="utf-8")
    print("\n" + text, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Calibrated Geometric-Agentic + SmolVLA 16k Evaluation")
    parser.add_argument("--agent-mode", choices=["api", "online", "rule"], default="api", help="api=fast direct VLM API, online=chat brain, rule=local bg-diff")
    parser.add_argument("--api-base", default=os.environ.get("VLM_BASE_URL", ""), help="OpenAI-compatible API base URL (e.g. https://.../v1)")
    parser.add_argument("--api-key", default=os.environ.get("VLM_API_KEY", ""), help="API key (or set VLM_API_KEY env var)")
    parser.add_argument("--api-model", default=os.environ.get("VLM_MODEL", "gpt-6.3-astra"), help="Multimodal VLM model name")
    parser.add_argument("--api-wire", choices=["auto", "chat", "responses"], default="auto", help="API wire protocol")
    parser.add_argument("--reasoning", default="low", help="Reasoning effort for reasoning models (low/medium/none)")
    parser.add_argument("--trials", type=int, default=10, help="Target number of scored trials")
    parser.add_argument("--vla-seconds", type=float, default=22.0, help="Autonomous SmolVLA execution budget (s)")
    parser.add_argument("--max-recoveries", type=int, default=2, help="Max recovery rounds per trial")
    parser.add_argument("--grasp-h-mm", type=float, default=14.0)
    parser.add_argument("--drop-h-mm", type=float, default=DEFAULT_DROP_H_M * 1000.0)
    parser.add_argument("--top-cam", type=int, default=None)
    parser.add_argument("--wrist-cam", type=int, default=None)
    parser.add_argument("--holder-exclude-r", type=int, default=62)
    args = parser.parse_args()

    vlm_client = None
    if args.agent_mode == "api":
        if not args.api_base or not args.api_key:
            raise SystemExit("agent-mode=api requires --api-base and --api-key (or env VLM_BASE_URL / VLM_API_KEY).")
        eff = None if str(args.reasoning).lower() in ("", "none", "off") else args.reasoning
        vlm_client = FastVLMClient(args.api_base, args.api_key, args.api_model, wire=args.api_wire, reasoning_effort=eff)
        print(f"Fast VLM API configured: model={args.api_model}, base={args.api_base}, wire={args.api_wire}", flush=True)

    prim = GeometricPrimitives()
    top_idx = args.top_cam if args.top_cam is not None else prim.camera_index
    wrist_idx = args.wrist_cam if args.wrist_cam is not None else (1 if top_idx == 0 else 0)

    policy, pre, post = load_smolvla_16k()
    device = torch.device("cuda")

    cap_top = open_camera(top_idx, lock_focus=True)
    cap_wrist = open_camera(wrist_idx, lock_focus=False)

    ws_mask = build_workspace_mask(prim, (480, 640))
    bg_bgr = cv2.imread(str(BG_CACHE_PATH)) if BG_CACHE_PATH.exists() else None
    holder_uv: tuple[int, int] | None = None
    if HOLDER_CACHE_PATH.exists():
        hd = json.loads(HOLDER_CACHE_PATH.read_text(encoding="utf-8"))
        holder_uv = (int(hd["u"]), int(hd["v"]))

    # Fresh clean exchange directory for online VLM brain
    if EXCHANGE_DIR.exists():
        shutil.rmtree(EXCHANGE_DIR)
    EXCHANGE_DIR.mkdir(parents=True, exist_ok=True)
    req_counter = 0

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    safe_model = "".join(ch if ch.isalnum() or ch in ".-_" else "_" for ch in args.api_model)[:24]
    tag = f"API_{safe_model}" if args.agent_mode == "api" else ("OnlineVLM" if args.agent_mode == "online" else "Rule")
    out_dir = SO101_ROOT / "eval_result" / f"GeometricAgentic_{tag}_SmolVLA16k_{args.trials}次_{stamp}"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "trial_results.jsonl"
    decisions_path = out_dir / "decisions.jsonl"

    win = TkVideoWindow(
        f"SO-101 Geometric-Agentic ({tag}) + SmolVLA 16k 评测 ({args.trials}次)",
        width=1280,
        height=480,
        buttons=[
            ("1. 拍干净背景 [b]", "b"),
            ("2. 锁笔筒口 [l]", "l"),
            ("3. 开始本轮 [空格]", " "),
            ("提前去验收 [e]", "e"),
            ("判成功 [y]", "y"),
            ("判失败 [n]", "n"),
            ("回观察位 [h]", "h"),
            ("换左右相机 [s]", "s"),
            ("退出 [q]", "q"),
        ],
    )

    records: list[dict] = []
    last_click_top: tuple[int, int] | None = None
    msg = (
        f"模式={args.agent_mode} | 背景={'已加载' if bg_bgr is not None else '未拍(拿走海绵点 b)'} | "
        f"笔筒={'已锁' if holder_uv else '未锁(左键点笔筒口再点 l)'} | 准备就绪后按 [空格] 开始第 1 轮!"
    )

    def read_pair():
        ok1, f_top = cap_top.read()
        ok2, f_wrist = cap_wrist.read()
        if not ok1 or not ok2:
            return None, None
        return f_top, f_wrist

    def query_online_brain(
        trial_num: int,
        attempt: int,
        ft: np.ndarray,
        fw: np.ndarray,
        det: dict,
        arm: SafeSO101Arm,
        show_cb,
    ) -> tuple[dict, float]:
        nonlocal req_counter
        req_counter += 1
        req_dir = EXCHANGE_DIR / f"request_{req_counter:04d}"
        req_dir.mkdir(parents=True, exist_ok=True)

        top_grid = render_grid_for_vlm(ft, det, holder_uv, args.holder_exclude_r, prim)
        cv2.imwrite(str(req_dir / "top_grid.png"), top_grid)
        cv2.imwrite(str(req_dir / "top_raw.png"), ft)
        cv2.imwrite(str(req_dir / "wrist.png"), fw)

        cand_3d = None
        if det.get("detected"):
            p3 = prim.pixel_to_table_xyz(det["center"][0], det["center"][1], height_m=DEFAULT_OBJECT_VIEW_H_M)
            if p3 is not None:
                cand_3d = np.round(p3 * 1000.0, 1).tolist()

        payload = {
            "request_id": req_counter,
            "trial": trial_num,
            "attempt": attempt,
            "max_recoveries": args.max_recoveries,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "task": TASK_TEXT,
            "holder_pixel": list(holder_uv) if holder_uv else None,
            "bg_diff_candidate": {
                "detected": bool(det.get("detected")),
                "center_uv": [round(float(c), 1) for c in det["center"]] if det.get("detected") else None,
                "area_px": round(float(det.get("area", 0.0)), 1),
                "base_xyz_mm": cand_3d,
            },
            "robot_state_norm": [round(float(v), 2) for v in arm.read_norm()],
            "available_tools": [
                {"tool": "finish", "args": {"reason": "str"}, "desc": "Sponge is inside pen holder or task is done."},
                {
                    "tool": "geometric_pick_and_place",
                    "args": {"u": "float px on TOP", "v": "float px on TOP", "grasp_h_mm": "optional float (default 14)", "reason": "str"},
                    "desc": "Use calibrated 3D hand-eye interface to pick sponge at TOP pixel (u,v) and drop into pen holder.",
                },
                {"tool": "retry_vla", "args": {"reason": "str"}, "desc": "Run SmolVLA 16k again from Home."},
            ],
            "images": {
                "top_grid": str(req_dir / "top_grid.png"),
                "top_raw": str(req_dir / "top_raw.png"),
                "wrist": str(req_dir / "wrist.png"),
            },
        }
        # Write request.json atomically last so watcher sees complete files
        tmp = req_dir / "request.json.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(req_dir / "request.json")

        resp_file = req_dir / "response.json"
        print(f"\n>>> [WAITING FOR ONLINE VLM BRAIN] {req_dir} <<<", flush=True)
        t_wait = time.perf_counter()
        while not win.closed:
            if resp_file.exists():
                time.sleep(0.05)
                try:
                    resp = json.loads(resp_file.read_text(encoding="utf-8"))
                    wait_s = time.perf_counter() - t_wait
                    print(f"<<< [BRAIN DECISION in {wait_s:.1f}s] {resp} <<<", flush=True)
                    with decisions_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"request": payload, "response": resp, "wait_seconds": round(wait_s, 2)}, ensure_ascii=False) + "\n")
                    return resp, wait_s
                except Exception:
                    pass
            ft_l, fw_l = read_pair()
            if ft_l is not None:
                waited = time.perf_counter() - t_wait
                show_cb(
                    ft_l,
                    fw_l,
                    f"Trial {trial_num:02d} | WAITING FOR ONLINE VLM BRAIN (req #{req_counter}, {waited:.1f}s)...",
                    (190, 80, 210),
                    det,
                )
            kw = win.poll_key()
            if kw == "q":
                raise KeyboardInterrupt("Aborted while waiting for online brain")
            time.sleep(0.08)
        raise KeyboardInterrupt("Window closed")

    def move_to_vla_rest_start(arm: SafeSO101Arm, step_cb=None):
        """Safely transition through high clearance into the exact training frame-0 rest pose."""
        prev_cb = arm.on_step_callback
        if step_cb is not None:
            arm.on_step_callback = step_cb
        try:
            prim.move_home(arm, gripper_norm=GRIP_OPEN, duration_s=1.1)
            q_rest_rad = arm.conv.arm_norm_to_rad(VLA_REST_START_NORM[:5])
            arm.move_smooth_rad(q_rest_rad, target_gripper_norm=float(VLA_REST_START_NORM[5]), duration_s=1.4)
            time.sleep(0.25)
        finally:
            arm.on_step_callback = prev_cb

    def run_smolvla_phase(
        trial_num: int,
        arm: SafeSO101Arm,
        seconds: float,
        phase_label: str,
        show_and_record,
    ) -> tuple[float, int]:
        policy.reset()
        pre.reset()
        post.reset()
        # Drain any stale buffered keys before starting autonomous rollout
        while win.poll_key() is not None:
            pass
        t_start = time.perf_counter()
        steps = 0
        while not win.closed:
            t0 = time.perf_counter()
            elapsed = t0 - t_start
            if elapsed >= seconds:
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
            act[:5] = np.clip(act[:5], -100.0, 100.0)
            act[5] = np.clip(act[5], 0.0, 100.0)
            arm.send_norm(act)
            steps += 1

            ban = f"Trial {trial_num:02d} | {phase_label} ({elapsed:4.1f}/{seconds:.0f}s) | [e]=Verify Now"
            show_and_record(ft, fw, ban, (220, 150, 40))

            early_stop = False
            while True:
                k2 = win.poll_key()
                if k2 is None:
                    break
                if k2 == "e":
                    early_stop = True
                elif k2 == "q":
                    raise KeyboardInterrupt("User aborted trial")
            if early_stop:
                print(f"[Trial {trial_num:02d}] Early exit from SmolVLA requested at {elapsed:.1f}s.", flush=True)
                break
            dt_sleep = (1.0 / 30.0) - (time.perf_counter() - t0)
            if dt_sleep > 0:
                time.sleep(dt_sleep)
        return time.perf_counter() - t_start, steps

    try:
        with SafeSO101Arm() as arm:
            trial_num = 1
            while not win.closed and trial_num <= args.trials:
                f_top, f_wrist = read_pair()
                if f_top is None:
                    time.sleep(0.01)
                    continue

                click = win.poll_click()
                if click is not None and click[0] < 640:
                    last_click_top = (int(click[0]), int(click[1]))
                    msg = f"已在 TOP 图选中点 {last_click_top}（如果是笔筒口，点 [2. 锁笔筒口 l] 保存）"

                det = detect_sponge_bg_diff(f_top, bg_bgr, ws_mask, holder_uv, args.holder_exclude_r)
                banner = (
                    f"READY Trial {trial_num}/{args.trials} ({tag}) | "
                    f"Score: {sum(r['success'] for r in records)}/{len(records)} | "
                    f"BG={'OK' if bg_bgr is not None else 'NONE'} | Holder={'OK' if holder_uv else 'NONE'}"
                )
                vis = compose_side_by_side(f_top, f_wrist, banner, (80, 140, 220), det, holder_uv, args.holder_exclude_r)
                if last_click_top is not None:
                    cv2.circle(vis, last_click_top, 8, (0, 255, 0), 2)
                win.show(vis, status_text=msg)

                key = win.poll_key()
                if key is None:
                    time.sleep(0.015)
                    continue

                if key == "q":
                    break
                elif key == "s":
                    cap_top, cap_wrist = cap_wrist, cap_top
                    top_idx, wrist_idx = wrist_idx, top_idx
                    msg = f"已交换相机! 现在 TOP=index {top_idx}, WRIST=index {wrist_idx}"
                elif key == "h":
                    move_to_vla_rest_start(arm)
                    msg = "已回到与训练完全一致的折叠休息/观察位!"
                elif key == "b":
                    move_to_vla_rest_start(arm)
                    time.sleep(0.35)
                    frames = []
                    for _ in range(12):
                        ft, _ = read_pair()
                        if ft is not None:
                            frames.append(ft)
                        time.sleep(0.03)
                    if frames:
                        bg_bgr = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
                        DATA_DIR.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(BG_CACHE_PATH), bg_bgr)
                        msg = "已保存干净无海绵背景! 放回海绵确认黄色框精准后即可开始!"
                elif key == "l":
                    if last_click_top is None:
                        msg = "请先左键点击左边 TOP 画面里的笔筒口中心，再点 [2. 锁笔筒口 l]!"
                    else:
                        holder_uv = last_click_top
                        DATA_DIR.mkdir(parents=True, exist_ok=True)
                        HOLDER_CACHE_PATH.write_text(
                            json.dumps({"u": holder_uv[0], "v": holder_uv[1]}, indent=2), encoding="utf-8"
                        )
                        msg = f"已锁定笔筒口 {holder_uv}! 放好海绵按 [空格] 开始第 {trial_num} 轮!"
                elif key == " ":
                    if bg_bgr is None or holder_uv is None:
                        msg = "请先完成 [1. 拍干净背景 b] 和 [2. 锁笔筒口 l]!"
                        continue

                    vid_path = vid_dir / f"trial_{trial_num:02d}.mp4"
                    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (1280, 480))
                    frame_counter = {"n": 0}
                    live_phase = {"banner": "", "color": (0, 140, 255), "det": None}

                    def show_and_record(ft, fw, ban, col, d=None):
                        comb = compose_side_by_side(ft, fw, ban, col, d, holder_uv, args.holder_exclude_r)
                        win.show(comb, status_text=ban)
                        frame_counter["n"] += 1
                        if frame_counter["n"] % 2 == 1:
                            writer.write(comb)

                    def step_recorder():
                        ft_s, fw_s = read_pair()
                        if ft_s is not None:
                            show_and_record(ft_s, fw_s, live_phase["banner"], live_phase["color"], live_phase["det"])

                    try:
                        live_phase.update(banner=f"Trial {trial_num:02d} | Moving to Exact Training Start Pose (Rest)...", color=(80, 140, 220), det=None)
                        move_to_vla_rest_start(arm, step_cb=step_recorder)

                        # ---------- PHASE 1: Pure SmolVLA 16k Autonomous ----------
                        vla_elapsed, vla_steps = run_smolvla_phase(
                            trial_num, arm, args.vla_seconds, "PHASE 1: SmolVLA 16k Autonomous", show_and_record
                        )

                        # ---------- PHASE 2 & 3: Agent Verification & Tool-Calling Recovery Loop ----------
                        live_phase.update(banner=f"Trial {trial_num:02d} | PHASE 2: Returning to Rest/Observe Pose for VLM Verification...", color=(160, 120, 220), det=None)
                        move_to_vla_rest_start(arm, step_cb=step_recorder)
                        time.sleep(0.35)

                        recovery_attempts = 0
                        total_brain_wait = 0.0
                        recovery_logs = []

                        for attempt in range(args.max_recoveries + 1):
                            for _ in range(5):
                                ft, fw = read_pair()
                                time.sleep(0.02)
                            det = detect_sponge_bg_diff(ft, bg_bgr, ws_mask, holder_uv, args.holder_exclude_r)

                            if args.agent_mode == "api":
                                req_counter += 1
                                req_dir = EXCHANGE_DIR / f"request_{req_counter:04d}"
                                req_dir.mkdir(parents=True, exist_ok=True)
                                top_grid = render_grid_for_vlm(ft, det, holder_uv, args.holder_exclude_r, prim)
                                cv2.imwrite(str(req_dir / "top_grid.png"), top_grid)
                                cv2.imwrite(str(req_dir / "top_raw.png"), ft)
                                cv2.imwrite(str(req_dir / "wrist.png"), fw)
                                cand_3d = None
                                if det.get("detected"):
                                    p3 = prim.pixel_to_table_xyz(det["center"][0], det["center"][1], height_m=prim.sponge_top_h_m)
                                    if p3 is not None:
                                        cand_3d = np.round(p3 * 1000.0, 1).tolist()
                                req_meta = {
                                    "request_id": req_counter,
                                    "trial": trial_num,
                                    "attempt": attempt,
                                    "max_recoveries": args.max_recoveries,
                                    "holder_pixel": list(holder_uv) if holder_uv else None,
                                    "bg_diff_candidate": {
                                        "detected": bool(det.get("detected")),
                                        "center_uv": [round(float(c), 1) for c in det["center"]] if det.get("detected") else None,
                                        "area_px": round(float(det.get("area", 0.0)), 1),
                                        "base_xyz_mm": cand_3d,
                                    },
                                }
                                # Run VLM API in background thread so live camera feed & GUI never freeze ("Not Responding")
                                api_res: dict = {"done": False, "decision": None, "wait_s": 0.0, "err": None}

                                def _worker():
                                    try:
                                        dec, dt_s = vlm_client.decide(req_meta, top_grid, fw)
                                        api_res["decision"] = dec
                                        api_res["wait_s"] = dt_s
                                    except Exception as exc:
                                        api_res["err"] = str(exc)
                                    finally:
                                        api_res["done"] = True

                                t_api_start = time.perf_counter()
                                th = threading.Thread(target=_worker, daemon=True)
                                th.start()
                                while not api_res["done"] and not win.closed:
                                    ft_l, fw_l = read_pair()
                                    if ft_l is not None:
                                        waited = time.perf_counter() - t_api_start
                                        show_and_record(
                                            ft_l,
                                            fw_l,
                                            f"Trial {trial_num:02d} | CALLING VLM API ({args.api_model}) req #{req_counter}... {waited:.1f}s",
                                            (190, 80, 210),
                                            det,
                                        )
                                    k_api = win.poll_key()
                                    if k_api == "q":
                                        raise KeyboardInterrupt("User aborted while waiting for VLM API")
                                    time.sleep(0.05)

                                if api_res["err"] is not None:
                                    print(f"[VLM API ERROR] {api_res['err']}", flush=True)
                                    decision, wait_s = {"tool": "finish", "reason": f"API error: {api_res['err']}"}, time.perf_counter() - t_api_start
                                else:
                                    decision, wait_s = api_res["decision"], float(api_res["wait_s"])
                                total_brain_wait += wait_s
                                print(f"<<< [VLM API {args.api_model} in {wait_s:.2f}s] {decision} <<<", flush=True)
                                with decisions_path.open("a", encoding="utf-8") as f:
                                    f.write(json.dumps({"request": req_meta, "response": decision, "wait_seconds": round(wait_s, 2), "model": args.api_model}, ensure_ascii=False) + "\n")
                                tool = str(decision.get("tool", "finish"))
                                reason = str(decision.get("reason", ""))
                            elif args.agent_mode == "online":
                                decision, wait_s = query_online_brain(trial_num, attempt, ft, fw, det, arm, show_and_record)
                                total_brain_wait += wait_s
                                tool = str(decision.get("tool", "finish"))
                                reason = str(decision.get("reason", ""))
                            else:
                                if not det["detected"]:
                                    tool, reason, decision = "finish", "Sponge cleared from tabletop", {"tool": "finish"}
                                elif attempt >= args.max_recoveries:
                                    tool, reason, decision = "finish", "Max recoveries reached", {"tool": "finish"}
                                else:
                                    tool = "geometric_pick_and_place"
                                    reason = "Sponge still on table"
                                    decision = {"tool": tool, "u": det["center"][0], "v": det["center"][1], "reason": reason}

                            if tool == "finish" or attempt >= args.max_recoveries:
                                col = (40, 200, 60) if tool == "finish" else (40, 40, 220)
                                ban = f"Trial {trial_num:02d} | BRAIN -> FINISH: {reason}"
                                for _ in range(15):
                                    show_and_record(ft, fw, ban, col, det)
                                    time.sleep(0.02)
                                break

                            recovery_attempts += 1
                            if tool == "retry_vla":
                                ban = f"Trial {trial_num:02d} | BRAIN -> RETRY VLA #{recovery_attempts}: {reason}"
                                for _ in range(10):
                                    show_and_record(ft, fw, ban, (200, 140, 40), det)
                                    time.sleep(0.02)
                                run_smolvla_phase(trial_num, arm, args.vla_seconds, f"PHASE 3: VLA Retry #{recovery_attempts}", show_and_record)
                                recovery_logs.append({"attempt": recovery_attempts, "tool": "retry_vla", "reason": reason})
                            elif tool == "geometric_pick_and_place":
                                cu = float(decision["u"])
                                cv_ = float(decision["v"])
                                gh_mm = float(decision.get("grasp_h_mm", args.grasp_h_mm))
                                p_sp = prim.pixel_to_table_xyz(cu, cv_, height_m=prim.sponge_top_h_m)
                                xyz_str = f"[{p_sp[0]*1000:.0f},{p_sp[1]*1000:.0f}]mm" if p_sp is not None else "?"
                                ban = f"Trial {trial_num:02d} | BRAIN -> 3D GEOM PICK @ ({int(cu)},{int(cv_)}) {xyz_str}: {reason}"
                                print(ban, flush=True)
                                for _ in range(12):
                                    show_and_record(ft, fw, ban, (0, 140, 255), det)
                                    time.sleep(0.02)
                                try:
                                    live_phase.update(banner=ban, color=(0, 140, 255), det=det)
                                    arm.on_step_callback = step_recorder
                                    arm.move_smooth_rad(np.deg2rad(HOME_ARM_DEG), target_gripper_norm=GRIP_OPEN, duration_s=1.1)
                                    pick_res = prim.pick_at_pixel(
                                        arm,
                                        cu,
                                        cv_,
                                        grasp_height_m=gh_mm / 1000.0,
                                        object_view_h_m=prim.sponge_top_h_m,
                                        grip_open=GRIP_OPEN,
                                        grip_close=GRIP_CLOSE,
                                    )
                                    live_phase.update(
                                        banner=f"Trial {trial_num:02d} | PHASE 3: Picked! 14.5cm Gate -> Dropping into Pen Holder",
                                        color=(0, 190, 255),
                                        det=None,
                                    )
                                    place_res = prim.place_at_pixel(
                                        arm,
                                        holder_uv[0],
                                        holder_uv[1],
                                        drop_height_m=args.drop_h_mm / 1000.0,
                                        grip_open=GRIP_OPEN,
                                    )
                                    recovery_logs.append(
                                        {"attempt": recovery_attempts, "tool": tool, "uv": [cu, cv_], "reason": reason, "pick": pick_res, "place": place_res}
                                    )
                                except Exception as exc:
                                    print(f"Recovery #{recovery_attempts} error: {exc}", flush=True)
                                    recovery_logs.append({"attempt": recovery_attempts, "tool": tool, "error": str(exc)})

                            live_phase.update(banner=f"Trial {trial_num:02d} | Returning to Rest/Observe Pose for VLM Re-Verification...", color=(160, 120, 220), det=None)
                            move_to_vla_rest_start(arm, step_cb=step_recorder)
                            time.sleep(0.35)

                        # ---------- PHASE 4: Strict Human Scoring ----------
                        score_msg = (
                            f"第 {trial_num}/{args.trials} 轮跑完 (大脑恢复次数={recovery_attempts})！"
                            "严格人工评分：海绵最终留在笔筒内且无人帮 -> 点 [判成功 y]，否则点 [判失败 n]"
                        )
                        scored_success = None
                        while not win.closed and scored_success is None:
                            ft, fw = read_pair()
                            if ft is not None:
                                comb = compose_side_by_side(
                                    ft,
                                    fw,
                                    f"Trial {trial_num:02d} FINISHED | Press [y]=SUCCESS or [n]=FAIL",
                                    (180, 80, 200),
                                    holder_uv=holder_uv,
                                    holder_r=args.holder_exclude_r,
                                )
                                win.show(comb, status_text=score_msg)
                            ks = win.poll_key()
                            if ks == "y":
                                scored_success = True
                            elif ks == "n":
                                scored_success = False
                            elif ks == "q":
                                raise KeyboardInterrupt("User quit during scoring")
                            time.sleep(0.02)

                        if scored_success is not None:
                            if scored_success and recovery_attempts == 0:
                                outcome = "vla_success"
                            elif scored_success and recovery_attempts > 0:
                                outcome = "recovered_success"
                            else:
                                outcome = "failed"
                            rec = {
                                "trial": trial_num,
                                "timestamp": datetime.now().isoformat(timespec="seconds"),
                                "agent_mode": args.agent_mode,
                                "success": bool(scored_success),
                                "outcome": outcome,
                                "vla_seconds": round(vla_elapsed, 2),
                                "vla_steps": vla_steps,
                                "recovery_attempts": recovery_attempts,
                                "brain_wait_seconds": round(total_brain_wait, 2),
                                "recovery_logs": recovery_logs,
                                "video": str(vid_path),
                            }
                            records.append(rec)
                            with results_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            write_summary(out_dir, records, args)
                            trial_num += 1
                            msg = (
                                f"已记第 {trial_num-1} 轮 ({outcome})! 总计 {sum(r['success'] for r in records)}/{len(records)} 成功。"
                                + (f" 摆好海绵按 [空格] 开始第 {trial_num} 轮!" if trial_num <= args.trials else " 全部评测完成!")
                            )
                    except KeyboardInterrupt:
                        msg = f"第 {trial_num} 轮已中止（未计分）。"
                    finally:
                        arm.on_step_callback = None
                        writer.release()

            write_summary(out_dir, records, args)
            print(f"All evaluation artifacts saved to: {out_dir}", flush=True)
    finally:
        cap_top.release()
        cap_wrist.release()
        win.close()


if __name__ == "__main__":
    main()
