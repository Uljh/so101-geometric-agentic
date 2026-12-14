"""Stage 4 (Upgraded): Bright Top-Face Click-to-Pick + Pure Mechanical Jaw-Offset Calibrator.

Usage:
  python 06_click_to_grasp.py --obj-h-mm 32 --grasp-h-mm 14 --drop-h-mm 160
"""
from __future__ import annotations

import argparse
import json
import time
import cv2
import numpy as np

from config import DATA_DIR, open_camera
from gui_window import TkVideoWindow
from primitives import (
    DEFAULT_DROP_H_M,
    GRIP_CLOSE,
    GRIP_OPEN,
    GeometricPrimitives,
    detect_yellow_sponge_top,
)
from robot_io import SafeSO101Arm

BG_CACHE_PATH = DATA_DIR / "bg_table_clean.png"
HOLDER_CACHE_PATH = DATA_DIR / "pen_holder_pixel.json"


def main():
    parser = argparse.ArgumentParser(description="Interactive calibrated 3D click-to-grasp verifier.")
    parser.add_argument("--camera", type=int, default=None, help="Override top camera index")
    parser.add_argument("--grasp-h-mm", type=float, default=14.0, help="Grasp height above tabletop (mm)")
    parser.add_argument(
        "--obj-h-mm",
        type=float,
        default=None,
        help="Measured physical height of sponge TOP face above tabletop (mm). Saved to top_hand_eye.json when specified.",
    )
    parser.add_argument("--drop-h-mm", type=float, default=DEFAULT_DROP_H_M * 1000.0)
    parser.add_argument("--grip-open", type=float, default=GRIP_OPEN)
    parser.add_argument("--grip-close", type=float, default=GRIP_CLOSE)
    args = parser.parse_args()

    prim = GeometricPrimitives()
    if args.obj_h_mm is not None:
        prim.save_open_jaw_offset(prim.open_jaw_offset_local_m, sponge_top_h_m=args.obj_h_mm / 1000.0)
        print(f"Saved measured sponge_top_h = {args.obj_h_mm:.1f} mm to top_hand_eye.json", flush=True)
    obj_h_m = prim.sponge_top_h_m

    bg_bgr = cv2.imread(str(BG_CACHE_PATH)) if BG_CACHE_PATH.exists() else None
    holder_uv = None
    if HOLDER_CACHE_PATH.exists():
        hd = json.loads(HOLDER_CACHE_PATH.read_text(encoding="utf-8"))
        holder_uv = (int(hd["u"]), int(hd["v"]))

    # Precompute valid 3D workspace mask for clean detection
    ws_mask = np.zeros((480, 640), dtype=np.uint8)
    for v in range(0, 480, 4):
        for u in range(0, 640, 4):
            p = prim.pixel_to_table_xyz(u, v, height_m=obj_h_m)
            if p is not None and prim.validate_target_xyz(p)[0]:
                ws_mask[v : v + 4, u : u + 4] = 255

    cam_idx = args.camera if args.camera is not None else prim.camera_index
    cap = open_camera(cam_idx, lock_focus=True)

    win = TkVideoWindow(
        f"SO-101 单目 3D 点哪抓哪 (半高求交={obj_h_m*1000:.0f}mm | 抓高={args.grasp_h_mm:.0f}mm)",
        buttons=[
            ("1. 悬停测试 [v]", "v"),
            ("2. 垂直抓取 [g]", "g"),
            ("3. 投放笔筒 [p]", "p"),
            ("自动抓海绵 [a]", "a"),
            ("回折叠初始位 [h]", "h"),
            ("重拍白天背景 [b]", "b"),
            ("标定偏心 [k]", "k"),
            ("清零偏心 [r]", "r"),
            ("退出 [q]", "q"),
        ],
    )

    selected_uv: tuple[int, int] | None = None
    cal_stage: str | None = None
    cal_center_uv: tuple[int, int] | None = None
    off_mm = np.round(prim.open_jaw_offset_local_m * 1000.0, 1).tolist()
    last_msg = f"顶高={obj_h_m*1000:.0f}mm | 当前偏心={off_mm}mm | 建议先点 [清零偏心 r] 再测左右 [自动抓海绵 a]!"

    try:
        with SafeSO101Arm() as arm:
            low, high = arm.conv.arm_rad_limits()
            while not win.closed:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                vis = frame.copy()

                det = detect_yellow_sponge_top(frame, bg_bgr=bg_bgr, ws_mask=ws_mask, holder_uv=holder_uv)
                if det["detected"]:
                    x, y, w, h = det["bbox"]
                    cx, cy = int(round(det["center"][0])), int(round(det["center"][1]))
                    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 255, 0), 2)
                    cv2.drawMarker(vis, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
                    p_auto = prim.pixel_to_table_xyz(det["center"][0], det["center"][1], height_m=obj_h_m)
                    if p_auto is not None:
                        cv2.putText(
                            vis,
                            f"TopFace ({p_auto[0]*1000:.0f},{p_auto[1]*1000:.0f})mm",
                            (x, max(16, y - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.48,
                            (255, 255, 0),
                            1,
                        )

                q_rad, grip = arm.read_rad()
                p_tip = prim.kin.fk(q_rad)[:3, 3]
                uv_tip, _ = prim.project_base_xyz(p_tip)
                if uv_tip is not None:
                    ut, vt = int(round(uv_tip[0])), int(round(uv_tip[1]))
                    cv2.drawMarker(vis, (ut, vt), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

                click = win.poll_click()
                if click is not None:
                    if cal_stage == "wait_center":
                        cal_center_uv = click
                        cal_stage = "wait_good"
                        last_msg = f"偏心标定 1/2 已记海绵亮顶面中心 {click} -> 现在左键点「能抓准的点」!"
                    elif cal_stage == "wait_good":
                        try:
                            new_off = prim.calibrate_open_jaw_offset_from_clicks(
                                cal_center_uv, click, (low, high), object_view_h_m=obj_h_m
                            )
                            last_msg = (
                                f"纯机械偏心已更新保存! local={np.round(new_off*1000,1).tolist()}mm "
                                "-> 现在测左右两侧 [自动抓海绵 a]!"
                            )
                            print("JAW_OFFSET_SAVED:", new_off * 1000.0, flush=True)
                        except Exception as exc:
                            last_msg = f"偏心标定失败: {exc}"
                        cal_stage = None
                        cal_center_uv = None
                    else:
                        selected_uv = click
                        p_sel = prim.pixel_to_table_xyz(click[0], click[1], height_m=obj_h_m)
                        if p_sel is not None:
                            ok_pos, reason = prim.validate_target_xyz(p_sel)
                            tag = "可达" if ok_pos else f"不可达({reason})"
                            last_msg = (
                                f"已选 ({click[0]},{click[1]}) -> "
                                f"[{p_sel[0]*1000:.0f},{p_sel[1]*1000:.0f},{p_sel[2]*1000:.0f}]mm [{tag}]"
                            )
                            print(last_msg, flush=True)
                        else:
                            last_msg = "点击位置不在桌面平面内"

                if cal_center_uv is not None:
                    cv2.circle(vis, cal_center_uv, 8, (0, 165, 255), 2)
                if selected_uv is not None:
                    sx, sy = selected_uv
                    cv2.drawMarker(vis, (sx, sy), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 22, 2)
                    cv2.circle(vis, (sx, sy), 10, (0, 255, 0), 2)

                win.show(vis, status_text=f"夹爪={grip:.1f}% | {last_msg}")
                key = win.poll_key()
                if key is None:
                    time.sleep(0.015)
                    continue

                if key == "q":
                    break
                try:
                    if key == "r":
                        prim.save_open_jaw_offset(np.zeros(3), sponge_top_h_m=obj_h_m)
                        last_msg = "已清零偏心 [0, 0, 0] mm! 现在先点 [自动抓海绵 a] 或悬停看真实机械偏心!"
                        print("JAW_OFFSET_RESET to [0, 0, 0]", flush=True)
                    elif key == "k":
                        cal_stage = "wait_center"
                        cal_center_uv = None
                        last_msg = "【偏心标定 1/2】左键点击海绵亮顶面正中心!"
                    elif key == "h":
                        last_msg = "正在返回折叠初始位（完全不挡相机视野）..."
                        win.show(vis, status_text=last_msg)
                        prim.move_rest_pose(arm)
                        last_msg = "已回到折叠初始位!"
                    elif key == "b":
                        last_msg = "正在回折叠初始位并重拍白天干净背景（请先拿走海绵）..."
                        win.show(vis, status_text=last_msg)
                        prim.move_rest_pose(arm)
                        time.sleep(0.35)
                        frames = []
                        for _ in range(12):
                            ok_b, fb = cap.read()
                            if ok_b:
                                frames.append(fb)
                            time.sleep(0.03)
                        if frames:
                            bg_bgr = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
                            DATA_DIR.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(BG_CACHE_PATH), bg_bgr)
                            last_msg = "已更新今天白天的干净背景图 (bg_table_clean.png)! 放回海绵即可测试!"
                            print("Updated daytime background image.", flush=True)
                    elif key == "v":
                        if selected_uv is None:
                            last_msg = "请先左键点击目标!"
                        else:
                            last_msg = "正在悬停测试 (7.5cm)..."
                            win.show(vis, status_text=last_msg)
                            res = prim.hover_at_pixel(
                                arm, selected_uv[0], selected_uv[1], height_m=0.075, object_view_h_m=obj_h_m, gripper_norm=args.grip_open
                            )
                            last_msg = f"悬停完成! 误差={res['err_mm']}mm"
                            print("HOVER:", res, flush=True)
                    elif key == "g":
                        if selected_uv is None:
                            last_msg = "请先左键点击海绵!"
                        else:
                            last_msg = "正在执行 14.5cm 高空走廊垂直抓取..."
                            win.show(vis, status_text=last_msg)
                            res = prim.pick_at_pixel(
                                arm, selected_uv[0], selected_uv[1], grasp_height_m=args.grasp_h_mm / 1000.0,
                                object_view_h_m=obj_h_m, grip_open=args.grip_open, grip_close=args.grip_close
                            )
                            last_msg = f"抓起完成! 夹爪={res['gripper_after']}%, 负载={res['gripper_load']}"
                            print("PICK:", res, flush=True)
                    elif key == "a":
                        if not det["detected"]:
                            last_msg = "未检测到海绵（先点 [回观察位 h] 移开臂）"
                        else:
                            cu, cv_ = det["center"]
                            selected_uv = (int(round(cu)), int(round(cv_)))
                            last_msg = f"亮顶面锁定 {selected_uv}，执行抓取..."
                            win.show(vis, status_text=last_msg)
                            res = prim.pick_at_pixel(
                                arm, cu, cv_, grasp_height_m=args.grasp_h_mm / 1000.0,
                                object_view_h_m=obj_h_m, grip_open=args.grip_open, grip_close=args.grip_close
                            )
                            last_msg = f"自动抓起完成! 夹爪={res['gripper_after']}%, 负载={res['gripper_load']}"
                            print("AUTO_PICK:", res, flush=True)
                    elif key == "p":
                        if selected_uv is None:
                            last_msg = "请先左键点击笔筒口中心!"
                        else:
                            last_msg = "正在移至笔筒口上方释放..."
                            win.show(vis, status_text=last_msg)
                            res = prim.place_at_pixel(
                                arm, selected_uv[0], selected_uv[1], drop_height_m=args.drop_h_mm / 1000.0, grip_open=args.grip_open
                            )
                            last_msg = f"投放完成! 目标={res['drop_target_mm']}mm"
                            print("PLACE:", res, flush=True)
                except Exception as exc:
                    last_msg = f"已安全拦截: {exc}"
                    print("BLOCKED:", exc, flush=True)
    finally:
        cap.release()
        win.close()


if __name__ == "__main__":
    main()
