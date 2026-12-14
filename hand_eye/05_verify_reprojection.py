"""Golden verification for SO-101 hand-eye geometric interface (Tkinter GUI)."""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import cv2
import numpy as np

from config import HAND_EYE_PATH, TOP_CAM_INDEX, TOP_INTRINSICS_PATH, open_camera
from geometry import (
    load_hand_eye,
    load_intrinsics,
    pixel_to_plane_base,
    project_point_base_to_pixel,
)
from gui_window import TkVideoWindow
from kinematics import SO101Kinematics
from robot_io import SafeSO101Arm


def main():
    parser = argparse.ArgumentParser(description="Live reprojection & ray-plane click verifier.")
    parser.add_argument("--camera", type=int, default=None, help="Camera index (default: read from top_hand_eye.json)")
    parser.add_argument("--intrinsics", type=Path, default=TOP_INTRINSICS_PATH)
    parser.add_argument("--hand-eye", type=Path, default=HAND_EYE_PATH)
    parser.add_argument("--height-mm", type=float, default=15.0, help="Height offset above tabletop for clicked point (mm)")
    args = parser.parse_args()

    K, D, _ = load_intrinsics(args.intrinsics)
    he = load_hand_eye(args.hand_eye)
    T_base_top = he["T_base_top"]
    plane_n = he["table_plane_n"]
    plane_d = he["table_plane_d"]

    kin = SO101Kinematics(joint_offsets_rad=he["joint_offsets_rad"])
    clicked = {"uv": None, "xyz": None}

    cam_idx = args.camera if args.camera is not None else int(he.get("camera_index", TOP_CAM_INDEX))
    cap = open_camera(cam_idx, lock_focus=True)
    win = TkVideoWindow(
        "SO-101 手眼标定黄金验收（红十字=FK指尖投影 | 左键点桌面=3D坐标）",
        buttons=[
            ("托稳后切换卸力/锁力 [t]", "t"),
            ("退出 [q]", "q"),
        ],
    )

    try:
        with SafeSO101Arm() as arm:
            while not win.closed:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                vis = frame.copy()

                click = win.poll_click()
                if click is not None:
                    cx, cy = click
                    p_base = pixel_to_plane_base(
                        cx, cy, T_base_top, K, D, plane_n, plane_d, height_offset_m=args.height_mm / 1000.0
                    )
                    clicked["uv"] = (cx, cy)
                    clicked["xyz"] = p_base
                    if p_base is not None:
                        print(
                            f"Click ({cx},{cy}) -> base_link XYZ (h=+{args.height_mm:.0f}mm) = "
                            f"[{p_base[0]*1000:.1f}, {p_base[1]*1000:.1f}, {p_base[2]*1000:.1f}] mm"
                        )

                q_rad, grip = arm.read_rad()
                T_ee = kin.fk(q_rad)
                p_tip = T_ee[:3, 3]
                uv, _ = project_point_base_to_pixel(p_tip, T_base_top, K, D)
                if uv is not None:
                    u, v = int(round(uv[0])), int(round(uv[1]))
                    cv2.drawMarker(vis, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
                    cv2.circle(vis, (u, v), 8, (0, 0, 255), 2)
                    cv2.putText(
                        vis,
                        f"FK ({p_tip[0]*1000:.0f},{p_tip[1]*1000:.0f},{p_tip[2]*1000:.0f})mm",
                        (u + 12, v - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        2,
                    )

                if clicked["uv"] is not None and clicked["xyz"] is not None:
                    cx, cy = clicked["uv"]
                    p_c = clicked["xyz"]
                    cv2.drawMarker(vis, (cx, cy), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 18, 2)
                    cv2.putText(
                        vis,
                        f"3D ({p_c[0]*1000:.0f},{p_c[1]*1000:.0f},{p_c[2]*1000:.0f})mm",
                        (cx + 10, cy + 16),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                    )

                tq = "锁力ON" if arm.torque_enabled else "卸力OFF"
                win.show(
                    vis,
                    status_text=f"舵机:{tq} | 托稳机械臂晃动，看红十字是否死死贴住指尖 | 左键点桌面测3D坐标",
                )
                key = win.poll_key()
                if key == "q":
                    break
                elif key == "t":
                    if arm.torque_enabled:
                        print(">>> Torque OFF (hold the arm!) <<<")
                        arm.set_torque(False)
                    else:
                        print(">>> Torque ON <<<")
                        arm.set_torque(True)
                time.sleep(0.015)
    finally:
        cap.release()
        win.close()


if __name__ == "__main__":
    main()
