"""Interactive ChArUco camera intrinsics calibration for SO-101 top (or wrist) camera.

Usage:
  python 02_calibrate_intrinsics.py --camera 1 --square-mm 30.0
Controls (keyboard or bottom buttons):
  SPACE : capture current view (aim for 18-25 diverse views covering corners & tilts)
  d     : delete last captured view
  c     : run calibration & save JSON
  q/ESC : quit
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import cv2
import numpy as np

from config import (
    CHARUCO_MARKER_LEN_M,
    CHARUCO_SQUARES_X,
    CHARUCO_SQUARES_Y,
    CHARUCO_SQUARE_LEN_M,
    TOP_CAM_INDEX,
    TOP_INTRINSICS_PATH,
    create_charuco_board,
    open_camera,
)
from gui_window import TkVideoWindow


def main():
    parser = argparse.ArgumentParser(description="Calibrate camera intrinsics with ChArUco board.")
    parser.add_argument("--camera", type=int, default=TOP_CAM_INDEX, help="OpenCV camera index (default: 1 = top)")
    parser.add_argument(
        "--square-mm",
        type=float,
        default=CHARUCO_SQUARE_LEN_M * 1000.0,
        help="Measured square side length in mm (measure 5 squares / 5 with a ruler!)",
    )
    parser.add_argument("--out", type=Path, default=TOP_INTRINSICS_PATH, help="Output intrinsics JSON path")
    args = parser.parse_args()

    square_m = args.square_mm / 1000.0
    marker_m = square_m * (CHARUCO_MARKER_LEN_M / CHARUCO_SQUARE_LEN_M)
    _, board, detector = create_charuco_board(square_m, marker_m)

    cap = open_camera(args.camera, lock_focus=True)
    win = TkVideoWindow(
        f"SO-101 相机内参标定 (Camera {args.camera} | {args.square_mm:.1f}mm)",
        buttons=[
            ("拍照采样 [空格]", " "),
            ("撤销上一张 [d]", "d"),
            ("开始解算并保存 [c]", "c"),
            ("退出 [q]", "q"),
        ],
    )

    all_obj_pts: list[np.ndarray] = []
    all_img_pts: list[np.ndarray] = []
    last_msg = "请把标定板平整贴在硬板上，覆盖画面四角与不同倾角拍 18~25 张"

    print("=" * 64)
    print(f"Camera {args.camera} opened (autofocus disabled where supported).")
    print(f"Board: {CHARUCO_SQUARES_X}x{CHARUCO_SQUARES_Y}, square={args.square_mm:.2f} mm, marker={marker_m*1000:.2f} mm")
    print("=" * 64)

    img_size = None
    try:
        while not win.closed:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            img_size = (frame.shape[1], frame.shape[0])
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)

            vis = frame.copy()
            if marker_ids is not None and len(marker_ids) > 0:
                cv2.aruco.drawDetectedMarkers(vis, marker_corners, marker_ids)
            n_ch = 0 if charuco_ids is None else len(charuco_ids)
            if n_ch > 0:
                cv2.aruco.drawDetectedCornersCharuco(vis, charuco_corners, charuco_ids, (0, 255, 0))

            status = f"Captured: {len(all_obj_pts)} | Visible corners: {n_ch}/24"
            color = (0, 255, 0) if n_ch >= 12 else (0, 140, 255)
            cv2.putText(vis, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
            win.show(vis, status_text=f"已拍 {len(all_obj_pts)} 张 | 当前识别角点 {n_ch}/24 | {last_msg}")

            key = win.poll_key()
            if key == "q":
                break
            elif key == " ":
                if n_ch < 6:
                    last_msg = f"角点太少 ({n_ch}/24)，至少需 >= 6 个，请调整角度"
                    print(last_msg)
                    continue
                obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
                if obj_pts is None or len(obj_pts) < 6:
                    last_msg = "匹配角点不足 6 个，已跳过"
                    continue
                all_obj_pts.append(obj_pts)
                all_img_pts.append(img_pts)
                last_msg = f"已保存第 {len(all_obj_pts)} 张（{len(obj_pts)} 个角点）"
                print(f"[{len(all_obj_pts):02d}] Captured frame with {len(obj_pts)} corners.")
            elif key == "d":
                if all_obj_pts:
                    all_obj_pts.pop()
                    all_img_pts.pop()
                    last_msg = f"已撤销上一张，剩余 {len(all_obj_pts)} 张"
                    print(last_msg)
            elif key == "c":
                if len(all_obj_pts) < 8:
                    last_msg = f"至少需要 8 张（建议 18~25 张），当前只有 {len(all_obj_pts)} 张"
                    print(last_msg)
                    continue
                print(f"Running cv2.calibrateCamera on {len(all_obj_pts)} views...")
                rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
                    all_obj_pts, all_img_pts, img_size, None, None
                )
                per_view = []
                for obj_p, img_p, rv, tv in zip(all_obj_pts, all_img_pts, rvecs, tvecs):
                    proj, _ = cv2.projectPoints(obj_p, rv, tv, K, D)
                    err = float(np.sqrt(np.mean(np.sum((proj - img_p) ** 2, axis=2))))
                    per_view.append(err)
                print("-" * 64)
                print(f"RMS reprojection error : {rms:.4f} px  (target < 0.50 px)")
                print(f"Per-view min / max     : {min(per_view):.4f} / {max(per_view):.4f} px")
                print(f"Camera matrix K:\n{np.round(K, 3)}")
                print(f"Distortion coeffs D    : {np.round(D.ravel(), 5)}")
                print("-" * 64)

                args.out.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "camera_index": args.camera,
                    "image_size": [int(img_size[0]), int(img_size[1])],
                    "board": {
                        "squares_x": CHARUCO_SQUARES_X,
                        "squares_y": CHARUCO_SQUARES_Y,
                        "square_len_m": square_m,
                        "marker_len_m": marker_m,
                    },
                    "num_views": len(all_obj_pts),
                    "rms_reprojection_error_px": float(rms),
                    "per_view_errors_px": [round(e, 4) for e in per_view],
                    "camera_matrix": K.tolist(),
                    "dist_coeffs": D.ravel().tolist(),
                }
                args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                verdict = "优秀!" if rms < 0.5 else ("可用" if rms < 1.0 else "偏大，建议检查板子平整度")
                last_msg = f"标定完成并保存! RMS={rms:.4f} px ({verdict})，可点 [退出]"
                print(f"Saved intrinsics to: {args.out}")
            time.sleep(0.01)
    finally:
        cap.release()
        win.close()


if __name__ == "__main__":
    main()
