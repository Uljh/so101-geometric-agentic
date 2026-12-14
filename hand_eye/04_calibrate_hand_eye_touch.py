"""Tabletop Point-Touch Hand-Eye Calibration for SO-101 top camera (Tkinter GUI)."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import cv2
import numpy as np

from config import (
    HAND_EYE_PATH,
    TOP_CAM_INDEX,
    TOP_INTRINSICS_PATH,
    create_charuco_board,
    open_camera,
)
from geometry import (
    fit_plane_from_points,
    invert_T,
    kabsch_rigid_transform,
    load_intrinsics,
)
from gui_window import TkVideoWindow
from kinematics import SO101Kinematics
from robot_io import SafeSO101Arm

DEFAULT_TOUCH_IDS = [0, 5, 23, 18, 2, 21]


def average_rotations(rot_list: list[np.ndarray]) -> np.ndarray:
    M = np.sum(rot_list, axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def estimate_board_pose(cap, win: TkVideoWindow, board, detector, K, D, num_frames: int = 15):
    """Capture num_frames clear views of the static tabletop ChArUco board and average pose."""
    last_frame = None
    msg = "第1步：把标定板平铺粘在桌上，机械臂移开不要挡住板子，按 [空格] 锁定板子位姿"
    print(msg)
    while not win.closed:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01)
            continue
        last_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ch_corners, ch_ids, m_corners, m_ids = detector.detectBoard(gray)
        vis = frame.copy()
        n_ch = 0 if ch_ids is None else len(ch_ids)
        if m_ids is not None and len(m_ids) > 0:
            cv2.aruco.drawDetectedMarkers(vis, m_corners, m_ids)
        if n_ch >= 6:
            cv2.aruco.drawDetectedCornersCharuco(vis, ch_corners, ch_ids, (0, 255, 0))
            obj_pts, img_pts = board.matchImagePoints(ch_corners, ch_ids)
            ok_pnp, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D)
            if ok_pnp:
                cv2.drawFrameAxes(vis, K, D, rvec, tvec, 0.06)
        cv2.putText(
            vis,
            f"Step 1: Lock Static Board | Corners={n_ch}/24",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0) if n_ch >= 16 else (0, 140, 255),
            2,
            cv2.LINE_AA,
        )
        win.show(vis, status_text=f"角点 {n_ch}/24 | {msg}")
        key = win.poll_key()
        if key == "q":
            return None, None
        if key == " ":
            if n_ch < 12:
                msg = f"可见角点太少 ({n_ch}/24)，请确保板子平整且未被遮挡"
                continue
            Rs, ts, reproj_errs = [], [], []
            for _ in range(num_frames * 2):
                ok2, f2 = cap.read()
                if not ok2:
                    continue
                g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
                cc, ci, _, _ = detector.detectBoard(g2)
                if ci is None or len(ci) < 12:
                    continue
                op, ip = board.matchImagePoints(cc, ci)
                ok_p, rv, tv = cv2.solvePnP(op, ip, K, D)
                if not ok_p:
                    continue
                proj, _ = cv2.projectPoints(op, rv, tv, K, D)
                err = float(np.sqrt(np.mean(np.sum((proj - ip) ** 2, axis=2))))
                R_mat, _ = cv2.Rodrigues(rv)
                Rs.append(R_mat)
                ts.append(tv.reshape(3))
                reproj_errs.append(err)
                last_frame = f2.copy()
                if len(Rs) >= num_frames:
                    break
            if len(Rs) < 5:
                msg = "多帧锁定失败，请再按 [空格] 重试"
                continue
            T_top_board = np.eye(4, dtype=float)
            T_top_board[:3, :3] = average_rotations(Rs)
            T_top_board[:3, 3] = np.mean(ts, axis=0)
            print(
                f"Board pose locked from {len(Rs)} frames | mean PnP reproj = {np.mean(reproj_errs):.3f} px "
                f"| board depth Z = {T_top_board[2,3]*1000:.1f} mm"
            )
            return T_top_board, last_frame
        time.sleep(0.01)
    return None, None


def main():
    parser = argparse.ArgumentParser(description="Tabletop point-touch hand-eye calibration for SO-101.")
    parser.add_argument("--camera", type=int, default=TOP_CAM_INDEX)
    parser.add_argument("--intrinsics", type=Path, default=TOP_INTRINSICS_PATH)
    parser.add_argument("--out", type=Path, default=HAND_EYE_PATH)
    args = parser.parse_args()

    K, D, intr_meta = load_intrinsics(args.intrinsics)
    sq_m = float(intr_meta["board"]["square_len_m"])
    mk_m = float(intr_meta["board"]["marker_len_m"])
    _, board, detector = create_charuco_board(sq_m, mk_m)
    all_corner_3d = board.getChessboardCorners()

    kin = SO101Kinematics()
    cap = open_camera(args.camera, lock_focus=True)
    win = TkVideoWindow(
        "SO-101 桌面点触手眼标定",
        buttons=[
            ("锁定/记录当前点 [空格]", " "),
            ("托稳后切换卸力/锁力 [t]", "t"),
            ("撤销上一点 [r]", "r"),
            ("退出 [q]", "q"),
        ],
    )

    try:
        T_top_board, ref_frame = estimate_board_pose(cap, win, board, detector, K, D)
        if T_top_board is None:
            return

        rvec_b, _ = cv2.Rodrigues(T_top_board[:3, :3])
        tvec_b = T_top_board[:3, 3].reshape(3, 1)
        corner_pixels, _ = cv2.projectPoints(all_corner_3d.reshape(-1, 1, 3), rvec_b, tvec_b, K, D)
        corner_pixels = corner_pixels.reshape(-1, 2)

        with SafeSO101Arm() as arm:
            recorded_ids: list[int] = []
            recorded_p_board: list[np.ndarray] = []
            recorded_p_base: list[np.ndarray] = []
            recorded_q_rad: list[list[float]] = []

            while len(recorded_ids) < len(DEFAULT_TOUCH_IDS) and not win.closed:
                cur_idx = len(recorded_ids)
                cid = DEFAULT_TOUCH_IDS[cur_idx]

                ok, frame = cap.read()
                if not ok:
                    frame = ref_frame.copy()
                vis = frame.copy()

                for i, tid in enumerate(DEFAULT_TOUCH_IDS):
                    u, v = int(round(corner_pixels[tid, 0])), int(round(corner_pixels[tid, 1]))
                    if i < cur_idx:
                        cv2.circle(vis, (u, v), 8, (0, 220, 0), 2)
                        cv2.putText(vis, "OK", (u + 8, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
                    elif i == cur_idx:
                        cv2.circle(vis, (u, v), 14, (0, 0, 255), 3)
                        cv2.drawMarker(vis, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
                        cv2.putText(
                            vis,
                            f"TOUCH #{i+1} (ID {tid})",
                            (u + 14, v - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2,
                        )
                    else:
                        cv2.circle(vis, (u, v), 6, (255, 200, 0), 1)

                q_rad, grip = arm.read_rad()
                p_tip = kin.fk(q_rad)[:3, 3]
                tq = "锁力ON" if arm.torque_enabled else "卸力OFF"
                cv2.putText(
                    vis,
                    f"Touch {cur_idx+1}/{len(DEFAULT_TOUCH_IDS)} (ID {cid}) | grip={grip:.1f}",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 255),
                    2,
                )
                win.show(
                    vis,
                    status_text=(
                        f"第 {cur_idx+1}/{len(DEFAULT_TOUCH_IDS)} 点 (红圈 ID={cid}) | 舵机:{tq} | "
                        f"FK指尖=[{p_tip[0]*1000:.1f},{p_tip[1]*1000:.1f},{p_tip[2]*1000:.1f}]mm | 夹爪闭紧点准红圈按空格"
                    ),
                )
                key = win.poll_key()
                if key == "q":
                    print("Aborted by user.")
                    return
                elif key == "t":
                    if arm.torque_enabled:
                        print(">>> Torque OFF (keep holding the arm!) <<<")
                        arm.set_torque(False)
                    else:
                        print(">>> Torque ON at current pose <<<")
                        arm.set_torque(True)
                elif key == "r":
                    if recorded_ids:
                        removed = recorded_ids.pop()
                        recorded_p_board.pop()
                        recorded_p_base.pop()
                        recorded_q_rad.pop()
                        print(f"Undid corner ID {removed}.")
                elif key == " ":
                    qs = []
                    for _ in range(5):
                        qr, _ = arm.read_rad()
                        qs.append(qr)
                    q_avg = np.mean(qs, axis=0)
                    p_b = kin.fk(q_avg)[:3, 3]
                    p_brd = all_corner_3d[cid].copy()
                    recorded_ids.append(cid)
                    recorded_p_board.append(p_brd)
                    recorded_p_base.append(p_b)
                    recorded_q_rad.append(q_avg.tolist())
                    print(
                        f"[{len(recorded_ids)}/{len(DEFAULT_TOUCH_IDS)}] Recorded ID {cid:2d}: "
                        f"board=({p_brd[0]*1000:5.1f},{p_brd[1]*1000:5.1f})mm -> "
                        f"base=({p_b[0]*1000:6.1f},{p_b[1]*1000:6.1f},{p_b[2]*1000:6.1f})mm"
                    )
                time.sleep(0.015)

            if len(recorded_ids) < len(DEFAULT_TOUCH_IDS):
                return

            P_brd = np.asarray(recorded_p_board, dtype=float)
            P_bas = np.asarray(recorded_p_base, dtype=float)
            T_base_board, residuals = kabsch_rigid_transform(P_brd, P_bas)
            T_base_top = T_base_board @ invert_T(T_top_board)
            plane_n, plane_d = fit_plane_from_points(P_bas, up_hint=np.array([0.0, 0.0, 1.0]))

            d_brd, d_bas = [], []
            for i in range(len(P_brd)):
                for j in range(i + 1, len(P_brd)):
                    d_brd.append(np.linalg.norm(P_brd[i] - P_brd[j]))
                    d_bas.append(np.linalg.norm(P_bas[i] - P_bas[j]))
            dist_diffs_mm = (np.array(d_bas) - np.array(d_brd)) * 1000.0
            scale_ratio = float(np.sum(d_bas) / np.sum(d_brd))

            print("=" * 72)
            print("HAND-EYE TOUCH CALIBRATION RESULT")
            for cid, res in zip(recorded_ids, residuals):
                print(f"  Corner ID {cid:2d} residual : {res*1000:.2f} mm")
            print(f"  Mean / Max residual : {residuals.mean()*1000:.2f} / {residuals.max()*1000:.2f} mm")
            print(f"  Pairwise scale ratio: {scale_ratio:.4f} (ideal = 1.0000, mean diff = {dist_diffs_mm.mean():+.2f} mm)")
            print(f"  Top camera in base  : xyz = {np.round(T_base_top[:3,3]*1000, 1)} mm")
            print(f"  Table plane normal  : {np.round(plane_n, 4)}, z_table @ board center = {-plane_d/plane_n[2]*1000:.1f} mm")
            print("=" * 72)

            args.out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "camera_index": args.camera,
                "intrinsics_path": str(args.intrinsics),
                "corner_ids": recorded_ids,
                "points_board_m": P_brd.tolist(),
                "points_base_m": P_bas.tolist(),
                "joints_rad": recorded_q_rad,
                "residuals_mm": [round(float(r * 1000.0), 3) for r in residuals],
                "mean_residual_mm": round(float(residuals.mean() * 1000.0), 3),
                "max_residual_mm": round(float(residuals.max() * 1000.0), 3),
                "pairwise_scale_ratio": round(scale_ratio, 5),
                "T_top_board": T_top_board.tolist(),
                "T_base_board": T_base_board.tolist(),
                "T_base_top": T_base_top.tolist(),
                "table_plane_n": plane_n.tolist(),
                "table_plane_d": float(plane_d),
            }
            args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Saved hand-eye calibration to: {args.out}")
    finally:
        cap.release()
        win.close()


if __name__ == "__main__":
    main()
