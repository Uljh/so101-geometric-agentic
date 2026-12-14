"""Calibrated 3D geometric grasp / hover / place primitives for SO-101.

Uses:
  - top_intrinsics.json (K, D)
  - top_hand_eye.json (T_base_top, table_plane_n/d, refined joint_offsets_rad,
                       optional open_jaw_offset_local_m for single-moving-finger center)
  - SO101Kinematics (5-DoF damped weighted IK)
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import cv2
import numpy as np

from config import HAND_EYE_PATH, TOP_INTRINSICS_PATH
from geometry import (
    load_hand_eye,
    load_intrinsics,
    pixel_to_plane_base,
    project_point_base_to_pixel,
)
from kinematics import SO101Kinematics
from robot_io import SafeSO101Arm


# Safe workspace bounds in base_link frame (meters)
MIN_RADIUS_M = 0.11
MAX_RADIUS_M = 0.365
MIN_TABLE_CLEARANCE_M = 0.006  # Never command tip lower than 6 mm above tabletop

# High-clearance gate corridor to clear tall pen holders (even with 34mm sponge hanging below tip)
SAFE_TRAVEL_H_M = 0.160
DEFAULT_DROP_H_M = 0.170
DEFAULT_OBJECT_VIEW_H_M = 0.017  # Exact half-height of 34mm cubic sponge (lighting-invariant)

# Default gripper normalized openings (0..100)
GRIP_OPEN = 55.0
GRIP_CLOSE = 10.0

# High tucked transition pose (~180mm above table, well clear of tall pen holder) & exact training rest pose
HOME_ARM_DEG = np.array([-3.0, -48.0, 28.0, 62.0, -2.0], dtype=float)
REST_POSE_NORM = np.array([-3.7, -99.2, 97.8, 73.0, -1.4, 1.8], dtype=float)


def detect_yellow_sponge_top(
    bgr_frame: np.ndarray,
    bg_bgr: np.ndarray | None = None,
    ws_mask: np.ndarray | None = None,
    holder_uv: tuple[int, int] | None = None,
    holder_exclude_r: int = 62,
    min_area: float = 500.0,
) -> dict:
    """Lighting-invariant full-silhouette centroid detector for the yellow sponge.

    Mathematically, the centroid of a 3D cuboid's full visible projection (top + side faces)
    corresponds closely to the projection of its 3D geometric center at z = H / 2,
    regardless of daylight/side-lighting direction.
    """
    hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([16, 45, 55]), np.array([45, 255, 255]))
    if ws_mask is not None:
        mask = cv2.bitwise_and(mask, ws_mask)
    if bg_bgr is not None and bg_bgr.shape == bgr_frame.shape:
        lab_cur = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB).astype(np.int16)
        lab_bg = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.int16)
        diff_chroma = np.hypot(lab_cur[:, :, 1] - lab_bg[:, :, 1], lab_cur[:, :, 2] - lab_bg[:, :, 2])
        diff_luma = np.abs(lab_cur[:, :, 0] - lab_bg[:, :, 0])
        fg = ((diff_chroma > 14.0) | ((diff_chroma > 9.0) & (diff_luma > 18.0))).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, fg)
    if holder_uv is not None:
        cv2.circle(mask, (int(holder_uv[0]), int(holder_uv[1])), int(holder_exclude_r), 0, -1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        area = float(cv2.contourArea(c))
        x, y, w, h = cv2.boundingRect(c)
        if min_area <= area <= 18000.0 and 18 <= w <= 140 and 18 <= h <= 140:
            if best is None or area > best[0]:
                best = (area, c, (x, y, w, h))
    if best is None:
        return {"detected": False, "area": 0.0}
    area, c, (x, y, w, h) = best
    M = cv2.moments(c)
    if M["m00"] > 1e-3:
        cx, cy = float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])
    else:
        cx, cy = float(x + w * 0.5), float(y + h * 0.5)
    return {
        "detected": True,
        "bbox": [int(x), int(y), int(w), int(h)],
        "center": [cx, cy],
        "area": area,
    }


class GeometricPrimitives:
    """Deterministic 3D tabletop pick / hover / place primitives backed by hand-eye calibration."""

    def __init__(
        self,
        intrinsics_path: Path = TOP_INTRINSICS_PATH,
        hand_eye_path: Path = HAND_EYE_PATH,
    ):
        self.intrinsics_path = Path(intrinsics_path)
        self.hand_eye_path = Path(hand_eye_path)
        self.K, self.D, self.intr_meta = load_intrinsics(self.intrinsics_path)
        self.he = load_hand_eye(self.hand_eye_path)
        self.T_base_top = self.he["T_base_top"]
        self.plane_n = self.he["table_plane_n"] / np.linalg.norm(self.he["table_plane_n"])
        self.plane_d = float(self.he["table_plane_d"])
        self.camera_index = int(self.he.get("camera_index", 1))
        # Local XY offset (in gripper_frame_link coords) from closed-tip calibration point
        # to the true open-jaw grasp center (due to SO-101's single moving finger).
        self.open_jaw_offset_local_m = np.asarray(
            self.he.get("open_jaw_offset_local_m", [0.0, 0.0, 0.0]), dtype=float
        )
        self.sponge_top_h_m = float(self.he.get("sponge_top_h_m", DEFAULT_OBJECT_VIEW_H_M))
        self.kin = SO101Kinematics(joint_offsets_rad=self.he["joint_offsets_rad"])

    def save_open_jaw_offset(self, offset_local_m: np.ndarray, sponge_top_h_m: float | None = None):
        """Persist calibrated open-jaw local offset (and optional measured sponge top height) into top_hand_eye.json."""
        self.open_jaw_offset_local_m = np.asarray(offset_local_m, dtype=float).reshape(3)
        raw = json.loads(self.hand_eye_path.read_text(encoding="utf-8"))
        raw["open_jaw_offset_local_m"] = [round(float(v), 5) for v in self.open_jaw_offset_local_m]
        if sponge_top_h_m is not None:
            self.sponge_top_h_m = float(sponge_top_h_m)
            raw["sponge_top_h_m"] = round(self.sponge_top_h_m, 4)
        self.hand_eye_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    def calibrate_open_jaw_offset_from_clicks(
        self,
        center_uv: tuple[float, float],
        working_uv: tuple[float, float],
        limits_rad: tuple[np.ndarray, np.ndarray],
        object_view_h_m: float = DEFAULT_OBJECT_VIEW_H_M,
    ) -> np.ndarray:
        """Compute local gripper offset so clicking the visual center lands at working_uv."""
        p_center = self.pixel_to_table_xyz(center_uv[0], center_uv[1], height_m=object_view_h_m)
        p_good = self.pixel_to_table_xyz(working_uv[0], working_uv[1], height_m=object_view_h_m)
        if p_center is None or p_good is None:
            raise ValueError("Invalid clicks for jaw-offset calibration.")
        # Shift in base frame (projected horizontally onto tabletop plane)
        delta_base = p_good - p_center
        delta_base = delta_base - float(np.dot(delta_base, self.plane_n)) * self.plane_n
        # Express in the vertical-grasp gripper frame at p_center so it rotates properly with pan!
        p_ref = p_center - self.table_height_of(p_center) * self.plane_n + 0.015 * self.plane_n
        q_ref, _ = self.solve_vertical_ik(p_ref, np.deg2rad(HOME_ARM_DEG), limits_rad)
        T_ref = self.kin.fk(q_ref)
        # To move open jaw onto p_center, we command closed tip to p_center + delta_base
        offset_local = T_ref[:3, :3].T @ delta_base
        offset_local[2] = 0.0  # pure lateral jaw-center offset
        # Accumulate on top of any existing offset if re-calibrating
        new_offset = self.open_jaw_offset_local_m + offset_local
        self.save_open_jaw_offset(new_offset)
        return new_offset

    def _apply_open_jaw_compensation(
        self,
        p_target_base: np.ndarray,
        limits_rad: tuple[np.ndarray, np.ndarray],
    ) -> np.ndarray:
        """Shift closed-tip command so the open-jaw center lands on p_target_base."""
        if float(np.linalg.norm(self.open_jaw_offset_local_m)) < 1e-5:
            return p_target_base
        # Estimate gripper orientation at this XY
        p_surf = p_target_base - self.table_height_of(p_target_base) * self.plane_n + 0.015 * self.plane_n
        q_est, _ = self.solve_vertical_ik(p_surf, np.deg2rad(HOME_ARM_DEG), limits_rad)
        R_base_tip = self.kin.fk(q_est)[:3, :3]
        delta_base = R_base_tip @ self.open_jaw_offset_local_m
        delta_base = delta_base - float(np.dot(delta_base, self.plane_n)) * self.plane_n
        return p_target_base + delta_base

    def table_height_of(self, p_base: np.ndarray) -> float:
        """Signed height of 3D point p_base above the calibrated tabletop plane (meters)."""
        return float(np.dot(self.plane_n, np.asarray(p_base, dtype=float).reshape(3)) + self.plane_d)

    def pixel_to_table_xyz(self, u: float, v: float, height_m: float = DEFAULT_OBJECT_VIEW_H_M) -> np.ndarray | None:
        return pixel_to_plane_base(
            u, v, self.T_base_top, self.K, self.D, self.plane_n, self.plane_d, height_offset_m=height_m
        )

    def project_base_xyz(self, p_base: np.ndarray) -> tuple[np.ndarray | None, float]:
        return project_point_base_to_pixel(p_base, self.T_base_top, self.K, self.D)

    def validate_target_xyz(self, p_base: np.ndarray) -> tuple[bool, str]:
        p = np.asarray(p_base, dtype=float).reshape(3)
        r = float(np.hypot(p[0], p[1]))
        h = self.table_height_of(p)
        if p[0] < 0.08:
            return False, f"X={p[0]*1000:.1f}mm too close/behind base"
        if r < MIN_RADIUS_M or r > MAX_RADIUS_M:
            return False, f"Radial distance {r*1000:.1f}mm outside safe [{MIN_RADIUS_M*1000:.0f}, {MAX_RADIUS_M*1000:.0f}] mm"
        if h < MIN_TABLE_CLEARANCE_M:
            return False, f"Height {h*1000:.1f}mm below minimum tabletop clearance ({MIN_TABLE_CLEARANCE_M*1000:.0f}mm)"
        return True, "OK"

    def solve_vertical_ik(
        self,
        target_xyz: np.ndarray,
        q_init_rad: np.ndarray,
        limits_rad: tuple[np.ndarray, np.ndarray],
        wrist_roll_rad: float = 0.0,
        max_pos_err_mm: float = 3.0,
    ) -> tuple[np.ndarray, dict]:
        ok, reason = self.validate_target_xyz(target_xyz)
        if not ok:
            raise ValueError(f"Unsafe target {np.round(target_xyz*1000,1)}mm: {reason}")
        h = self.table_height_of(target_xyz)
        approach_down = -self.plane_n
        pan_seed = -float(np.arctan2(target_xyz[1], max(0.05, float(target_xyz[0]) - 0.039)))
        seeds = [
            np.asarray(q_init_rad, dtype=float)[:5],
            np.array([pan_seed, np.deg2rad(20.0), np.deg2rad(5.0), np.deg2rad(65.0), wrist_roll_rad]),
            np.array([pan_seed, np.deg2rad(-25.0), np.deg2rad(25.0), np.deg2rad(65.0), wrist_roll_rad]),
        ]
        aw_schedule = [0.15, 0.03, 0.004] if h <= 0.045 else [0.04, 0.01, 0.002]
        best_q, best_info = None, None
        for aw in aw_schedule:
            for seed in seeds:
                q_sol, info = self.kin.ik_position_approach(
                    target_xyz,
                    q_init_rad=seed,
                    approach_axis_base=approach_down,
                    wrist_roll_target_rad=wrist_roll_rad,
                    pos_weight=25.0,
                    approach_weight=aw,
                    roll_weight=0.05,
                    damping=1e-3,
                    limits_rad=limits_rad,
                    max_iters=220,
                )
                if best_info is None or info["pos_err_mm"] < best_info["pos_err_mm"]:
                    best_q, best_info = q_sol, info
                if info["pos_err_mm"] <= 1.0:
                    return q_sol, info
        if best_info["pos_err_mm"] > max_pos_err_mm:
            raise ValueError(
                f"IK unreachable for {np.round(target_xyz*1000,1)}mm "
                f"(err={best_info['pos_err_mm']:.2f}mm, tilt={best_info['approach_err_deg']:.1f}deg)"
            )
        return best_q, best_info

    def plan_pick_sequence(
        self,
        p_table_surface: np.ndarray,
        q_cur_rad: np.ndarray,
        limits_rad: tuple[np.ndarray, np.ndarray],
        *,
        grasp_height_m: float = 0.014,
        pre_height_m: float = 0.075,
        travel_height_m: float = SAFE_TRAVEL_H_M,
        wrist_roll_rad: float = 0.0,
        apply_jaw_comp: bool = True,
    ) -> dict:
        """Pre-solve and validate high-gate pick waypoints before moving the robot."""
        p_surf = np.asarray(p_table_surface, dtype=float).reshape(3)
        p_surf = p_surf - self.table_height_of(p_surf) * self.plane_n
        if apply_jaw_comp:
            p_surf = self._apply_open_jaw_compensation(p_surf, limits_rad)

        p_gate = p_surf + travel_height_m * self.plane_n
        p_pre = p_surf + pre_height_m * self.plane_n
        p_grasp = p_surf + grasp_height_m * self.plane_n

        q_gate, info_gate = self.solve_vertical_ik(p_gate, q_cur_rad, limits_rad, wrist_roll_rad)
        q_pre, info_pre = self.solve_vertical_ik(p_pre, q_gate, limits_rad, wrist_roll_rad)
        q_grasp, info_grasp = self.solve_vertical_ik(p_grasp, q_pre, limits_rad, wrist_roll_rad)
        return {
            "p_gate": p_gate,
            "p_pre": p_pre,
            "p_grasp": p_grasp,
            "q_gate": q_gate,
            "q_pre": q_pre,
            "q_grasp": q_grasp,
            "errors_mm": {
                "gate": round(info_gate["pos_err_mm"], 2),
                "pre": round(info_pre["pos_err_mm"], 2),
                "grasp": round(info_grasp["pos_err_mm"], 2),
            },
        }

    def move_home(self, arm: SafeSO101Arm, gripper_norm: float | None = None, duration_s: float = 1.4):
        self.ensure_safe_clearance(arm, min_h_m=SAFE_TRAVEL_H_M)
        q_home = np.deg2rad(HOME_ARM_DEG)
        arm.move_smooth_rad(q_home, target_gripper_norm=gripper_norm, duration_s=duration_s)

    def move_rest_pose(self, arm: SafeSO101Arm):
        """Fold arm cleanly back to exact training rest pose (unobstructed top camera view)."""
        self.move_home(arm, gripper_norm=GRIP_OPEN, duration_s=1.1)
        q_rest_rad = arm.conv.arm_norm_to_rad(REST_POSE_NORM[:5])
        arm.move_smooth_rad(q_rest_rad, target_gripper_norm=float(REST_POSE_NORM[5]), duration_s=1.3)

    def ensure_unfolded(self, arm: SafeSO101Arm):
        """If arm is currently folded near rest pose, unfold smoothly to high Home before IK moves."""
        cur_norm = arm.read_norm()
        if cur_norm[1] < -75.0 and cur_norm[2] > 75.0:
            arm.move_smooth_rad(np.deg2rad(HOME_ARM_DEG), target_gripper_norm=GRIP_OPEN, duration_s=1.1)

    def ensure_safe_clearance(self, arm: SafeSO101Arm, min_h_m: float = SAFE_TRAVEL_H_M):
        """Lift straight up into high-clearance corridor before any lateral move (clears tall pen holder)."""
        q_cur, grip = arm.read_rad()
        p_cur = self.kin.fk(q_cur)[:3, 3]
        h_cur = self.table_height_of(p_cur)
        if h_cur < min_h_m - 0.005:
            low, high = arm.conv.arm_rad_limits()
            p_up = p_cur + (min_h_m - h_cur) * self.plane_n
            try:
                q_up, _ = self.solve_vertical_ik(p_up, q_cur, (low, high), wrist_roll_rad=float(q_cur[4]))
                arm.move_smooth_rad(q_up, target_gripper_norm=grip, duration_s=1.0)
            except ValueError:
                # Fallback: raise shoulder/elbow safely toward tucked high pose
                q_high = q_cur.copy()
                q_high[1] = min(q_cur[1], np.deg2rad(-40.0))
                arm.move_smooth_rad(q_high, target_gripper_norm=grip, duration_s=1.2)

    def hover_at_pixel(
        self,
        arm: SafeSO101Arm,
        u: float,
        v: float,
        height_m: float = 0.075,
        object_view_h_m: float = DEFAULT_OBJECT_VIEW_H_M,
        gripper_norm: float = GRIP_OPEN,
    ) -> dict:
        p_obj = self.pixel_to_table_xyz(u, v, height_m=object_view_h_m)
        if p_obj is None:
            raise ValueError("Ray does not intersect tabletop plane.")
        low, high = arm.conv.arm_rad_limits()
        p_surf = p_obj - self.table_height_of(p_obj) * self.plane_n
        p_surf = self._apply_open_jaw_compensation(p_surf, (low, high))
        p_gate = p_surf + SAFE_TRAVEL_H_M * self.plane_n
        p_hover = p_surf + height_m * self.plane_n

        q_cur, _ = arm.read_rad()
        q_gate, _ = self.solve_vertical_ik(p_gate, q_cur, (low, high))
        q_hover, info = self.solve_vertical_ik(p_hover, q_gate, (low, high))

        # Unfold cleanly if starting from folded rest pose, then climb to 14.5cm gate
        self.ensure_unfolded(arm)
        self.ensure_safe_clearance(arm, min_h_m=SAFE_TRAVEL_H_M)
        arm.move_smooth_rad(q_gate, target_gripper_norm=gripper_norm, duration_s=1.4)
        arm.move_smooth_rad(q_hover, target_gripper_norm=gripper_norm, duration_s=0.8)
        time.sleep(0.25)
        q_act, _ = arm.read_rad()
        p_act = self.kin.fk(q_act)[:3, 3]
        return {
            "target_mm": np.round(p_hover * 1000.0, 1).tolist(),
            "actual_mm": np.round(p_act * 1000.0, 1).tolist(),
            "err_mm": round(float(np.linalg.norm(p_act - p_hover) * 1000.0), 2),
            "ik_err_mm": round(info["pos_err_mm"], 2),
        }

    def pick_at_pixel(
        self,
        arm: SafeSO101Arm,
        u: float,
        v: float,
        *,
        grasp_height_m: float = 0.014,
        object_view_h_m: float = DEFAULT_OBJECT_VIEW_H_M,
        pre_height_m: float = 0.075,
        travel_height_m: float = SAFE_TRAVEL_H_M,
        grip_open: float = GRIP_OPEN,
        grip_close: float = GRIP_CLOSE,
    ) -> dict:
        p_obj = self.pixel_to_table_xyz(u, v, height_m=object_view_h_m)
        if p_obj is None:
            raise ValueError("Ray does not intersect tabletop plane.")
        low, high = arm.conv.arm_rad_limits()
        q_cur, _ = arm.read_rad()
        plan = self.plan_pick_sequence(
            p_obj,
            q_cur,
            (low, high),
            grasp_height_m=grasp_height_m,
            pre_height_m=pre_height_m,
            travel_height_m=travel_height_m,
            apply_jaw_comp=True,
        )
        # Unfold cleanly if starting from folded rest pose, then enter 14.5cm gate trajectory
        self.ensure_unfolded(arm)
        self.ensure_safe_clearance(arm, min_h_m=travel_height_m)
        arm.move_smooth_rad(plan["q_gate"], target_gripper_norm=grip_open, duration_s=1.4)
        arm.move_smooth_rad(plan["q_pre"], target_gripper_norm=grip_open, duration_s=0.75)
        time.sleep(0.25)  # settle above target for unidirectional approach
        arm.move_smooth_rad(plan["q_grasp"], target_gripper_norm=grip_open, duration_s=0.80)
        time.sleep(0.20)
        # Hold arm steady, close gripper
        arm.move_smooth_rad(plan["q_grasp"], target_gripper_norm=grip_close, duration_s=0.55)
        time.sleep(0.35)
        # Climb straight back to 14.5cm high corridor (clears pen holder!)
        arm.move_smooth_rad(plan["q_pre"], target_gripper_norm=grip_close, duration_s=0.75)
        arm.move_smooth_rad(plan["q_gate"], target_gripper_norm=grip_close, duration_s=0.85)
        time.sleep(0.20)

        q_act, g_act = arm.read_rad()
        loads = arm.read_load()
        return {
            "target_grasp_mm": np.round(plan["p_grasp"] * 1000.0, 1).tolist(),
            "ik_errors_mm": plan["errors_mm"],
            "lifted_actual_mm": np.round(self.kin.fk(q_act)[:3, 3] * 1000.0, 1).tolist(),
            "gripper_after": round(float(g_act), 1),
            "gripper_load": round(float(loads[5]), 1),
        }

    def place_at_pixel(
        self,
        arm: SafeSO101Arm,
        u: float,
        v: float,
        *,
        penholder_rim_h_m: float = 0.110,
        drop_height_m: float = DEFAULT_DROP_H_M,
        grip_open: float = GRIP_OPEN,
    ) -> dict:
        # Intersect clicked pen-holder opening at rim height (eliminates parallax for tall pen holder!)
        p_rim = self.pixel_to_table_xyz(u, v, height_m=penholder_rim_h_m)
        if p_rim is None:
            raise ValueError("Ray does not intersect pen-holder rim plane.")
        low, high = arm.conv.arm_rad_limits()
        p_surf = p_rim - self.table_height_of(p_rim) * self.plane_n
        p_surf = self._apply_open_jaw_compensation(p_surf, (low, high))
        p_drop = p_surf + drop_height_m * self.plane_n

        q_cur, grip_cur = arm.read_rad()
        q_drop, info = self.solve_vertical_ik(p_drop, q_cur, (low, high))
        self.ensure_safe_clearance(arm, min_h_m=max(SAFE_TRAVEL_H_M, drop_height_m))
        arm.move_smooth_rad(q_drop, target_gripper_norm=grip_cur, duration_s=1.5)
        time.sleep(0.25)
        arm.move_smooth_rad(q_drop, target_gripper_norm=grip_open, duration_s=0.5)
        time.sleep(0.30)
        return {
            "drop_target_mm": np.round(p_drop * 1000.0, 1).tolist(),
            "ik_err_mm": round(info["pos_err_mm"], 2),
        }
