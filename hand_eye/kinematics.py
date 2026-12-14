"""Pure-NumPy URDF FK & 5-DoF Damped Least Squares IK for SO-101.

Also provides exact lossless conversion between LeRobot normalized motor values
([-100, 100] / [0, 100]) and physical joint angles (degrees / radians) matching
lerobot.motors.motors_bus.MotorsBus._normalize / _unnormalize.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from config import (
    ALL_JOINTS,
    ARM_JOINTS,
    FOLLOWER_CALIB_PATH,
    STS3215_MAX_RES,
    URDF_PATH,
)


def _rpy_to_rot(rpy: np.ndarray) -> np.ndarray:
    """URDF fixed-axis XYZ (roll, pitch, yaw) -> Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def _axis_angle_to_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues formula for rotation around unit axis by angle (rad)."""
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-12 or abs(angle) < 1e-15:
        return np.eye(3)
    ux, uy, uz = a / n
    c = np.cos(angle)
    s = np.sin(angle)
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def rot_to_rotvec(R: np.ndarray) -> np.ndarray:
    """SO(3) rotation matrix -> 3D rotation vector (axis * angle)."""
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(tr))
    if theta < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - theta < 1e-4:
        # Near pi: pick axis from diagonal
        diag = np.clip((np.diag(R) + 1.0) * 0.5, 0.0, 1.0)
        axis = np.sqrt(diag)
        if R[2, 1] - R[1, 2] < 0:
            axis[0] = -axis[0]
        if R[0, 2] - R[2, 0] < 0:
            axis[1] = -axis[1]
        if R[1, 0] - R[0, 1] < 0:
            axis[2] = -axis[2]
        n = np.linalg.norm(axis)
        return (axis / n) * theta if n > 1e-9 else np.array([theta, 0.0, 0.0])
    return (theta / (2.0 * np.sin(theta))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
    )


@dataclass
class URDFJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_T: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


class MotorUnitConverter:
    """Lossless converter between LeRobot normalized units, raw ticks, and physical degrees/radians."""

    def __init__(self, calib_path: Path = FOLLOWER_CALIB_PATH):
        self.calib_path = Path(calib_path)
        self.calib = json.loads(self.calib_path.read_text(encoding="utf-8"))

    def norm_to_raw(self, norm_6: np.ndarray) -> np.ndarray:
        norm_6 = np.asarray(norm_6, dtype=float)
        raw = np.zeros(6, dtype=float)
        for i, name in enumerate(ALL_JOINTS):
            c = self.calib[name]
            rmin, rmax, dm = float(c["range_min"]), float(c["range_max"]), int(c["drive_mode"])
            v = float(norm_6[i])
            if name == "gripper":
                v = 100.0 - v if dm else v
                v = float(np.clip(v, 0.0, 100.0))
                raw[i] = (v / 100.0) * (rmax - rmin) + rmin
            else:
                v = -v if dm else v
                v = float(np.clip(v, -100.0, 100.0))
                raw[i] = ((v + 100.0) / 200.0) * (rmax - rmin) + rmin
        return raw

    def raw_to_norm(self, raw_6: np.ndarray) -> np.ndarray:
        raw_6 = np.asarray(raw_6, dtype=float)
        norm = np.zeros(6, dtype=float)
        for i, name in enumerate(ALL_JOINTS):
            c = self.calib[name]
            rmin, rmax, dm = float(c["range_min"]), float(c["range_max"]), int(c["drive_mode"])
            bv = float(np.clip(raw_6[i], rmin, rmax))
            if name == "gripper":
                n = ((bv - rmin) / (rmax - rmin)) * 100.0
                norm[i] = 100.0 - n if dm else n
            else:
                n = (((bv - rmin) / (rmax - rmin)) * 200.0) - 100.0
                norm[i] = -n if dm else n
        return norm

    def raw_to_deg(self, raw_6: np.ndarray) -> np.ndarray:
        raw_6 = np.asarray(raw_6, dtype=float)
        deg = np.zeros(6, dtype=float)
        for i, name in enumerate(ALL_JOINTS):
            c = self.calib[name]
            mid = 0.5 * (float(c["range_min"]) + float(c["range_max"]))
            deg[i] = (float(raw_6[i]) - mid) * 360.0 / STS3215_MAX_RES
        return deg

    def deg_to_raw(self, deg_6: np.ndarray) -> np.ndarray:
        deg_6 = np.asarray(deg_6, dtype=float)
        raw = np.zeros(6, dtype=float)
        for i, name in enumerate(ALL_JOINTS):
            c = self.calib[name]
            mid = 0.5 * (float(c["range_min"]) + float(c["range_max"]))
            raw[i] = float(deg_6[i]) * STS3215_MAX_RES / 360.0 + mid
        return raw

    def norm_to_rad(self, norm_6: np.ndarray) -> np.ndarray:
        return np.deg2rad(self.raw_to_deg(self.norm_to_raw(norm_6)))

    def rad_to_norm(self, rad_6: np.ndarray) -> np.ndarray:
        return self.raw_to_norm(self.deg_to_raw(np.rad2deg(rad_6)))

    def arm_norm_to_rad(self, norm_5: np.ndarray) -> np.ndarray:
        padded = np.zeros(6, dtype=float)
        padded[:5] = np.asarray(norm_5, dtype=float)[:5]
        return self.norm_to_rad(padded)[:5]

    def arm_rad_to_norm(self, rad_5: np.ndarray) -> np.ndarray:
        padded = np.zeros(6, dtype=float)
        padded[:5] = np.asarray(rad_5, dtype=float)[:5]
        return self.rad_to_norm(padded)[:5]

    def arm_rad_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Hardware calibrated joint limits in radians for the 5 arm joints."""
        low = self.arm_norm_to_rad(np.full(5, -100.0))
        high = self.arm_norm_to_rad(np.full(5, 100.0))
        return np.minimum(low, high), np.maximum(low, high)


class SO101Kinematics:
    """Serial chain FK and 5-DoF damped weighted IK parsed directly from URDF."""

    def __init__(
        self,
        urdf_path: Path = URDF_PATH,
        base_link: str = "base_link",
        tip_link: str = "gripper_frame_link",
        joint_offsets_rad: np.ndarray | None = None,
        tip_offset_local: np.ndarray | None = None,
    ):
        self.urdf_path = Path(urdf_path)
        self.base_link = base_link
        self.tip_link = tip_link
        self.chain = self._parse_chain(self.urdf_path, base_link, tip_link)
        self.revolute_joints = [j for j in self.chain if j.joint_type == "revolute"]
        if [j.name for j in self.revolute_joints] != ARM_JOINTS:
            raise ValueError(
                f"Unexpected joint chain {[j.name for j in self.revolute_joints]} != {ARM_JOINTS}"
            )
        self.urdf_lower = np.array([j.lower for j in self.revolute_joints], dtype=float)
        self.urdf_upper = np.array([j.upper for j in self.revolute_joints], dtype=float)
        self.joint_offsets_rad = (
            np.zeros(5, dtype=float)
            if joint_offsets_rad is None
            else np.asarray(joint_offsets_rad, dtype=float).copy()
        )
        # Optional fine offset in gripper_frame_link coordinates (e.g., exact closed-tip point)
        self.tip_offset_local = (
            np.zeros(3, dtype=float)
            if tip_offset_local is None
            else np.asarray(tip_offset_local, dtype=float).copy()
        )

    @staticmethod
    def _parse_chain(urdf_path: Path, base_link: str, tip_link: str) -> list[URDFJoint]:
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        by_child: dict[str, URDFJoint] = {}
        for j in root.findall("joint"):
            name = j.attrib["name"]
            jtype = j.attrib["type"]
            parent = j.find("parent").attrib["link"]
            child = j.find("child").attrib["link"]
            origin = j.find("origin")
            xyz = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            axis_el = j.find("axis")
            axis = np.fromstring(axis_el.attrib.get("xyz", "0 0 1"), sep=" ") if axis_el is not None else np.array([0.0, 0.0, 1.0])
            lim = j.find("limit")
            lower = float(lim.attrib.get("lower", -np.pi)) if lim is not None else -np.pi
            upper = float(lim.attrib.get("upper", np.pi)) if lim is not None else np.pi
            by_child[child] = URDFJoint(
                name=name,
                joint_type=jtype,
                parent=parent,
                child=child,
                origin_T=_make_T(_rpy_to_rot(rpy), xyz),
                axis=axis,
                lower=lower,
                upper=upper,
            )
        chain: list[URDFJoint] = []
        cur = tip_link
        while cur != base_link:
            if cur not in by_child:
                raise ValueError(f"Broken URDF chain: cannot reach {base_link} from {tip_link} (stuck at {cur})")
            joint = by_child[cur]
            chain.append(joint)
            cur = joint.parent
        chain.reverse()
        return chain

    def fk_all(self, q_rad: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return (T_base_tip, dict of link_name -> T_base_link)."""
        q = np.asarray(q_rad, dtype=float)[:5] + self.joint_offsets_rad
        T = np.eye(4, dtype=float)
        frames = {self.base_link: T.copy()}
        idx = 0
        for j in self.chain:
            T = T @ j.origin_T
            if j.joint_type == "revolute":
                T = T @ _make_T(_axis_angle_to_rot(j.axis, float(q[idx])), np.zeros(3))
                idx += 1
            frames[j.child] = T.copy()
        if np.linalg.norm(self.tip_offset_local) > 0:
            T = T @ _make_T(np.eye(3), self.tip_offset_local)
            frames[self.tip_link + "_offset"] = T.copy()
        return T, frames

    def fk(self, q_rad: np.ndarray) -> np.ndarray:
        """Forward kinematics: 5 joint angles (rad) -> 4x4 T_base_tip."""
        T, _ = self.fk_all(q_rad)
        return T

    def jacobian(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Analytic 6x5 geometric Jacobian [J_v; J_w] in base_link frame, plus T_base_tip."""
        q = np.asarray(q_rad, dtype=float)[:5] + self.joint_offsets_rad
        T = np.eye(4, dtype=float)
        joint_origins = []
        joint_axes = []
        idx = 0
        for j in self.chain:
            T = T @ j.origin_T
            if j.joint_type == "revolute":
                # Rotation axis is expressed in the joint frame before/after rotation (same vector)
                joint_origins.append(T[:3, 3].copy())
                axis_world = T[:3, :3] @ (j.axis / np.linalg.norm(j.axis))
                joint_axes.append(axis_world)
                T = T @ _make_T(_axis_angle_to_rot(j.axis, float(q[idx])), np.zeros(3))
                idx += 1
        if np.linalg.norm(self.tip_offset_local) > 0:
            T = T @ _make_T(np.eye(3), self.tip_offset_local)
        p_tip = T[:3, 3]
        J = np.zeros((6, 5), dtype=float)
        for i in range(5):
            z_i = joint_axes[i]
            J[:3, i] = np.cross(z_i, p_tip - joint_origins[i])
            J[3:, i] = z_i
        return J, T

    def ik_position_approach(
        self,
        target_xyz: np.ndarray,
        q_init_rad: np.ndarray,
        approach_axis_base: np.ndarray | None = np.array([0.0, 0.0, -1.0]),
        *,
        tip_local_approach_axis: np.ndarray = np.array([0.0, 0.0, 1.0]),
        wrist_roll_target_rad: float | None = 0.0,
        pos_weight: float = 1.0,
        approach_weight: float = 0.20,
        roll_weight: float = 0.05,
        damping: float = 1e-3,
        max_iters: int = 120,
        pos_tol_m: float = 5e-4,
        limits_rad: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, dict]:
        """5-DoF friendly IK: locks 3D position + optional gripper pointing direction + optional wrist roll.

        Avoids over-constraining the impossible yaw DoF on a 5-DoF arm.
        """
        target_xyz = np.asarray(target_xyz, dtype=float).reshape(3)
        q = np.asarray(q_init_rad, dtype=float)[:5].copy()
        if limits_rad is None:
            low = self.urdf_lower - self.joint_offsets_rad
            high = self.urdf_upper - self.joint_offsets_rad
        else:
            low, high = np.asarray(limits_rad[0], dtype=float), np.asarray(limits_rad[1], dtype=float)
        q = np.clip(q, low, high)

        if approach_axis_base is not None:
            d_des = np.asarray(approach_axis_base, dtype=float).reshape(3)
            d_des = d_des / np.linalg.norm(d_des)
        else:
            d_des = None
        a_local = np.asarray(tip_local_approach_axis, dtype=float).reshape(3)
        a_local = a_local / np.linalg.norm(a_local)

        pos_err_norm = float("inf")
        approach_err_deg = 0.0
        for it in range(max_iters):
            J, T = self.jacobian(q)
            p_err = target_xyz - T[:3, 3]
            pos_err_norm = float(np.linalg.norm(p_err))

            rows_J = [pos_weight * J[:3, :]]
            rows_e = [pos_weight * p_err]

            if d_des is not None and approach_weight > 0:
                d_cur = T[:3, :3] @ a_local
                # Error rotation vector aligning d_cur -> d_des: cross(d_cur, d_des)
                # Using exact angle-axis magnitude for large angles
                cross = np.cross(d_cur, d_des)
                sin_th = float(np.linalg.norm(cross))
                cos_th = float(np.clip(np.dot(d_cur, d_des), -1.0, 1.0))
                angle = float(np.arctan2(sin_th, cos_th))
                approach_err_deg = float(np.rad2deg(angle))
                if sin_th > 1e-8:
                    rot_err = (angle / sin_th) * cross
                elif cos_th < 0:
                    # 180 deg flip: pick any perpendicular axis
                    perp = np.cross(d_cur, np.array([1.0, 0.0, 0.0]))
                    if np.linalg.norm(perp) < 1e-6:
                        perp = np.cross(d_cur, np.array([0.0, 1.0, 0.0]))
                    rot_err = (perp / np.linalg.norm(perp)) * np.pi
                else:
                    rot_err = np.zeros(3)
                # Derivative of d_cur = w x d_cur = -[d_cur]_x J_w -> align via J_w projected orthogonal to d_cur
                P_orth = np.eye(3) - np.outer(d_cur, d_cur)
                rows_J.append(approach_weight * (P_orth @ J[3:, :]))
                rows_e.append(approach_weight * rot_err)

            if wrist_roll_target_rad is not None and roll_weight > 0:
                j_roll = np.zeros((1, 5), dtype=float)
                j_roll[0, 4] = roll_weight
                rows_J.append(j_roll)
                rows_e.append(np.array([roll_weight * (float(wrist_roll_target_rad) - q[4])]))

            A = np.vstack(rows_J)
            b = np.concatenate(rows_e)
            # Damped least squares: (A^T A + lambda I) dq = A^T b
            H = A.T @ A + damping * np.eye(5)
            dq = np.linalg.solve(H, A.T @ b)
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.25:
                dq *= 0.25 / step_norm
            q_next = np.clip(q + dq, low, high)
            if pos_err_norm < pos_tol_m and float(np.linalg.norm(q_next - q)) < 1e-5:
                q = q_next
                break
            q = q_next

        T_final = self.fk(q)
        pos_err_m = float(np.linalg.norm(target_xyz - T_final[:3, 3]))
        if d_des is not None:
            d_cur = T_final[:3, :3] @ a_local
            approach_err_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(d_cur, d_des), -1.0, 1.0))))
        info = {
            "converged": bool(pos_err_m <= 0.005),
            "pos_err_mm": pos_err_m * 1000.0,
            "approach_err_deg": approach_err_deg,
            "iters": it + 1,
            "T_final": T_final,
        }
        return q, info


def _self_test():
    kin = SO101Kinematics()
    conv = MotorUnitConverter()
    q0 = np.zeros(5)
    T0, frames = kin.fk_all(q0)
    print("=== SO-101 URDF Zero Pose (q = 0 rad) ===")
    for name, Tf in frames.items():
        p = Tf[:3, 3] * 1000.0
        print(f"  {name:20s}: xyz = [{p[0]:7.2f}, {p[1]:7.2f}, {p[2]:7.2f}] mm")
    print(f"  tip Z-axis in base at q=0: {np.round(T0[:3, 2], 4)}")
    print(f"  tip X-axis in base at q=0: {np.round(T0[:3, 0], 4)}")

    # 1. Verify analytic Jacobian vs finite differences
    rng = np.random.default_rng(42)
    max_j_err = 0.0
    for _ in range(10):
        q = rng.uniform(-0.8, 0.8, size=5)
        J, T = kin.jacobian(q)
        J_num = np.zeros((6, 5))
        eps = 1e-6
        for i in range(5):
            dq = np.zeros(5)
            dq[i] = eps
            Tp = kin.fk(q + dq)
            Tm = kin.fk(q - dq)
            J_num[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * eps)
            dR = Tp[:3, :3] @ Tm[:3, :3].T
            J_num[3:, i] = rot_to_rotvec(dR) / (2 * eps)
        max_j_err = max(max_j_err, float(np.max(np.abs(J - J_num))))
    print(f"Jacobian finite-diff max error: {max_j_err:.2e}")
    assert max_j_err < 1e-5, f"Jacobian mismatch: {max_j_err}"

    # 2. Verify MotorUnitConverter round-trip
    sample_norm = np.array([-35.0, 22.5, -18.0, 45.0, 10.0, 62.0])
    rt_norm = conv.rad_to_norm(conv.norm_to_rad(sample_norm))
    assert np.max(np.abs(sample_norm - rt_norm)) < 1e-9
    low, high = conv.arm_rad_limits()
    print(f"MotorUnitConverter OK | calibrated limits (deg): low={np.round(np.rad2deg(low),1)}, high={np.round(np.rad2deg(high),1)}")

    # 3. Verify FK -> IK round-trip on random workspace poses
    errs = []
    for _ in range(20):
        q_gt = rng.uniform(low * 0.6, high * 0.6)
        T_gt = kin.fk(q_gt)
        q_sol, info = kin.ik_position_approach(
            T_gt[:3, 3],
            q_init_rad=q_gt + rng.uniform(-0.25, 0.25, size=5),
            approach_axis_base=T_gt[:3, 2],
            wrist_roll_target_rad=float(q_gt[4]),
            limits_rad=(low, high),
        )
        errs.append(info["pos_err_mm"])
    print(f"IK round-trip (20 random poses): max_err={max(errs):.3f} mm, mean_err={np.mean(errs):.3f} mm")
    assert max(errs) < 1.0, f"IK error too large: {max(errs)}"
    print("ALL KINEMATICS SELF-TESTS PASSED!")


if __name__ == "__main__":
    _self_test()
