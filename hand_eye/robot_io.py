"""Safe SO-101 follower (and optional leader) I/O wrapper using existing LeRobot calibration."""
from __future__ import annotations

import os
from pathlib import Path
import time
import numpy as np

from config import ALL_JOINTS, FOLLOWER_CALIB_PATH, FOLLOWER_PORT, LEADER_PORT
from kinematics import MotorUnitConverter

# Ensure LeRobot locates the existing calibration directory cleanly
os.environ.setdefault("HF_LEROBOT_CALIBRATION", str(FOLLOWER_CALIB_PATH.parents[2]))

from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig  # noqa: E402


class SafeSO101Arm:
    """Thin safety wrapper over SO101Follower (never drops torque on disconnect)."""

    def __init__(self, port: str = FOLLOWER_PORT, robot_id: str = "follower_arm"):
        self.port = port
        self.robot_id = robot_id
        self.conv = MotorUnitConverter(FOLLOWER_CALIB_PATH)
        cfg = SO101FollowerConfig(
            port=port,
            id=robot_id,
            use_degrees=False,
            max_relative_target=None,
            disable_torque_on_disconnect=False,
            cameras={},
        )
        self.robot = SO101Follower(cfg)
        self.torque_enabled = True
        self._connected = False
        self.on_step_callback = None

    def connect(self, calibrate: bool = False):
        self.robot.connect(calibrate=calibrate)
        self._connected = True
        self.torque_enabled = True

    def disconnect(self):
        if self._connected:
            # Hold current position safely before disconnecting if torque is on
            try:
                if self.torque_enabled:
                    cur = self.read_norm()
                    self.send_norm(cur)
            except Exception:
                pass
            self.robot.disconnect()
            self._connected = False

    def __enter__(self):
        self.connect(calibrate=False)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.disconnect()

    def set_torque(self, enabled: bool):
        if enabled:
            # First sync goal to current actual position so enabling torque causes zero jump!
            cur = self.read_norm()
            self.robot.bus.enable_torque()
            self.send_norm(cur)
            self.torque_enabled = True
        else:
            self.robot.bus.disable_torque()
            self.torque_enabled = False

    def read_norm(self) -> np.ndarray:
        obs = self.robot.get_observation()
        return np.array([float(obs[f"{name}.pos"]) for name in ALL_JOINTS], dtype=float)

    def read_rad(self) -> tuple[np.ndarray, float]:
        """Return (arm_5_rad, gripper_norm_0_100)."""
        n = self.read_norm()
        return self.conv.arm_norm_to_rad(n[:5]), float(n[5])

    def read_load(self) -> np.ndarray:
        """Read Present_Load for all 6 servos (useful for grasp verification)."""
        loads = self.robot.bus.sync_read("Present_Load", normalize=False)
        return np.array([float(loads[name]) for name in ALL_JOINTS], dtype=float)

    def send_norm(self, norm_6: np.ndarray):
        arr = np.asarray(norm_6, dtype=float).reshape(6)
        action = {f"{name}.pos": float(arr[i]) for i, name in enumerate(ALL_JOINTS)}
        self.robot.send_action(action)

    def send_rad(self, arm_5_rad: np.ndarray, gripper_norm: float):
        n5 = self.conv.arm_rad_to_norm(arm_5_rad)
        n6 = np.append(n5, float(np.clip(gripper_norm, 0.0, 100.0)))
        self.send_norm(n6)

    def move_smooth_rad(
        self,
        target_arm_rad: np.ndarray,
        target_gripper_norm: float | None = None,
        duration_s: float = 1.5,
        hz: float = 30.0,
        max_tracking_err_norm: float = 22.0,
        max_speed_norm_per_s: float = 35.0,
    ):
        """Smooth cosine-interpolated move in normalized joint space with speed scaling & tracking guard."""
        if not self.torque_enabled:
            raise RuntimeError("Torque is disabled; enable torque before commanding motion.")
        start_norm = self.read_norm()
        end_norm = np.zeros(6, dtype=float)
        end_norm[:5] = self.conv.arm_rad_to_norm(target_arm_rad)
        end_norm[5] = start_norm[5] if target_gripper_norm is None else float(np.clip(target_gripper_norm, 0.0, 100.0))

        # Auto-extend duration for large joint swings so Feetech servos track smoothly without lagging
        max_delta = float(np.max(np.abs(end_norm[:5] - start_norm[:5])))
        actual_duration = max(float(duration_s), max_delta / float(max_speed_norm_per_s))

        steps = max(2, int(round(actual_duration * hz)))
        dt = 1.0 / hz
        for k in range(1, steps + 1):
            t0 = time.perf_counter()
            alpha = 0.5 * (1.0 - np.cos(np.pi * k / steps))
            cmd = (1.0 - alpha) * start_norm + alpha * end_norm
            self.send_norm(cmd)
            actual = self.read_norm()
            diffs = np.abs(actual[:5] - cmd[:5])
            worst_i = int(np.argmax(diffs))
            err = float(diffs[worst_i])
            if err > max_tracking_err_norm:
                # Hold actual safely
                self.send_norm(actual)
                raise RuntimeError(
                    f"Safety stop: {ALL_JOINTS[worst_i]} tracking error {err:.2f} > {max_tracking_err_norm:.1f} "
                    f"norm units at step {k}/{steps}"
                )
            if self.on_step_callback is not None:
                self.on_step_callback()
            sleep_s = dt - (time.perf_counter() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
