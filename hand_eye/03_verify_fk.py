"""Verify SO-101 FK directions & zero alignment with a live Tkinter dashboard (or --square IK test)."""
from __future__ import annotations

import argparse
import time
import tkinter as tk
import numpy as np

from config import ARM_JOINTS
from kinematics import SO101Kinematics
from robot_io import SafeSO101Arm


def run_fk_gui(kin: SO101Kinematics, arm: SafeSO101Arm):
    root = tk.Tk()
    root.title("SO-101 机械臂 FK 实时核验（只读，不乱动）")
    root.configure(bg="#1e1e1e")
    root.geometry("680x400")
    closed = {"flag": False}

    header = tk.Label(
        root,
        text="核对：夹爪往前伸 -> X增大 | 往左移 -> Y增大 | 往上抬 -> Z增大\n大臂竖直向上 + 小臂与夹爪水平前伸时，5个关节 deg 应接近 0°",
        fg="#9cdcfe",
        bg="#1e1e1e",
        font=("Microsoft YaHei UI", 11, "bold"),
        justify="left",
    )
    header.pack(fill=tk.X, padx=14, pady=(12, 8))

    xyz_var = tk.StringVar(value="等待读取...")
    xyz_lbl = tk.Label(
        root,
        textvariable=xyz_var,
        fg="#4ec9b0",
        bg="#252526",
        font=("Consolas", 16, "bold"),
        pady=12,
    )
    xyz_lbl.pack(fill=tk.X, padx=14, pady=6)

    detail_var = tk.StringVar(value="")
    detail_lbl = tk.Label(
        root,
        textvariable=detail_var,
        fg="#dcdcdc",
        bg="#252526",
        font=("Consolas", 11),
        justify="left",
        anchor="w",
        padx=12,
        pady=10,
    )
    detail_lbl.pack(fill=tk.BOTH, expand=True, padx=14, pady=6)

    tq_var = tk.StringVar(value="当前状态：锁力 ON")

    def toggle_torque():
        if arm.torque_enabled:
            print(">>> Disabling torque (hold the arm!) <<<", flush=True)
            arm.set_torque(False)
            tq_var.set("当前状态：卸力 OFF（请托稳机械臂！可手掰测试方向）")
            btn_tq.configure(text="在当前姿态恢复锁力 [t]", bg="#2d7d46")
        else:
            print(">>> Enabling torque at current pose <<<", flush=True)
            arm.set_torque(True)
            tq_var.set("当前状态：锁力 ON")
            btn_tq.configure(text="托稳后切换卸力 [t]", bg="#c55a11")

    def log_snapshot():
        q_rad, grip = arm.read_rad()
        T = kin.fk(q_rad)
        xyz = T[:3, 3] * 1000.0
        deg = np.rad2deg(q_rad)
        line = (
            f"SNAPSHOT | tip_mm=[{xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}] | "
            f"deg={[round(float(d), 1) for d in deg]} | grip={grip:.1f}"
        )
        print(line, flush=True)
        from config import DATA_DIR
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with (DATA_DIR / "fk_snapshots.txt").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def on_close():
        closed["flag"] = True

    btn_frame = tk.Frame(root, bg="#1e1e1e")
    btn_frame.pack(fill=tk.X, padx=14, pady=(4, 12))

    btn_tq = tk.Button(
        btn_frame,
        text="托稳后切换卸力 [t]",
        command=toggle_torque,
        bg="#c55a11",
        fg="#ffffff",
        font=("Microsoft YaHei UI", 10, "bold"),
        padx=12,
        pady=6,
        relief=tk.FLAT,
    )
    btn_tq.pack(side=tk.LEFT, padx=4)

    tk.Button(
        btn_frame,
        text="记录当前姿态快照 [空格]",
        command=log_snapshot,
        bg="#3a6ea5",
        fg="#ffffff",
        font=("Microsoft YaHei UI", 10, "bold"),
        padx=12,
        pady=6,
        relief=tk.FLAT,
    ).pack(side=tk.LEFT, padx=4)

    tk.Button(
        btn_frame,
        text="核对完毕退出 [q]",
        command=on_close,
        bg="#444444",
        fg="#ffffff",
        font=("Microsoft YaHei UI", 10, "bold"),
        padx=12,
        pady=6,
        relief=tk.FLAT,
    ).pack(side=tk.RIGHT, padx=4)

    tk.Label(root, textvariable=tq_var, fg="#ffd700", bg="#1e1e1e", font=("Microsoft YaHei UI", 10, "bold")).pack(
        anchor="w", padx=16, pady=(0, 8)
    )

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.bind("<Key>", lambda e: toggle_torque() if e.char.lower() == "t" else (log_snapshot() if e.keysym == "space" else (on_close() if e.char.lower() == "q" or e.keysym == "Escape" else None)))
    root.lift()
    root.attributes("-topmost", True)
    root.after(400, lambda: root.attributes("-topmost", False))
    root.focus_force()

    try:
        while not closed["flag"]:
            q_rad, grip = arm.read_rad()
            q_norm = arm.read_norm()
            T = kin.fk(q_rad)
            xyz = T[:3, 3] * 1000.0
            z_dir = T[:3, 2]
            deg = np.rad2deg(q_rad)
            xyz_var.set(f"FK 指尖坐标:  X={xyz[0]:6.1f} mm   Y={xyz[1]:6.1f} mm   Z={xyz[2]:6.1f} mm")
            lines = [f"夹爪指向单位向量 (base): [{z_dir[0]:+.2f}, {z_dir[1]:+.2f}, {z_dir[2]:+.2f}]", ""]
            for i, name in enumerate(ARM_JOINTS):
                lines.append(f"  {name:15s}: {deg[i]:+7.1f} deg   (norm = {q_norm[i]:+6.1f})")
            lines.append(f"  {'gripper':15s}: {grip:7.1f} %")
            detail_var.set("\n".join(lines))
            try:
                root.update_idletasks()
                root.update()
            except tk.TclError:
                break
            time.sleep(0.04)
    finally:
        try:
            root.destroy()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description="Verify SO-101 FK and optional IK square motion.")
    parser.add_argument("--square", action="store_true", help="Run a slow 6cm x 6cm horizontal square around current pose")
    parser.add_argument("--side-mm", type=float, default=60.0, help="Square side length in mm (default: 60)")
    args = parser.parse_args()

    kin = SO101Kinematics()
    with SafeSO101Arm() as arm:
        low, high = arm.conv.arm_rad_limits()
        if not args.square:
            print("SO-101 FK GUI monitor started.", flush=True)
            run_fk_gui(kin, arm)
            print("SO-101 FK GUI monitor closed cleanly.", flush=True)
        else:
            q0, grip0 = arm.read_rad()
            T0 = kin.fk(q0)
            p0 = T0[:3, 3]
            d0 = T0[:3, 2]
            side = args.side_mm / 1000.0
            print(f"Current tip (mm): {np.round(p0 * 1000.0, 1)}, approach dir: {np.round(d0, 3)}", flush=True)
            if p0[2] < 0.05:
                raise RuntimeError(f"Current tip Z={p0[2]*1000:.1f} mm is too low (< 50 mm). Raise the arm first!")
            half = 0.5 * side
            waypoints_xyz = [
                p0 + np.array([+half, -half, 0.0]),
                p0 + np.array([+half, +half, 0.0]),
                p0 + np.array([-half, +half, 0.0]),
                p0 + np.array([-half, -half, 0.0]),
                p0.copy(),
            ]
            q_plan = []
            q_prev = q0.copy()
            for idx, wp in enumerate(waypoints_xyz):
                q_sol, info = kin.ik_position_approach(
                    wp,
                    q_init_rad=q_prev,
                    approach_axis_base=d0,
                    wrist_roll_target_rad=float(q0[4]),
                    limits_rad=(low, high),
                )
                print(
                    f"  WP {idx+1}: target={np.round(wp*1000,1)} mm | "
                    f"ik_err={info['pos_err_mm']:.2f} mm | approach_err={info['approach_err_deg']:.1f} deg",
                    flush=True,
                )
                if info["pos_err_mm"] > 3.0:
                    raise RuntimeError(f"Waypoint {idx+1} unreachable (err={info['pos_err_mm']:.2f} mm). Aborting.")
                q_plan.append(q_sol)
                q_prev = q_sol
            for idx, q_sol in enumerate(q_plan):
                print(f"Moving to WP {idx+1}/{len(q_plan)}...", flush=True)
                arm.move_smooth_rad(q_sol, target_gripper_norm=grip0, duration_s=1.8)
                actual_rad, _ = arm.read_rad()
                actual_p = kin.fk(actual_rad)[:3, 3]
                err_mm = float(np.linalg.norm(actual_p - waypoints_xyz[idx]) * 1000.0)
                print(f"  Reached WP {idx+1}: actual={np.round(actual_p*1000,1)} mm (err={err_mm:.1f} mm)", flush=True)
                time.sleep(0.4)
            print("Square test completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
