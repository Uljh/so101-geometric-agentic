# SO-101 Monocular Geometric-Agentic Manipulation

**Zero-Depth-Camera Hand-Eye Geometric Interface + VLM Closed-Loop Recovery for Low-Cost Robot Arms (SO-101)**

[English](README.md) | [简体中文](README_zh.md)

[![Robot](https://img.shields.io/badge/Robot-SO--101%205--DoF-143254)](https://github.com/TheRobotStudio/SO-ARM100)
[![Framework](https://img.shields.io/badge/Policy-LeRobot%20%2F%20SmolVLA%20%2F%20ACT-234E7A)](https://github.com/huggingface/lerobot)
[![Calibration](https://img.shields.io/badge/3D%20Hand--Eye%20Residual-2.76%20mm-1E8E6E)](#calibration-metrics)
[![Real Robot](https://img.shields.io/badge/Real--Robot%20Eval-10%2F10%20(100%25)-0F5132)](#real-robot-evaluation-results)

---

## Why We Built This

Adding a VLM supervisor directly on top of a low-cost robot arm via **uncalibrated 2D pixel servoing** often fails to improve end-to-end VLA performance (in our earlier attempts on SO-101, uncalibrated 2D Agentic achieved only **3/10 – 4/10**, no better than pure SmolVLA 16k's **4/10** historical baseline).

From real-robot failure trajectories, we isolated four concrete root causes:
1. **No 3D Metric Mapping (Monocular Depth Ambiguity)**: 2D pixel offsets cannot be converted reliably into millimeter displacements without camera intrinsics and hand-eye extrinsics.
2. **Low-Cost Servo Deadband**: Small iterative visual-servoing nudges fall inside Feetech servo gear backlash / deadband (`0` actual encoder movement for sub-unit steps), causing stall-then-overshoot oscillation.
3. **Mid-Rollout Interruption Breaks Action Chunks**: Pausing SmolVLA mid-grasp to query a VLM destroys action-chunk continuity and contact momentum.
4. **OOD Start Pose Degradation**: Launching a VLA policy from an elevated "Home" pose instead of its training frame-0 folded rest pose causes immediate out-of-distribution collapse.

**Our Solution:** Separate **high-level semantics** (VLM post-execution verification & Tool Calling) from **calibrated 3D geometry** (monocular ChArUco + point-touch hand-eye self-calibration, URDF 5-DoF damped weighted IK, lighting-invariant half-height ray-plane intersection, single-moving-finger jaw-offset compensation, and a 16 cm high-clearance gate trajectory) — with **zero depth camera required**.

In a strict same-start 10-trial real-robot evaluation on *"Pick up the sponge and place it into the pen holder"*, end-to-end task success jumped from **2/10** same-run pure SmolVLA 16k (**4/10** historical best) to **10/10 (100%)**, with **8/8 (100%) single-shot geometric recoveries**.

---

## Side-by-Side Real-Robot Comparisons (Same 50 Demos, Same Desk)

| ACT 20k + Temporal Ensembling (`0/10`) vs. **Ours (`10/10`)** | Diffusion Policy (Pretrained ResNet18, 8k DDIM) vs. **Ours (`10/10`)** |
| :---: | :---: |
| ![ACT vs Ours](assets/demos/demo_compare_act_vs_ours.gif) | ![DP vs Ours](assets/demos/demo_compare_dp_vs_ours.gif) |
| *Left: ACT+TE moves smoothly but misses target (`0/10`). Right: Ours recovers in 1 shot.* | *Left: DP R18 8k creeps slowly under 0.5s horizon. Right: Ours nails far-right `[162, -105] mm` in 1 shot.* |

---

## Full Dual-View Closed-Loop Demos (TOP + WRIST)

| Left-Side VLA Failure → Single-Shot Geometric Recovery | Far-Right VLA Failure → Single-Shot Geometric Recovery |
| :---: | :---: |
| ![Left Recovery](assets/demos/demo_recovery_left.gif) | ![Right Recovery](assets/demos/demo_recovery_right.gif) |
| *Trial 01: SmolVLA misses → `gpt-6.3-astra` calls 3D pick-and-place (`13.9 s`) → 1-shot success* | *Trial 10: Far-right `[162, -105] mm` → `gpt-6.3-astra` (`9.9 s`) → 1-shot success* |

| Pure SmolVLA Autonomous Success (Zero False Interruption) | Semantic Safety Abort (Knocked-Over Container) |
| :---: | :---: |
| ![VLA Auto Success](assets/demos/demo_vla_auto.gif) | ![Safety Abort](assets/demos/demo_safety_abort.gif) |
| *Trial 08: SmolVLA succeeds autonomously → VLM verifies `finish` (`12.7 s`)* | *Run 1 Trial 02: Holder knocked over → VLM safely aborts instead of blind dropping* |

---

## System Architecture

```mermaid
flowchart LR
    A["Exact Training Frame-0 Rest Pose"] --> B["Phase 1: Pure SmolVLA 16k Rollout<br/>(Zero Mid-Grasp Interruption, 22s)"]
    B --> C["Fold Back to Rest Pose<br/>(Clear Overhead + Wrist Views)"]
    C --> D["Phase 2: Multimodal VLM Supervisor<br/>(gpt-6.3-astra Tool Calling)"]
    D -- "finish" --> E["Task Complete"]
    D -- "abort<br/>(fallen holder / dead-zone)" --> F["Safe Stop"]
    D -- "geometric_pick_and_place(u, v)" --> G["Phase 3: Calibrated 3D Geometry<br/>Undistort Ray ∩ Half-Height Plane<br/>+ Jaw Offset + 5-DoF Damped IK<br/>+ 16 cm Gate Trajectory"]
    G --> C
```

---

## Real-Robot Evaluation Results

![Ablation Chart](assets/ablation_chart.png)

| System Variant | Phase 1 Pure Policy | Phase 3 Calibrated Geo Recovery | Total Real-Robot Success | Notes |
| :--- | :---: | :---: | :---: | :--- |
| ACT 20k (open-loop `n_action_steps=100`) | 0/8 (0%) | — | **0/8 (0%)** | Severe trajectory drift & jitter |
| ACT 20k + Temporal Ensembling (`coeff=0.01, steps=1`) | 0/10 (0%) | — | **0/10 (0%)** | Eliminates jitter & smooths motion, isolating visual-spatial generalization as the root bottleneck |
| Diffusion Policy (from scratch / ImageNet ResNet18 8k & 16k) | 0% | — | **0%** | 16k + BatchNorm overfits cross-day lighting; 8k DDIM-12 finds left direction but creeps slowly on 0.53 s horizon |
| Pure SmolVLA 16k (50 demos, historical best) | 4/10 (40%) | — | **4/10 (40%)** | Original 10-trial baseline |
| Uncalibrated 2D Agentic (prior attempts) | — | — | **3/10 – 4/10** | 2D pixel servoing + mid-grasp pauses; no gain |
| Geometric-Agentic v1 (online VLM + 1-pt offset) | 2/10 (20%) | 3/8 (37.5%) | **5/10 (50%)** | Left/holder-adjacent `3/3`; validated fallen-holder & base dead-zone safety aborts ([log](docs/results/run1_online_vlm_summary.txt)) |
| **Geometric-Agentic v2 (`gpt-6.3-astra` API + half-height centroid + pure jaw offset + 16 cm gate)** | **2/10 (20%)** | **8/8 (100%, all 1-shot)** | **10/10 (100%)** | `18/18` accurate VLM decisions, median latency `11.95 s`, `0` false-positive interruptions ([log](docs/results/run2_api_gpt63_summary.txt)) |

---

## Calibration Metrics

All calibration is performed with a single standard USB RGB overhead camera (640×480) and a printed A4 ChArUco board (`hand_eye/assets/charuco_a4_7x5_30mm.pdf`):

- **Camera Intrinsics** (`02_calibrate_intrinsics.py`, 25 ChArUco views):
  - $f_x = 506.7$, $f_y = 507.6$, $(c_x, c_y) = (329.0, 232.9)$
  - Reprojection **`RMS = 0.684 px`** (~0.67 mm at 50 cm height)
- **Hand-Eye + Kinematic Joint-Zero Self-Calibration** (`04_calibrate_hand_eye_touch.py`, 6 tabletop touch points):
  - Jointly optimizes `T_base_cam` and pitch joint zero offsets `[-2.5°, -5.2°, -1.5°]`
  - Mean 3D residual reduced from `7.94 mm` → **`2.76 mm`** (min `1.17 mm`, max `4.53 mm`)
  - Fitted tabletop Z standard deviation: **`1.02 mm`** (plane tilt `0.27°`, pairwise scale ratio `1.0066`)
- **5-DoF Damped Weighted IK** (`kinematics.py`):
  - Pure-NumPy analytic geometric Jacobian + height-adaptive orientation weighting (`0.01 mm` max position error across full tabletop workspace up to 170 mm height)
- **Single-Moving-Finger Jaw Offset Compensation** (`primitives.py`):
  - Pure mechanical open-jaw local offset `[+27.4, -2.66, 0.0] mm` decoupled from oblique camera parallax via full-silhouette half-height (`17.0 mm` for 34 mm cube) ray-plane intersection

---

## Repository Structure

```text
so101-geometric-agentic/
├── assets/
│   ├── ablation_chart.png           # 4-stage real-robot ablation figure
│   └── demos/                       # Sped-up dual-view real-robot GIFs
├── docs/results/                    # Raw real-robot evaluation summaries
├── hand_eye/
│   ├── assets/
│   │   ├── charuco_a4_7x5_30mm.pdf  # Printable 300 DPI A4 calibration board
│   │   └── so101_new_calib.urdf     # Official SO-101 kinematic URDF
│   ├── config.py                    # Shared paths & resilient camera opener
│   ├── kinematics.py                # Pure-NumPy URDF FK, analytic Jacobian, 5-DoF IK
│   ├── geometry.py                  # Kabsch SVD, plane fit, undistorted ray-plane intersection
│   ├── gui_window.py                # Native Tkinter + PIL viewer (headless-OpenCV safe)
│   ├── robot_io.py                  # Safe SO-101 arm wrapper (smooth cosine motion + guards)
│   ├── primitives.py                # 3D pick/hover/place primitives + 16 cm gate trajectory
│   ├── vlm_client.py                # Stateless OpenAI-compatible multimodal VLM client
│   ├── 01_generate_board.py         # Generate A4 ChArUco board
│   ├── 02_calibrate_intrinsics.py   # Stage 1: Camera intrinsics
│   ├── 03_verify_fk.py              # Stage 2: Live FK direction & zero verification
│   ├── 04_calibrate_hand_eye_touch.py # Stage 3: Tabletop point-touch hand-eye calibration
│   ├── 05_verify_reprojection.py    # Stage 4: Live fingertip FK-to-pixel golden test
│   ├── 06_click_to_grasp.py         # Click-to-grasp & jaw-offset verification tool
│   ├── 07_agentic_smolvla_eval.py   # Stage 5: Full Geometric-Agentic + SmolVLA 10-trial eval
│   └── 08_eval_policy_standalone.py # Standalone ACT (w/ Temporal Ensembling) / DP / SmolVLA eval
├── .env.example
├── requirements.txt
└── LICENSE
```

---

## Quickstart (Step-by-Step Pipeline)

1. **Install dependencies** (inside your existing `lerobot` environment):
   ```bash
   pip install -r requirements.txt
   ```
2. **Print the ChArUco board** (`hand_eye/assets/charuco_a4_7x5_30mm.pdf`) at 100% scale (verify 5 squares = 150.0 mm).
3. **Run the 4-stage geometric calibration**:
   ```bash
   python hand_eye/02_calibrate_intrinsics.py --camera 0
   python hand_eye/03_verify_fk.py
   python hand_eye/04_calibrate_hand_eye_touch.py --camera 0
   python hand_eye/05_verify_reprojection.py --camera 0
   ```
4. **Verify click-to-grasp** before attaching any VLA/VLM:
   ```bash
   python hand_eye/06_click_to_grasp.py --camera 0 --grasp-h-mm 14
   ```
5. **Run the full Geometric-Agentic + SmolVLA closed loop**:
   ```bash
   export VLM_BASE_URL="https://your-openai-compatible-endpoint/v1"
   export VLM_API_KEY="sk-your-key"
   export VLM_MODEL="gpt-6.3-astra"
   export SMOLVLA_MODEL_DIR="/path/to/smolvla_16k/pretrained_model"

   python hand_eye/07_agentic_smolvla_eval.py --agent-mode api --trials 10 --vla-seconds 22
   ```

---

## Scope & Honest Limitations

- **Planar Tabletop + Known Object Height Prior**: Without a depth camera, monocular 3D localization intersects the undistorted camera ray with a known horizontal plane (`z = table_z + half_object_height`). Extending to stacked objects, non-planar scenes, or arbitrary unknown heights requires a depth sensor or monocular 3D geometry estimator.
- **Evaluation Sample Size**: Real-robot metrics are reported with explicit denominators (`10` trials per formal run).
- **VLM Latency Variance**: While median API latency was `11.95 s` (min `3.42 s`), occasional upstream stalls can reach `>60 s` depending on the API provider; moving the API call to a background thread prevents UI/control freezing.

---

## License

MIT License — see [LICENSE](LICENSE).
