# SO-101 无深度相机单目手眼几何接口与 Agentic 真机闭环

**零深度相机（仅普通 USB 俯拍 RGB 相机）+ 5-DoF 阻尼 IK + VLM Tool Calling 失败自救闭环**

[English](README.md) | [简体中文](README_zh.md)

[![Robot](https://img.shields.io/badge/Robot-SO--101%205--DoF-143254)](https://github.com/TheRobotStudio/SO-ARM100)
[![Framework](https://img.shields.io/badge/Policy-LeRobot%20%2F%20SmolVLA%20%2F%20ACT-234E7A)](https://github.com/huggingface/lerobot)
[![Calibration](https://img.shields.io/badge/3D%20手眼残差-2.76%20mm-1E8E6E)](#标定精度指标)
[![Real Robot](https://img.shields.io/badge/真机评测-10%2F10%20(100%25)-0F5132)](#真机对照实验结果)

---

## 研究动机：为什么“直接接大模型”在低成本真机上不涨点？

早期我们在 SO-101 真机上尝试用**无手眼标定的 2D 像素伺服 + 中途暂停式 VLM 纠偏**（海绵放入笔筒任务），真机仅获 **3/10 – 4/10**，未能超过纯 SmolVLA 16k（**4/10** 历史基线）。从失败轨迹与日志中，我们定位出四个核心根因：

1. **单目缺深度**：未标定相机内外参时，画面上的 2D 像素偏差无法可靠换算为机械臂基座下的毫米位移；
2. **低成本舵机死区（Deadband）**：Feetech 舵机齿轮间隙与启停死区导致微小伺服步长实际编码器位移为 `0`，误差累积后剧烈过冲；
3. **中途打断破坏 VLA 动作时序**：抓取中途暂停调用 VLM 会切断 SmolVLA 动作块（Action Chunk）连贯性与接触惯性；
4. **观察位偏离训练初态引发 OOD 退化**：从高位张爪姿态而非训练第 0 帧折叠初始位启动策略，会直接导致 VLA 分布外退化。

**核心解法**：将**高层语义验收**与**底层几何控制**彻底解耦——在**零深度相机**条件下构建完整的单目 3D 手眼几何接口，让 SmolVLA 16k 零打断自主执行，完成后折回训练初态由多模态 VLM（`gpt-6.3-astra`）验收并按需发起 Tool Calling 调度 3D 几何原语兜底。

在同初态 10 次严格真机评测中，任务总成功率由同场纯 SmolVLA 16k 的 **2/10**（历史最优 **4/10**）跃升至 **10/10（100%）**，其中 **8 次 VLA 失败全部经几何原语一发救回（8/8）**。

---

## 真机同场景并排对比（同 50 条示范、同桌面）

| ACT 20k + 时间集成（`0/10`） vs. **本方案（`10/10`）** | Diffusion Policy（预训练 ResNet18 8k DDIM） vs. **本方案（`10/10`）** |
| :---: | :---: |
| ![ACT vs Ours](assets/demos/demo_compare_act_vs_ours.gif) | ![DP vs Ours](assets/demos/demo_compare_dp_vs_ours.gif) |
| *左：ACT 开时间集成动作丝滑但抓偏（`0/10`）；右：本方案 VLM 核验 + 3D 几何一发救回* | *左：DP 8k 方向正确但 0.53 s 短视野抽搐缓行；右：本方案远右侧 `[162, -105] mm` 一发入筒* |

---

## 完整双视角真机演示（TOP + WRIST）

| 左侧 VLA 失败 → 几何原语一发救回 | 远右侧 VLA 失败 → 几何原语一发救回 |
| :---: | :---: |
| ![Left Recovery](assets/demos/demo_recovery_left.gif) | ![Right Recovery](assets/demos/demo_recovery_right.gif) |
| *Trial 01：SmolVLA 抓偏 → `gpt-6.3-astra` 调度 3D 抓取（`13.9 s`）→ 一发入筒* | *Trial 10：远右侧 `[162, -105] mm` → `gpt-6.3-astra`（`9.9 s`）→ 一发入筒* |

| 纯 SmolVLA 自主成功（零误判打断） | 语义安全中止（笔筒倾倒保护） |
| :---: | :---: |
| ![VLA Auto Success](assets/demos/demo_vla_auto.gif) | ![Safety Abort](assets/demos/demo_safety_abort.gif) |
| *Trial 08：SmolVLA 自主完成 → VLM 准确核验 `finish`（`12.7 s`）* | *v1 Trial 02：笔筒撞倒 → VLM 识别异常并安全中止，拒绝盲投* |

---

## 系统分层架构

```mermaid
flowchart LR
    A["训练第 0 帧同款折叠初始位"] --> B["Phase 1: 纯 SmolVLA 16k 自主执行<br/>(零中途打断，最长 22s)"]
    B --> C["折回折叠初始位<br/>(获取无遮挡俯拍 + 腕部双视角)"]
    C --> D["Phase 2: 多模态 VLM 语义验收<br/>(gpt-6.3-astra Tool Calling)"]
    D -- "finish" --> E["任务成功结束"]
    D -- "abort<br/>(倒筒 / 不可达死区)" --> F["安全中止"]
    D -- "geometric_pick_and_place(u, v)" --> G["Phase 3: 标定 3D 几何原语<br/>去畸变射线 ∩ 半高平面<br/>+ 单动指偏心补偿 + 5-DoF 阻尼 IK<br/>+ 16 cm 防碰门形轨迹"]
    G --> C
```

---

## 真机对照实验结果

![四阶段消融结果图](assets/ablation_chart.png)

| 实验阶段 / 方案 | Phase 1 纯策略自主 | Phase 3 几何原语救回 | 端到端总成功率 | 关键说明与原始日志 |
| :--- | :---: | :---: | :---: | :--- |
| ACT 20k（开环 `n_action_steps=100`） | 0/8 (0%) | — | **0/8 (0%)** | 轨迹偏离与明显抖动 |
| ACT 20k + 时间集成（`coeff=0.01, steps=1`） | 0/10 (0%) | — | **0/10 (0%)** | 显著消除抖动、动作丝滑，但仍无法准确识别抓取，证伪“纯开环步长过长”假说 |
| Diffusion Policy（从零训练 / 预训练 ResNet18 8k & 16k） | 0% | — | **0%** | 16k + BatchNorm 过拟合跨天光照转反；8k DDIM-12 方向正确但 0.53 s 短视野+舵机死区抽搐缓行 |
| 纯 SmolVLA 16k（50 条示范，历史最优） | 4/10 (40%) | — | **4/10 (40%)** | 初始 10 次真机基线 |
| 无标定 2D Agentic（早期尝试） | — | — | **3/10 – 4/10** | 2D 像素伺服 + 中途暂停，无正向收益 |
| 几何 Agentic v1（在线 VLM + 单点偏心） | 2/10 (20%) | 3/8 (37.5%) | **5/10 (50%)** | 左侧/贴筒区 `3/3`；实测验证倒筒与基座死区安全中止（[日志](docs/results/run1_online_vlm_summary.txt)） |
| **几何 Agentic v2（`gpt-6.3-astra` API + 半高质心 + 纯机械偏心 + 16 cm 门轨）** | **2/10 (20%)** | **8/8 (100%，全一发)** | **10/10 (100%)** | `18/18` 次语义判断准确，中位耗时 `11.95 s`，零误判（[日志](docs/results/run2_api_gpt63_summary.txt)） |

---

## 标定精度指标

仅使用普通 640×480 USB 俯拍 RGB 相机与 A4 打印 ChArUco 板（`hand_eye/assets/charuco_a4_7x5_30mm.pdf`）：

- **相机内参标定**（`02_calibrate_intrinsics.py`，25 视角）：`RMS = 0.684 px`（50 cm 高度约对应 `0.67 mm`）；
- **桌面点触 + 关节零偏联合手眼标定**（`04_calibrate_hand_eye_touch.py`，6 点）：联合优化相机外参与俯仰关节零偏 `[-2.5°, -5.2°, -1.5°]`，平均 3D 残差由 `7.94 mm` 降至 **`2.76 mm`**，拟合桌面平面 Z 标准差仅 **`1.02 mm`**；
- **URDF 5-DoF 阻尼加权 IK**（`kinematics.py`）：纯 NumPy 解析几何雅可比 + 随高度自适应的姿态权重，全工作空间至 170 mm 高度位置解算最大误差 `0.01 mm`；
- **单动指偏心补偿 & 光照无关半高射线求交**（`primitives.py`）：全轮廓质心与海绵半高平面（`17.0 mm`）求交解耦斜拍视差与光照侧影，叠加纯机械张爪偏心 `[+27.4, -2.66, 0.0] mm`，左右全桌面一爪居中夹稳。

---

## 快速复现步骤

```bash
# 1. 安装依赖（建议在已有 lerobot 环境中）
pip install -r requirements.txt

# 2. 100% 比例打印 hand_eye/assets/charuco_a4_7x5_30mm.pdf（确认 5 格 = 150.0 mm）
# 3. 依次完成四步标定与验收
python hand_eye/02_calibrate_intrinsics.py --camera 0
python hand_eye/03_verify_fk.py
python hand_eye/04_calibrate_hand_eye_touch.py --camera 0
python hand_eye/05_verify_reprojection.py --camera 0

# 4. 验证点哪抓哪
python hand_eye/06_click_to_grasp.py --camera 0 --grasp-h-mm 14

# 5. 运行完整 Geometric-Agentic + SmolVLA 闭环评测（配置 .env.example 中对应环境变量）
python hand_eye/07_agentic_smolvla_eval.py --agent-mode api --trials 10 --vla-seconds 22
```

---

## 方法边界（诚实声明）

- **单层桌面平面 + 已知物体高度先验**：无深度相机方案依赖“去畸变射线与已知高度平面求交”；若拓展至多层堆叠、非平面场景或未知高度异形物体，仍需引入深度相机或单目 3D 几何估计。
- **小样本真机统计**：正式对照为每轮 10 次真机样本，所有数据均保留完整分母与原始双视角录像归档。
- **VLM API 延迟波动**：18 次调用中位延迟 `11.95 s`（最快 `3.42 s`），但受中转/上游波动影响偶发单次超时；客户端已采用后台线程异步调用避免界面卡死。

---

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
