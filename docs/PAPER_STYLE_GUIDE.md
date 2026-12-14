# 论文术语、命名与图表规范（单一事实来源）

本规范适用于 `Marine_Visdock` 全项目正文写作、实验表格、统计脚本、Matplotlib 出版图表、以及三维渲染与对比视频标注。所有新增或修改的交付物必须严格遵守以下四项准则。

---

## 一、严禁使用的内部代号与口语称呼

以下内部实验编号、脚本代号与口语简称**严禁**出现在正文、表格、图表图例、坐标标注或视频字幕中：

- 内部代号：`pure6`、`pure9`、`D6`、`D8`、`s42`、`s43`、`s44`、`v3`、`v5`、`v6`、`v7`、`28D`、`priv12`、`res_noaux`、`res_pure6`
- 口语称呼：`冠军 PPO`、`静水 PPO`、`对称 PPO`、`无辅助头`、`去滑窗`、`去域随机`、`传统 ILOS+PID`、`本文 28D 特权 PPO`

---

## 二、全篇图文 100% 统一命名表（一字不差）

> **首次定义规则**：`AP-PPO` 在正文首次出现时定义为 **“融合隐式物理估计的非对称特权近端策略优化算法（Asymmetric Privileged PPO，简称 AP-PPO）”**；此后全篇正文、表格及所有图表统一使用 `AP-PPO`，并在图题中用简短中文注明 **“本文 AP-PPO 方法”** 以确保图表独立可读。

| 唯一标准名称 | 代码 `key` | 类别 | 对应模型权重（`seed=42` 主线基准） | 固定学术配色 / 线型 / 记号 |
| :--- | :--- | :--- | :--- | :--- |
| **`ILOS-PID`** | `ilos_pid` | 经典控制基线 | 经典阻尼 ILOS + 串级 PID 控制器 | 炭灰 `#4B5563` / `-.` / `s` |
| **`PPO (Calm)`** | `ppo_calm` | 无扰动理想静水 RL 基线 | `runs/calm_ppo_baseline_v2/best_actor.pt` | 深藏青 `#1D3557` / `(0,(3,1.5,1,1.5))` / `^` |
| **`PPO (Standard)`** | `ppo_standard` | 标准对称观测 RL 基线 | `runs/v6_final_d6_sym_s42/last_actor.pt` | 钢蓝 `#2E6F9E` / `--` / `o` |
| **`AP-PPO`** | `ap_ppo` | **本文完整方法** | `runs/v6_final_d6_res_pure6_s42/last_actor.pt` | **深海青 `#0F766E` / 粗实线 `-` / `*`** |
| **`AP-PPO (w/o Aux)`** | `ap_ppo_wo_aux` | 消融：去除隐式物理估计分支 | `runs/v6_final_d6_res_noaux_s42/last_actor.pt` | 暗砖红 `#B53838` / `--` / `h` |
| **`AP-PPO (w/o Hist.)`** | `ap_ppo_wo_hist` | 消融：去除历史时序观测滑窗 | `runs/v6_final_d6_res_pure6_h1_s42/last_actor.pt` | 暖赭黄 `#C27D1A` / `-.` / `D` |
| **`AP-PPO (w/o DR)`** | `ap_ppo_wo_dr` | 消融：去除物理域随机化训练 | `runs/v6_final_d6_res_pure6_nodr_s42/last_actor.pt` | 灰紫 `#6D547D` / `:` / `v` |

---

## 三、图表与表格严格分组及极简版式规范（禁止 7 方法混画一张图与 2×2 大拼盘）

所有对比图、柱状图、曲线图与成对轨迹图必须严格按分组绘制，采用 **独立单图（`figures/single/`，供论文单栏精准插图）** 或 **最多 1×2 同主题紧凑双联图（`figures/`，供通栏并排）**，严禁堆砌 2×2 杂烩组图与图内大段解释文字（子图仅保留简洁 `(a)/(b)` 角标，图例全图唯一且只含标准方法名，详细说明写入论文正文图题 Caption）：

1. **训练收敛与隐式物理估计机理图**：
   - 训练曲线（同 DR 课程 4 条公平曲线：`PPO (Standard)`、`AP-PPO (w/o Hist.)`、`AP-PPO (w/o Aux)`、`AP-PPO`）：
     - 双联产出：`fig_train_convergence.png`、`fig_train_critic_mechanism.png`
     - 独立单图：`single/train_return.png`、`single/train_val_sr.png`、`single/train_critic_vloss.png`、`single/train_critic_ev.png`
   - 隐式物理估计实证（`AP-PPO` 零特权常规观测在线反演）：
     - 双联产出：`fig_implicit_estimation.png`
     - 独立单图：`single/implicit_current_scatter.png`、`single/implicit_thrust_tracking.png`
2. **主对比实验图表（严格 4 个方法：`ILOS-PID`、`PPO (Calm)`、`PPO (Standard)`、`AP-PPO`）**：
   - 双联产出：`fig_main_performance.png`（双剖面置信带退化趋势图）、`fig_main_safety.png`（终止事件构成 + 接触力 ECDF）、`fig_main_process.png`（90 kg OOD 成对轨迹与时历）；表格：表 1A / 表 2A
   - 独立单图：`single/main_sr_ribbon.png`、`single/main_safe_ribbon.png`、`single/main_outcome_stack.png`、`single/main_force_ecdf.png`、`single/main_ood_trajectory.png`、`single/main_ood_dynamics.png`
3. **消融实验图表（严格 4 个方法：`AP-PPO`、`AP-PPO (w/o Aux)`、`AP-PPO (w/o Hist.)`、`AP-PPO (w/o DR)`）**：
   - 双联产出：`fig_ablation_performance.png`（双剖面置信带退化趋势图）、`fig_ablation_safety.png`（终止事件构成 + 接触力 ECDF）、`fig_ablation_process.png`（90 kg OOD 成对轨迹与时历）、`fig_mass_robustness.png`（船体总重分层鲁棒性）；表格：表 1B / 表 2B
   - 独立单图：`single/ablation_sr_ribbon.png`、`single/ablation_safe_ribbon.png`、`single/ablation_outcome_stack.png`、`single/ablation_force_ecdf.png`、`single/ablation_ood_trajectory.png`、`single/ablation_ood_dynamics.png`、`single/mass_robustness_sea2.png`、`single/mass_robustness_all.png`

---

## 四、学术写作与论证范式约束

1. 严格遵循控制与机器人领域顶刊（IEEE T-RO / IEEE T-CST / Ocean Engineering）学术论文风格，围绕以下逻辑闭环展开论证：
   **受扰动欠驱动双体 USV 靠泊 POMDP 建模 → 非对称残差特权 Critic 降方差机理与门控同步隐式物理估计表征 → 多海况与超分布（OOD）定量对比、组件级消融归因与动力学过程解析**。
2. 禁止写成“完成了模块一/二/三开发、搭建了什么软件系统或工程脚本”式的项目说明书、工程周报或竞赛报告体裁。
3. 所有定量断言必须绑定可复现统计证据（样本量 $N$、Wilson 95% 置信区间、精确成对 McNemar $p$ 值），物理量单位与公式须与底层实现严格一致（如推进器总冲量 $\int(|T_L|+|T_R|)\,\mathrm{d}t$，单位 $\mathrm{N\cdot s}$；安全轻触靠泊率严格统计成功停稳且峰值接触力 $\le 180\ \mathrm{N}$、无硬撞码头的回合比例）。
