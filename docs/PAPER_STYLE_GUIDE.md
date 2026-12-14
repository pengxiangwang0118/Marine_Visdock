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

## 三、图表与表格严格分组规范（禁止 7 方法混画一张图）

所有对比图、柱状图、帕累托散点图与成对轨迹图必须严格按以下两组分别绘制，每张图固定呈现 **4 个方法**：

1. **主对比实验图表（4 个方法）**：
   `ILOS-PID`、`PPO (Calm)`、`PPO (Standard)`、`AP-PPO`
   - 对应产出：`fig1_main_sea_state_kpis.png`、`fig2_main_ood_and_trajectories.png`、表 1A / 表 2A。
2. **消融实验图表（4 个方法）**：
   `AP-PPO`、`AP-PPO (w/o Aux)`、`AP-PPO (w/o Hist.)`、`AP-PPO (w/o DR)`
   - 对应产出：`fig3_ablation_sea_state_kpis.png`、`fig4_ablation_ood_and_trajectories.png`、表 1B / 表 2B。

---

## 四、学术写作与论证范式约束

1. 严格遵循控制与机器人领域顶刊（IEEE T-RO / IEEE T-CST / Ocean Engineering）学术论文风格，围绕以下逻辑闭环展开论证：
   **受扰动欠驱动双体 USV 靠泊 POMDP 建模 → 非对称残差特权 Critic 降方差机理与门控同步隐式物理估计表征 → 多海况与超分布（OOD）定量对比、组件级消融归因与动力学过程解析**。
2. 禁止写成“完成了模块一/二/三开发、搭建了什么软件系统或工程脚本”式的项目说明书、工程周报或竞赛报告体裁。
3. 所有定量断言必须绑定可复现统计证据（样本量 $N$、Wilson 95% 置信区间、精确成对 McNemar $p$ 值），物理量单位与公式须与底层实现严格一致（如推进器总冲量 $\int(|T_L|+|T_R|)\,\mathrm{d}t$，单位 $\mathrm{N\cdot s}$；安全轻触靠泊率严格统计成功停稳且峰值接触力 $\le 180\ \mathrm{N}$、无硬撞码头的回合比例）。
