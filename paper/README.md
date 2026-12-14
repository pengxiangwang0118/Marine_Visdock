# Thesis Workspace (`paper/`)

本目录统一采用**英文文件夹命名**，集中存放本科毕业论文写作、插图、数据表、视频素材与答辩准备的全部材料。

- Git 仅跟踪本目录结构与说明文档（`README.md` 与各子目录 `.gitkeep`），不会把 `.docx`、`.pdf`、`.pptx`、高清 `.png` 或 `.mp4` 塞进 Git 仓库历史；切换分支时本地文稿与图片绝对安全不受影响。

## 目录规划与当前落点

```text
paper/
├── manuscript/         # 论文正文、开题/研究思路草稿（已归入你原有的 2 份 .docx 文档）
├── references/         # 参考文献 PDF（已归入原有的 MarineGym / RMA / Diffusion Policy 3 篇 PDF）
├── figures/            # 已审定的论文出版级配图（seed=42，统一 Nature/Science 配色，已同步拷贝就绪）
│   ├── fig_train_convergence.png       # 训练收敛双联图（回合回报 + 多海况验证成功率）
│   ├── fig_train_critic_mechanism.png  # Critic 降方差机理双联图（L_V + EV）
│   ├── fig_implicit_estimation.png     # 零特权隐式物理估计双联图（横向海流 + 滞后推力）
│   ├── fig_main_performance.png        # 主对比 4 方法双剖面置信带退化趋势图
│   ├── fig_main_process.png            # 主对比 4 方法 90 kg OOD 成对轨迹与动力学时历
│   ├── fig_ablation_performance.png    # 消融 4 方法双剖面置信带退化趋势图
│   ├── fig_ablation_process.png        # 消融 4 方法 90 kg OOD 成对轨迹与动力学时历
│   ├── fig_mass_robustness.png         # 消融 4 方法船体载重分层鲁棒性曲线
│   ├── fig_safety_analysis.png         # 全谱 7×7 碰撞热力矩阵 + 峰值接触力雨云分布
│   └── single/                         # 18 张 240 DPI 单栏独立单图（适合单栏精准排版）
├── tables/             # 论文定量实验表格与 CSV 原始数据
│   ├── module4_kpi_tables.md           # 表 1A/2A（主对比）与 表 1B/2B（消融）可直接转入正文
│   └── module4_kpi_summary.csv         # 完整数值 CSV
├── media/              # 模块 5 三维动态波浪对比视频（1080p@20fps）与 3D 靠泊关键帧序列图（双渲染版本并行交付）
│   ├── blender/        # Blender 4.5 Cycles OptiX 真实透光海水光追版（4 条对比视频 + 2 张 2400px 关键帧图）
│   │   ├── video_01_ood_degraded_main.mp4          # 90 kg 超载退化 + 2 级中浪：主对比四方法 2×2 同波浪对比
│   │   ├── video_02_extreme_ood_main.mp4           # 4 级极端浪流：主对比四方法 2×2 抗浪对比
│   │   ├── video_03_ood_degraded_ablation.mp4      # 90 kg 超载退化 + 2 级中浪：消融四方法 2×2 对比
│   │   ├── video_04_ap_ppo_dual_view_showcase.mp4  # AP-PPO 4 级极端浪流：全景 + 船尾追拍双视角特写
│   │   ├── fig_3d_keyframes_ap_ppo.png             # AP-PPO 极端浪流靠泊 1×4 3D 关键帧序列图
│   │   └── fig_3d_compare_ood_final.png            # 主对比四方法终态 1×4 3D 停泊对比图
│   └── mujoco/         # MuJoCo 科研仿真风格版（同配置、同回放帧数的 4 条对比视频 + 2 张关键帧图）
└── defense/            # 预留：毕业答辩 PPT、答辩讲稿与演示视频精选
```

## 写作前速查

- 全篇术语、方法命名、配色及 4 方法主对比 / 4 方法消融分组规范，见仓库根目录 [docs/PAPER_STYLE_GUIDE.md](../docs/PAPER_STYLE_GUIDE.md)。
- 原始评测 JSON 与模型权重位于 [runs/benchmarks/seed42_n100/](../runs/benchmarks/seed42_n100/) 与 [runs/models/seed42/](../runs/models/seed42/)。
