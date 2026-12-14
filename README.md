# Marine_Visdock

基于 MuJoCo 的波浪扰动下无人船（Otter USV）特权强化学习自主靠泊控制研究。

## 运行环境

- Conda 环境：`visdock`（Python 3.12，`E:\wpxpackage\anaconda\envs\visdock`）
- 核心依赖：`mujoco`、`gymnasium`、`torch`（CUDA）、`numpy`、`scipy`、`matplotlib`、`opencv-python`、`tensorboard`、`pyyaml`、`pandas`、`tqdm`、`pytest`

```powershell
conda activate visdock
pytest
```

## 目录结构

```text
Marine_Visdock/
├── assets/                   # MuJoCo MJCF 场景文件与 3D 船体/泊位网格
├── configs/                  # YAML 物理参数、海况工况与训练超参数配置
├── docs/                     # 论文术语、配色与图表出版规范（PAPER_STYLE_GUIDE.md）
├── paper/                    # 论文写作与答辩专用工作区（英文统一命名：manuscript / references / figures / tables / media / defense）
├── scripts/                  # 可执行入口脚本（开环验收、训练、评测、录视频、绘图）
├── src/marine_visdock/
│   ├── physics/              # 模块一：Otter USV 6-DOF Fossen 水动力、推进器、波浪/海流与护舷力
│   ├── envs/                 # 模块二：Gymnasium 靠泊环境、奖励、课程学习与域随机化
│   ├── algos/                # 模块三：AP-PPO 非对称特权近端策略优化、普通 PPO 基线与 ILOS-PID
│   ├── eval/                 # 模块四：多海况与 OOD 成对蒙特卡洛评测与统计汇总
│   └── viz/                  # 模块五：三维动态波浪离屏渲染对比视频与顶刊图表绘制
├── tests/                    # pytest 物理、环境、算法与兼容回归测试
├── runs/                     # 训练权重、评测报表与历史归档（Git 忽略；含 models / benchmarks / physics_checks / videos / archive）
└── demo_usv_berthing.xml     # 纯交互演示原件（保留不动）
```

> 注：本地参考 PDF、Word 论文草稿、高清图片与训练权重均保留在 `paper/` 与 `runs/` 目录下，已通过 `.gitignore` 排除在 Git 版本控制之外，既防仓库体积膨胀，也保证切换分支时本地素材绝对安全。
>
> 未来若需开展多种子重训或 Google Cloud 云端并行优化，请切换至专用分支 `exp/retrain-multiseed-gcp` 查看 `retrain_kit/HANDOFF_RETRAIN_MULTISEED.md`。
