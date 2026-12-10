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
├── scripts/                  # 可执行入口脚本（开环验收、训练、评测、录视频、绘图）
├── src/marine_visdock/
│   ├── physics/              # 模块一：Otter USV 3-DOF Fossen 水动力、推进器、波浪/海流与护舷力
│   ├── envs/                 # 模块二：Gymnasium 靠泊环境、奖励、课程学习与域随机化
│   ├── algos/                # 模块三：非对称特权 PPO、普通 PPO 基线与传统制导+PID
│   ├── eval/                 # 模块四：多海况批量蒙特卡洛评测与统计汇总
│   └── viz/                  # 模块五：离屏渲染对比视频与论文图表绘制
├── tests/                    # pytest 物理与环境回归测试
├── runs/                     # 训练日志、模型权重与视频产物（Git 忽略）
└── demo_usv_berthing.xml     # 纯交互演示原件（保留不动）
```

> 注：本地参考 PDF 文献与 Word 论文/规划文档保留在工作区根目录，已通过 `.gitignore` 排除在 Git 版本控制之外，避免仓库体积膨胀或误提交未公开文稿。
