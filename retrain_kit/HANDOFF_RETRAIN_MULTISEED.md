# 多种子重训与云端并行优化交接文档（`exp/retrain-multiseed-gcp`）

> **最后更新**：2026-12-14  
> **所属分支**：`exp/retrain-multiseed-gcp`（从 `main` 里程碑标签 `v1.0-module4-seed42` 切出）  
> **当前主线策略**：`main` 分支已锁定审定通过的 `seed=42` 全套模型、4,900 局评测与 9+18 张出版图表，先推进**模块五（三维动态波浪渲染与对比视频）**与论文初稿；**未来需要补齐多种子统计显著性、彻底解决坏种子卡死或进一步打磨 `AP-PPO` 算法时，直接切换到本分支即可零摩擦接手。**

---

## 一、快速定位：本工具箱里有什么

```text
retrain_kit/
├── HANDOFF_RETRAIN_MULTISEED.md       # 本文档：现状、两大瓶颈根因、修复方案与 Google Cloud 实操手册
├── gcp_bootstrap.sh                   # Ubuntu 云主机一键建环境与 pytest 自检脚本
├── run_multiseed_parallel.py          # 跨平台（Linux 云端多核 / Windows 本机）并行多种子训练调度器
├── eval_multiseed_suite.py            # 零特权 N=100 多种子成对评测、均值±标准差与精确 McNemar 检验脚本
└── data/
    ├── seed42_vs_seed43_comparison.json   # seed=42 vs seed=43 逐工况与合并精确对比数据（实测存档）
    └── multiseed_s43_s44_s41_ledger.json  # seed=43/44/41 训练健康度与卡死诊断台账（实测存档）
```

---

## 二、现有多种子实测总账（全部基于本机真实训练与零特权评测）

### 2.1 评测统一口径（绝不可放松）
- **考场规模**：7 个海况/超分布（OOD）工况 × 每工况 `N = 100` 局 = **700 局/模型/种子**，同工况共享成对随机种子（CRN），全程开启 RTK/IMU 传感器噪声。
- **零特权红线**：所有部署态权重（`last_actor.pt` / `best_actor.pt`）均已剥离 Critic 与辅助分支，严格通过 `zero_privileged_verified = True`。
- **安全与成功硬标准**：停稳误差 `≤ 0.40 m`、航向 `≤ 12°`、速度 `≤ 0.25 m/s`、保持 `1.5 s`（30 步）；安全轻触靠泊率要求“成功停稳且峰值护舷力 `≤ 180 N`、无硬撞码头”；超过 `400 N` 立即判撞毁。

### 2.2 `seed=42` 与 `seed=43` 全量对比（`last_actor.pt` 主榜 & `best_actor.pt` 核验）

| 控制方法 | 随机种子 | 0级静水 | 1级微浪 | 2级中浪 | 3级大浪 | 80kg满舱 | 4级OOD浪 | 90kg退化船(OOD) | 分布内5工况 | OOD 均值 | 全7工况总均 (`last`) | 全7工况 (`best`) | 安全靠泊率 | Critic 尾段 `v_loss` / `EV` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PPO (Standard)`** | `42` | 99.0 | 99.0 | 90.0 | 74.0 | 89.0 | 30.0 | 63.0 | 90.2 | 46.5 | **77.71** | 77.29 | 63.43 | `0.0270` / `0.878` |
| | `43` | 99.0 | 95.0 | 93.0 | 81.0 | 88.0 | 31.0 | 69.0 | 91.2 | 50.0 | **79.43** | 79.43 | 60.86 | `0.0224` / `0.893` |
| | **42+43 均值** | 99.0 | 97.0 | 91.5 | 77.5 | 88.5 | 30.5 | 66.0 | 90.7 | **48.25** | **78.57** | 78.36 | 62.14 | — |
| **`AP-PPO (w/o Aux)`** | `42` | 97.0 | 97.0 | 95.0 | 76.0 | 84.0 | 32.0 | 75.0 | 89.8 | 53.5 | **79.43** | 80.00 | 62.29 | `0.0089` / `0.944` |
| *（仅残差特权教练，无辅助头）* | `43` | 98.0 | 97.0 | 92.0 | 83.0 | 86.0 | 33.0 | 71.0 | 91.2 | 52.0 | **80.00** | 80.00 | 62.71 | `0.0072` / `0.952` |
| | **42+43 均值** | 97.5 | 97.0 | 93.5 | 79.5 | 85.0 | 32.5 | **73.0** | 90.5 | **52.75** | **79.72** | **80.00** | 62.50 | **低 3 倍** |
| **`AP-PPO`** | `42` | 98.0 | 97.0 | 94.0 | 86.0 | 89.0 | 39.0 | 75.0 | 92.8 | 57.0 | **82.57** | 79.14 | 68.29 | `0.0088` / `0.946` |
| *（残差特权 + 不衰减6维辅助头）* | `43` | 93.0 | 94.0 | 90.0 | 77.0 | 83.0 | 35.0 | 62.0 | 87.4 | 48.5 | **76.29** | 77.29 | 58.29 | `0.0090` / `0.944` |
| | **42+43 均值** | 95.5 | 95.5 | 92.0 | 81.5 | 86.0 | **37.0** | 68.5 | 90.1 | **52.75** | **79.43** | 78.22 | 63.29 | **低 3 倍** |
| **`AP-PPO (w/o DR)`** | `42` | 100.0 | 99.0 | 96.0 | 83.0 | 89.0 | 40.0 | 61.0 | 93.4 | 50.5 | **81.14** | 81.14 | 70.86 | — |
| *（无域随机化消融）* | `43` | 99.0 | 97.0 | 91.0 | 63.0 | 73.0 | 25.0 | 44.0 | 84.6 | 34.5 | **70.29** | 69.29 | 47.57 | `0.0083` / `0.954` |
| | **42+43 均值** | 99.5 | 98.0 | 93.5 | 73.0 | 81.0 | 32.5 | 52.5 | 89.0 | 42.50 | **75.72** | 75.22 | 59.22 | — |

### 2.3 `seed=44` 与 `seed=41` 卡死实测诊断记录
- **`seed=44` (`AP-PPO`)**：跑满 800 轮（4.9152M 步，72.1 分钟），第 96 轮才出静水、第 210 轮才进 2 级中浪，最终全程卡死在 `wave_moderate`（0 轮进入最终 `wave_mixed` 混合浪），固定验证集停在 `55.4%`。
- **`seed=44` (`PPO (Standard)`)**：停在约第 210 轮；实测第 1–209 轮的训练曲线、晋级轮次与动作探索幅度跟 `AP-PPO (s44)` **逐字节 100% 一致**（进入中浪时 `action_std ≈ 0.17`）。
- **`seed=41` (`AP-PPO`)**：静水拖到第 94 轮才过关，第 160 轮验证集仅 `23.2%`，到第 195 轮仍困在 1 级微浪且 `action_std` 已被压到 `0.13`，随后中止留档。
- 历史存档位置（本地 `runs/`）：`runs/archive/multiseed_stalled_diag/`。

### 2.4 已经拿到手的两条硬结论
1. **域随机化（DR）的必要性已被 2 种子合并数据钉死**：合并 `seed=42+43`（`N=1,400` 局成对 McNemar 检验），`AP-PPO` 相比 `AP-PPO (w/o DR)` 全 7 工况领先 **+3.71 pp**（$p = 2.7 \times 10^{-4}$）、OOD 均值领先 **+10.25 pp**（$p = 2.5 \times 10^{-5}$）、90 kg 超载 OOD 领先 **+16.00 pp**（$p = 1.4 \times 10^{-5}$）、安全靠泊率领先 **+4.07 pp**（$p = 3.3 \times 10^{-4}$）。此前 `seed=42` 上 `w/o DR` 分数偏高纯属单种子偶然现象。
2. **残差特权 Critic 自身极其稳健**：无辅助头的 `AP-PPO (w/o Aux)` 在 `seed=42` 和 `seed=43`、无论最终权重还是验证最佳权重，**4 次中 4 次全部领先普通 `PPO (Standard)`**，90 kg 超载 OOD 合并领先 **+7.00 pp**（`73.0% vs 66.0%`，$p = 0.044$），Critic 价值损失稳定降低约 **3 倍**。

---

## 三、已定位的两大核心瓶颈与根因剖析

### 瓶颈一：约 25%–50% 的随机种子会在前期课程卡死（`seed=44`、`seed=41`）

**先给定性结论：这 100% 不是 `AP-PPO` 特权架构的缺陷。**  
因为在前两个简单阶段（`calm_easy` 静水、`wave_mild` 1 级微浪），特权教练的渐进开关和辅助分支开关都是 `0.0`，`AP-PPO` 与普通 `PPO (Standard)` 执行的是**逐比特完全相同的代码**，所以两者会在完全相同的轮次一起卡死。

卡死是由**两段式连锁反应**造成的：
1. **第一阶段（静水退避陷阱）**：训练第 1 轮船完全瞎开，85%–91% 的回合都会撞码头扣 `-10` 分。如果某个随机种子开局偶然撞大运停稳（拿到 `+20` 分）的次数偏少，策略会先学到一个“保守保命解”——主动往远离泊位约 3 米处退避，做到零碰撞（`crash=0%`，Critic 解释方差高达 `0.99~1.00`，`v_loss ≈ 0.000`）。此时动作探索幅度还有 `0.45~0.52`，但因为一直不敢往泊位里靠，硬生生在静水阶段空耗约 95 轮才慢慢摸出靠泊路线。
2. **第二阶段（探索幅度过早收窄 → 撞“更新步幅刹车”瘫痪）**：当前配置里鼓励探索的熵系数很弱（`ent_coef=0.001`），且每轮更新做 160 次梯度步（16 个 minibatch × 10 轮 epoch）。前面白耗掉 100–200 轮后，动作的高斯探索标准差 `action_std` 已经被持续压扁到了 `0.13~0.17`；但此时又因为开启了 `--lr-decay-after-final-stage`，只要还没进最终混合浪阶段，学习率就死锁在最大值 `3.0e-4`。在 PPO 衡量策略单步改动幅度的公式里，标准差的平方在分母上：
   $$\mathrm{KL} \propto \frac{\|\Delta \mu\|^2}{2\sigma^2}$$
   一旦 $\sigma$ 掉到 `0.15` 左右，哪怕网络只微调一点点动作均值，KL 散度瞬间就会撞上 `target_kl = 0.025` 的安全刹车，导致每轮刚学 2~3 遍就被迫提前停下，有效梯度更新量骤降 70%–80%，彻底在 2 级中浪瘫痪。

### 瓶颈二：不衰减的 6 维隐式物理估计辅助分支跨种子方差过大

当前 `AP-PPO` 开启了 `--aux-mode implicit --aux-target-mode pure6 --aux-est-coef 0.05` 且默认全程不衰减（`--aux-decay-end-scale 1.0`）。辅助头直接挂在 Actor 很小的 `[256, 256]` 隐层上反传梯度：
- **好处**：在最难的 4 级极端 OOD 浪上，两个种子都稳定高过无辅助头版本（`39%/35%` vs `32%/33%`）和普通 PPO（`30%/31%`）；
- **副作用**：整个训练后期小容量主干网络既要精细控船、又要硬背 6 个物理量回归，容易引发多任务梯度打架。在 `seed=42` 上两者配合得很好（总均 `82.57%`），但在 `seed=43` 上反而把简单工况拖垮（0 级静水从 99% 掉到 93%、7% 撞船，总均跌到 `76.29%`），导致 `42+43` 均值与 `AP-PPO (w/o Aux)` 持平（`79.43%` vs `79.72%`）。

---

## 四、推荐的处理与改进路线（按严格验证顺序执行）

> **核心纪律**：所有算法改动必须先在“坏种子 `seed=44`、`seed=41`”上跑 15 分钟短程实测验效，**绝不空口假设有效就直接开跑几十小时全量训练**。

### 第一步：根治坏种子卡死（先改小开关 + 15 分钟短程实测）

1. **修复第二阶段（KL 刹车瘫痪）**（*待开发补丁：当前 `ppo.py` / `train_ppo.py` 尚未合入，重训前按本节新增即可*）：在 `src/marine_visdock/algos/ppo.py` 与 `scripts/train_ppo.py` 新增可选参数 `--pre-final-min-std`（推荐默认关闭 `0.0` 保持完全向后兼容，重训时传 `0.25` 或 `0.28`）：
   - 机制：仅在进入最终 `wave_mixed` 混合浪阶段**之前**，对 Actor 的 `log_std` 设下界 `log(pre_final_min_std)`；一旦晋级 `wave_mixed`，立即解除托底，让策略后期自然收窄到 `0.08` 精细控船。
   - **关键参数约束（千万别调太大）**：该托底值**绝不能超过 `0.30`**！因为泊位成功判据要求在 `0.40 m / 0.25 m/s` 框内连续稳住 1.5 秒，实测健康种子 `seed=43` 通过 2 级中浪时也需要把 `std` 收敛到 `0.31~0.34` 才能过关；若托底设到 `0.35+`，高斯推力抖动太大反而会让所有种子都卡死在 2 级中浪。
2. **核查第一阶段（静水退避陷阱）**：先用 `--pre-final-min-std 0.25` 在 `seed=44`、`seed=41` 上各跑 250 轮（约 1.53M 步，云端或本机 15–20 分钟即可看完）：
   - **如果 `seed=44`、`seed=41` 都能在 150 轮内顺利进入 `wave_mixed`**：说明防住第二阶段瘫痪就足以让所有种子跑穿课程，直接进第二步！
   - **如果静水阶段依然拖延近百轮**：说明第一阶段退避陷阱本身也需要轻微助推，再做一组 15 分钟对照：① 提高前期探索熵（如 `--ent-coef 0.003 --ent-coef-end 0.0`）；② 或在 `calm_easy` 阶段把最大回合步数/退避惩罚做最小核查（**注意：严禁改动任何成功判据或 400 N / 180 N 安全红线**）。

### 第二步：辅助估计分支二选一决策（用云端并行 1.5 小时用数据拍板）

拿到稳定的多随机种子底座后，面对“是否保留辅助估计头”，有两条非常清晰的路径：

- **方案 A（最稳妥、最简洁、低方差推荐）—— 专注“纯残差非对称特权 PPO”**：
  - 直接取消隐式辅助估计头，把论文主方法定型为更干净、跨种子高度稳健的 **残差非对称特权 PPO**（残差特权 Critic + 分阶段渐进开关 + 8 帧历史滑窗 + 物理域随机化）。
  - 原本 `AP-PPO (w/o Aux)` 的消融位，替换为更有说服力的 **“去除分阶段渐进开关（从静水第 1 轮就全开特权导致早期死锁）”** 或 **“普通拼接 Critic vs 本文残差 Critic”**。
- **方案 B（云端低成本 A/B 仲裁）—— 测试“后期余弦退火归零的辅助头”**：
  - 代码中**已经内置**了 `--aux-decay-end-scale 0.0` 开关（无需改算法代码！）：进入最终 `wave_mixed` 混合浪后，辅助回归权重按余弦曲线平滑衰减至 `0.0`，前期借辅助监督学好海流/推力表征，后期把小网络容量 100% 释放回精控靠泊，消除多任务梯度打架。
  - 利用 Google Cloud 高核机器，一次性并行跑 3 个种子（`42, 43, 44`）的 3 组对照（`PPO (Standard)`、`AP-PPO (w/o Aux)`、`AP-PPO + aux_decay=0.0`，共 9 组，云端约 **1.5–2 小时、花费约 \$6–\$10**）：
    - 只有当 `aux_decay=0.0` 在 3 个种子上**稳定优于** `w/o Aux`（且不再拖垮静水与跨种子方差）时，才保留辅助头；
    - 否则果断切回 **方案 A**，把时间省下来写论文！

### 第三步：全量 3–5 种子收官与论文数据升级
- 选定最终方案后，一次性在云端并行跑完 `seed=42, 43, 44`（如果预算充裕、想发更硬的期刊可直接跑 5 种子 `42, 43, 44, 45, 46`）的全部对比与消融组。
- 回传模型至本机 `runs/retrain_gcp/`，运行 `retrain_kit/eval_multiseed_suite.py` 产出跨种子均值 ± 标准差（Mean ± SD）与精确成对 McNemar 检验，再更新 `paper/figures/` 与 `paper/tables/`。

---

## 五、Google Cloud 付费账号云端并行重训完整实操指南

### 5.1 为什么选“高核纯 CPU 机器”而不是昂贵的 GPU？
本项目实测表明：约 **90% 的训练时间消耗在 12 路并行 MuJoCo 物理引擎的 CPU 步进上**，而策略网络只有约 30 万参数（在 CPU 上批量前向/反向也极快，显存占用甚至不到 300 MB）。
- 因此**完全不需要去抢贵且难批配额的 A100 / H100 / L4 GPU**！
- 你的 Google Cloud 是**付费账号**（已解除 8 vCPU 免费试用锁；如账户内仍有 \$300 赠金，消费会自动优先抵扣赠金），直接开一台高主频多核 Linux CPU 虚拟机，就能把本机 14 小时的串行训练压缩到 **2–3 小时**！

### 5.2 推荐机型、并发数与费用预算（基于公开按需价粗估，建机时请以 GCP 页面实时估价为准）

| 推荐机型 | 规格 | 推荐并发数 (`--max-parallel`) | 12 组 × 4.9152M 步总耗时 | 常规按需估价 (Standard) | 适用场景 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`c3-standard-88`** *(首选)* | 88 vCPU / 352 GB | `6`（每组 12 核，留足系统余量） | **~2.0–2.5 小时** | ~\$3.9–\$4.2 / 时（总计 **~\$10–\$12**） | 单核主频高，MuJoCo 步进最快 |
| **`n2-standard-64`** *(备选)* | 64 vCPU / 256 GB | `5`（每组 12 核） | **~2.8–3.5 小时** | ~\$3.1 / 时（总计 **~\$9–\$11**） | 区域库存极充足，配额最容易批 |
| **`c3-standard-44`** *(低配额稳选)* | 44 vCPU / 176 GB | `3`（每组 12 核） | **~4.0–4.8 小时** | ~\$2.0 / 时（总计 **~\$9–\$10**） | 不想等高配额审批时直接开，总花费几乎一样 |

> **小提示**：如果创建时报错提示某区域 `Quota 'C3_CPUS' exceeded` 或 `N2_CPUS exceeded`，直接在 GCP 控制台 `IAM & Admin → Quotas & System Limits` 搜索对应 CPU 配额申请提额（付费账号一般几分钟内自动通过），或先换一个区域（如 `us-central1`、`us-east1`、`asia-east1`）或选 `c3-standard-44`。不建议为省几美元选 Spot 抢占式 VM（若运行 1 小时被回收会略麻烦，虽然脚本支持断点续跑，但常规 Standard VM 整批也就 \$10 左右，省心第一）。

### 5.3 防忘关机、防超支双保险（开干前必做！）
1. **设账单预算预警**：在 GCP 控制台 `Billing → Budgets & alerts` 创建一个预算（例如 \$50），勾选 50% / 80% / 100% 邮件提醒。
2. **进云机第一条命令就设自动定时关机**：
   ```bash
   sudo shutdown -h +360   # 6 小时后强制自动关机（可随时用 sudo shutdown -c 取消或延期）
   ```
3. **回传数据后立刻删实例 + 确认删磁盘**（停机 `STOP` 仍会按小时收系统盘费，只有彻底 `DELETE` 实例且勾选“随实例删除引导盘”才完全停费！）。

### 5.4 手把手一键执行流程（可直接复制）

#### 第 1 步：在本机打包干净的代码（仅 ~2 MB，绝不上传 825 MB 的本地 `runs/`）
```powershell
cd d:\Marine_Visdock
git checkout exp/retrain-multiseed-gcp
git archive --format=tar.gz --prefix=Marine_Visdock/ -o marine_visdock_retrain.tar.gz HEAD
```

#### 第 2 步：在 GCP 创建 Linux 虚拟机（推荐 `us-central1-a` 或 `asia-east1-b`）
可直接用 GCP 网页控制台（选 `Ubuntu 22.04 LTS`、`60 GB Balanced PD`、勾选“删除实例时删除引导磁盘”），或用 `gcloud` CLI：
```powershell
gcloud compute instances create visdock-train `
  --zone=us-central1-a `
  --machine-type=c3-standard-88 `
  --image-family=ubuntu-2204-lts `
  --image-project=ubuntu-os-cloud `
  --boot-disk-size=60GB `
  --boot-disk-type=pd-balanced `
  --boot-disk-auto-delete
```

#### 第 3 步：上传代码包并 SSH 登录云机
```powershell
gcloud compute scp marine_visdock_retrain.tar.gz visdock-train:~ --zone=us-central1-a
gcloud compute ssh visdock-train --zone=us-central1-a
```

#### 第 4 步：在云机内解压、设自动关机、开 `tmux` 并一键装环境
```bash
# 1) 设置 6 小时兜底自动关机（防止忘记删机烧钱）
sudo shutdown -h +360

# 2) 解压代码并进入目录
tar -xzf ~/marine_visdock_retrain.tar.gz
cd ~/Marine_Visdock

# 3) 启动 tmux 会话（就算本机合盖/断网，云端训练也会继续稳稳跑完）
tmux new -s train

# 4) 在 tmux 内一键安装 Python 环境、CPU PyTorch、MuJoCo 并跑 pytest 自检
bash retrain_kit/gcp_bootstrap.sh
source .venv/bin/activate
```

#### 第 5 步：先干跑校验参数（1 秒），再启动云端并行训练
```bash
# 先校验全部命令和参数 100% 合法（不真正训练）
python retrain_kit/run_multiseed_parallel.py \
  --preset cloud_ab_aux \
  --seeds 42,43,44 \
  --max-parallel 6 \
  --device cpu \
  --out-root runs/retrain_gcp \
  --dry-run

# 确认无误后正式启动（注：--pre-final-min-std 需先按第四节第一步完成代码补丁后才可通过 --extra-args 传入）
python retrain_kit/run_multiseed_parallel.py \
  --preset cloud_ab_aux \
  --seeds 42,43,44 \
  --max-parallel 6 \
  --device cpu \
  --out-root runs/retrain_gcp
```
> **查看实时进度**（随时新开一个 SSH 窗口执行）：
> ```bash
> cat ~/Marine_Visdock/runs/retrain_gcp/status.json
> ```
> 想断开 SSH 去睡觉：在 `tmux` 里按 `Ctrl+B` 再按 `D` 脱离会话；下次连回来执行 `tmux attach -t train` 即可看到实时画面。

#### 第 6 步：训练完成 → 打包精简产物回传本机 → 立即删机！
在云机打包（排除体积较大的 TensorBoard `tb/` 目录，权重 + 日志 + `train_summary.json` 仅 ~80–120 MB）：
```bash
cd ~/Marine_Visdock
tar --exclude='*/tb' -czf ~/retrain_gcp_results.tar.gz runs/retrain_gcp
exit
```
回到本机 PowerShell 下载并**立即删除云机**：
```powershell
gcloud compute scp visdock-train:~/retrain_gcp_results.tar.gz d:\Marine_Visdock\ --zone=us-central1-a
tar -xzf d:\Marine_Visdock\retrain_gcp_results.tar.gz -C d:\Marine_Visdock
Remove-Item d:\Marine_Visdock\marine_visdock_retrain.tar.gz, d:\Marine_Visdock\retrain_gcp_results.tar.gz -ErrorAction SilentlyContinue

# 【最关键一步】彻底删除实例与磁盘，完全停止计费！
gcloud compute instances delete visdock-train --zone=us-central1-a --quiet
```
最后再登录 GCP 网页控制台确认 `Compute Engine → VM instances` 和 `Storage → Disks` 均为 **0 个残留资源**。

#### 第 7 步：在本机执行统一零特权多种子评测与统计检验
```powershell
conda activate visdock
python retrain_kit/eval_multiseed_suite.py `
  --models-root runs/retrain_gcp `
  --seeds 42,43,44 `
  --methods ppo_standard,ap_ppo_wo_aux,ap_ppo_aux_decay0,ap_ppo `
  --out-dir runs/benchmarks/retrain_gcp_n100 `
  --n-episodes 100 `
  --workers 8
```
> 随时想复查目前已经跑好的 `seed=42 + seed=43` 实测汇总，也可以直接运行：
> ```powershell
> python retrain_kit/eval_multiseed_suite.py --compare-existing-42-43
> ```

---

## 六、绝对红线与防踩坑清单（重启重训时必须逐条遵守）

1. **严禁修改物理评测与成功/安全红线**：`configs/berthing_env.yaml` 中的 `success_criteria`、`safety_limits`（400 N 撞毁 / 180 N 安全轻触）、`_hold_steps` 以及 `assets/usv_berthing.xml` 不可为了拉高分数而放宽。
2. **严禁隐瞒坏种子或事后挑种子**：若仍存在个别种子卡死，必须从训练稳定性机制上解决，绝不偷偷丢弃坏种子。
3. **部署态 100% 零特权**：所有进入论文主榜的权重必须通过 `resolve_actor_obs_config(..., allow_oracle=False)` 校验且 `zero_privileged_verified = True`。
4. **不覆盖 `runs/models/seed42/` 审定基线**：一切重训输出必须放到独立目录（如 `runs/retrain_gcp/`），直到全量多种子数据确认全面胜出并经本人拍板，再统一切换与重绘图表。
5. **全篇术语与视觉风格统一**：任何新增图表与表格严格遵守 `docs/PAPER_STYLE_GUIDE.md`（禁用内部代号、禁用柱状图、统一 *Nature/Science* 配色与 4 方法主对比 / 4 方法消融分组）。
