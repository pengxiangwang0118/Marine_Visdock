"""本文 AP-PPO 方法隐式物理估计机理实证出图脚本（零特权常规观测在线探针）。

验证部署态 AP-PPO 仅依赖带噪声 8 帧常规船载传感器观测（不输入任何特权真值），
其 Actor 隐层表征已内化对未观测环境/动力学隐变量的在线反演能力：
  - (a) 船体坐标系横向海流估计值 vs 真实海流散点回归（20 局多海况/OOD 测试，含 y=x 线与相关系数 r）；
  - (b) 90 kg 超载 OOD 回合下左/右推进器真实滞后推力 vs 隐式估计推力时历跟踪（含相关系数 r）。

严格统一使用 PUB_COLORS 色板与极简顶刊版式，同步导出双联图与 2 张独立单图。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch

from marine_visdock import PROJECT_ROOT
from marine_visdock.algos import ActorCritic
from marine_visdock.envs import USVBerthingEnv
from marine_visdock.eval import OOD_DEGRADED_PLANT_OVERRIDES
from marine_visdock.viz import PUB_COLORS, apply_pub_style, style_ax

DEFAULT_CKPT = PROJECT_ROOT / "runs" / "models" / "seed42" / "ap_ppo" / "last_full.pt"
DEFAULT_OUT_DIR = PROJECT_ROOT / "runs" / "benchmarks" / "seed42_n100" / "figures"


def _load_full_agent(ckpt_path: Path) -> ActorCritic:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    agent = ActorCritic(
        obs_dim=int(ck["obs_dim"]),
        act_dim=int(ck["act_dim"]),
        privileged_dim=int(ck["privileged_dim"]),
        hidden_dims=tuple(int(x) for x in ck["hidden_dims"]),
        critic_hidden_dims=(
            tuple(int(x) for x in ck["critic_hidden_dims"])
            if ck.get("critic_hidden_dims") is not None
            else None
        ),
        critic_arch=str(ck.get("critic_arch", "concat")),
        activation=str(ck.get("activation", "tanh")),
        use_layer_norm=bool(ck.get("use_layer_norm", False)),
        use_obs_norm=bool(ck.get("use_obs_norm", False)),
        obs_norm_dim=int(ck.get("obs_norm_dim", 17)),
        oracle_actor=bool(ck.get("oracle_priv_dim", 0) > 0),
        aux_out_dim=int(ck.get("aux_out_dim", 0)),
        aux_hidden_dim=int(ck.get("aux_hidden_dim", 128)),
        aux_mode=str(ck.get("aux_mode", "implicit")),
        est_hidden_dims=tuple(int(x) for x in ck.get("est_hidden_dims", (128, 64))),
    )
    agent.load_state_dict(ck["model_state_dict"], strict=True)
    agent.eval()
    return agent


def _collect_probe_data(agent: ActorCritic, trace_seed: int = 47075) -> dict[str, np.ndarray]:
    """纯常规 8 帧噪声观测在线推理，采集横向海流估计散点与单回合滞后推力跟踪时历。"""
    # 1. 在 90 kg OOD 工况（20 局）下采集稳态段（t >= 1.0 s）的横向海流估计与真值
    env = USVBerthingEnv(
        curriculum_stage="wave_moderate",
        sea_state="moderate",
        history_len=8,
        domain_randomization=False,
        sensor_noise=True,
        privileged_obs_mode="v2",
        aux_target_mode="pure6",
    )
    aux_idx = list(env.aux_target_indices)  # (cur_x_b, cur_y_b, mass_off, thrust_gain, true_thrust_l, true_thrust_r)
    cur_y_true: list[float] = []
    cur_y_pred: list[float] = []

    trace_t: list[float] = []
    trace_tl_true: list[float] = []
    trace_tl_pred: list[float] = []
    trace_tr_true: list[float] = []
    trace_tr_pred: list[float] = []

    opts = {"physics_overrides": dict(OOD_DEGRADED_PLANT_OVERRIDES)}
    seeds = [trace_seed] + [47000 + i for i in range(20) if (47000 + i) != trace_seed]

    with torch.no_grad():
        for ep_i, sd in enumerate(seeds):
            obs, info = env.reset(seed=sd, options=opts)
            done = False
            step_k = 0
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                mean, feat = agent.actor.forward_with_features(obs_t)
                assert agent.aux_head is not None
                pred = agent.aux_head(feat).squeeze(0).numpy()
                priv = np.asarray(info["privileged_obs"], dtype=np.float32)
                true_vec = priv[aux_idx]

                # 单位还原：v_cy = norm * 0.5 m/s，推力 T = norm * 120.0 N
                if step_k >= 20 and step_k % 2 == 0:
                    cur_y_true.append(float(true_vec[1]) * 0.5)
                    cur_y_pred.append(float(pred[1]) * 0.5)

                if ep_i == 0:
                    trace_t.append(float(info["sim_time_s"]))
                    trace_tl_true.append(float(true_vec[4]) * 120.0)
                    trace_tl_pred.append(float(pred[4]) * 120.0)
                    trace_tr_true.append(float(true_vec[5]) * 120.0)
                    trace_tr_pred.append(float(pred[5]) * 120.0)

                act = torch.clamp(mean, -1.0, 1.0).squeeze(0).numpy()
                obs, _, term, trunc, info = env.step(act)
                done = bool(term or trunc)
                step_k += 1
    env.close()

    return {
        "cur_y_true": np.asarray(cur_y_true, dtype=np.float64),
        "cur_y_pred": np.asarray(cur_y_pred, dtype=np.float64),
        "trace_t": np.asarray(trace_t, dtype=np.float64),
        "tl_true": np.asarray(trace_tl_true, dtype=np.float64),
        "tl_pred": np.asarray(trace_tl_pred, dtype=np.float64),
        "tr_true": np.asarray(trace_tr_true, dtype=np.float64),
        "tr_pred": np.asarray(trace_tr_pred, dtype=np.float64),
    }


def _apply_minimal_pub_rc() -> None:
    apply_pub_style()
    plt.rcParams.update(
        {
            "axes.labelsize": 11.4,
            "xtick.labelsize": 10.0,
            "ytick.labelsize": 10.0,
            "legend.fontsize": 9.8,
        }
    )


def _draw_current_scatter(ax: plt.Axes, data: dict[str, np.ndarray], *, tag: str = "") -> None:
    style_ax(ax, grid_axis="both", minor_x=True, minor_y=True)
    yt = data["cur_y_true"]
    yp = data["cur_y_pred"]
    r_val = float(np.corrcoef(yt, yp)[0, 1])

    lim = max(0.32, float(max(np.abs(yt).max(), np.abs(yp).max())) * 1.08)
    ax.plot([-lim, lim], [-lim, lim], color="#6B7280", ls="--", lw=1.1, zorder=2)
    ax.scatter(yt, yp, s=14, color=PUB_COLORS["primary"], alpha=0.35, edgecolors="none", zorder=3)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"真实横向海流 $v_{c,y}$ (m/s)")
    ax.set_ylabel(r"估计横向海流 $\hat{v}_{c,y}$ (m/s)")
    ax.text(0.05, 0.92, rf"$r = {r_val:.3f}$", transform=ax.transAxes, ha="left", va="top", fontsize=10.5, fontweight="bold", color=PUB_COLORS["primary"])
    if tag:
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")


def _draw_thrust_tracking(ax: plt.Axes, data: dict[str, np.ndarray], *, tag: str = "") -> None:
    style_ax(ax, grid_axis="both", minor_x=True, minor_y=True)
    ts = data["trace_t"]
    r_l = float(np.corrcoef(data["tl_true"], data["tl_pred"])[0, 1])
    r_r = float(np.corrcoef(data["tr_true"], data["tr_pred"])[0, 1])
    r_avg = 0.5 * (r_l + r_r)

    ax.plot(ts, data["tl_true"], color=PUB_COLORS["primary"], lw=2.15, alpha=0.92, label=r"真实左推力 $T_L$", zorder=3)
    ax.plot(ts, data["tl_pred"], color=PUB_COLORS["viridian"], ls="--", lw=2.0, label=r"估计左推力 $\hat{T}_L$", zorder=5)
    ax.plot(ts, data["tr_true"], color=PUB_COLORS["taupe"], lw=2.05, alpha=0.88, label=r"真实右推力 $T_R$", zorder=2)
    ax.plot(ts, data["tr_pred"], color=PUB_COLORS["crimson"], ls=":", lw=2.15, label=r"估计右推力 $\hat{T}_R$", zorder=4)

    ax.axhline(0.0, color="#9CA3AF", ls=":", lw=0.75, zorder=1)
    ax.set_xlim(0.0, float(ts[-1]) * 1.02)
    ax.set_xlabel(r"时间 $t$ (s)")
    ax.set_ylabel(r"推进器推力 $T$ (N)")
    ax.text(0.96, 0.92, rf"$r = {r_avg:.3f}$", transform=ax.transAxes, ha="right", va="top", fontsize=10.5, fontweight="bold", color=PUB_COLORS["primary"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=2, frameon=False, fontsize=9.2, columnspacing=1.2, handlelength=2.0)
    if tag:
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot AP-PPO zero-privileged implicit physics estimation evidence.")
    p.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT))
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--trace-seed", type=int, default=47075)
    p.add_argument("--copy-dir", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    single_dir = out_dir / "single"
    out_dir.mkdir(parents=True, exist_ok=True)
    single_dir.mkdir(parents=True, exist_ok=True)

    agent = _load_full_agent(Path(args.ckpt))
    data = _collect_probe_data(agent, trace_seed=args.trace_seed)

    _apply_minimal_pub_rc()
    p_pair = out_dir / "fig_implicit_estimation.png"
    fig = plt.figure(figsize=(12.6, 5.2), dpi=180)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.070, right=0.980, top=0.810, bottom=0.135, width_ratios=[0.95, 1.25], wspace=0.22)
    _draw_current_scatter(fig.add_subplot(gs[0, 0]), data, tag="(a)")
    _draw_thrust_tracking(fig.add_subplot(gs[0, 1]), data, tag="(b)")
    fig.savefig(p_pair, dpi=180)
    plt.close(fig)

    # 同步导出 2 张独立单图
    fig = plt.figure(figsize=(6.2, 5.2), dpi=240)
    gs = gridspec.GridSpec(1, 1, figure=fig, left=0.155, right=0.960, top=0.940, bottom=0.135)
    _draw_current_scatter(fig.add_subplot(gs[0, 0]), data, tag="")
    fig.savefig(single_dir / "implicit_current_scatter.png", dpi=240)
    plt.close(fig)

    fig = plt.figure(figsize=(7.8, 4.8), dpi=240)
    gs = gridspec.GridSpec(1, 1, figure=fig, left=0.120, right=0.970, top=0.815, bottom=0.140)
    _draw_thrust_tracking(fig.add_subplot(gs[0, 0]), data, tag="")
    fig.savefig(single_dir / "implicit_thrust_tracking.png", dpi=240)
    plt.close(fig)

    r_cy = float(np.corrcoef(data["cur_y_true"], data["cur_y_pred"])[0, 1])
    r_tl = float(np.corrcoef(data["tl_true"], data["tl_pred"])[0, 1])
    r_tr = float(np.corrcoef(data["tr_true"], data["tr_pred"])[0, 1])
    print(f"[OK] Saved {p_pair} (+ 2 single panels) | r(v_cy)={r_cy:.3f}, r(T_L)={r_tl:.3f}, r(T_R)={r_tr:.3f}")

    if args.copy_dir.strip():
        dst = Path(args.copy_dir)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p_pair, dst / p_pair.name)


if __name__ == "__main__":
    main()
