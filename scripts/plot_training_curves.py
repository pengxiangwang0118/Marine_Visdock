"""训练收敛演进与非对称特权 Critic 降方差机理出版级出图脚本。

严格遵循 docs/PAPER_STYLE_GUIDE.md 术语、命名与顶刊极简视觉规范：
  - 全图零内部代号与口语称呼，仅呈现同域随机化多海况课程下的 4 条公平可比曲线：
      PPO (Standard)、AP-PPO (w/o Hist.)、AP-PPO (w/o Aux)、AP-PPO
  - 彻底杜绝 2×2 四拼盘与冗余图内长标题/文本框；
  - 同步导出：
      1. 2 张紧凑 1×2 同主题双联图（适合论文通栏排版）：
           - fig_train_convergence.png      : (a) 回合平均回报 + (b) 多海况验证靠泊成功率
           - fig_train_critic_mechanism.png : (a) Critic 价值损失 L_V + (b) 解释方差 EV
      2. 4 张独立单图（位于 single/，适合论文单栏精准插图，图内零标题留给正文 Caption）：
           - single/train_return.png
           - single/train_val_sr.png
           - single/train_critic_vloss.png
           - single/train_critic_ev.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

from marine_visdock import PROJECT_ROOT
from marine_visdock.viz import PUB_COLORS, apply_pub_style, style_ax

DEFAULT_OUT_DIR = PROJECT_ROOT / "runs" / "benchmarks" / "seed42_n100" / "figures"

TRAIN_SERIES: tuple[dict[str, Any], ...] = (
    {
        "key": "ppo_standard",
        "label": "PPO (Standard)",
        "summary_path": "runs/models/seed42/ppo_standard/train_summary.json",
        "color": PUB_COLORS["viridian"],
        "ls": "--",
        "lw": 1.9,
        "marker": "o",
        "is_primary": False,
    },
    {
        "key": "ap_ppo_wo_hist",
        "label": "AP-PPO (w/o Hist.)",
        "summary_path": "runs/models/seed42/ap_ppo_wo_hist/train_summary.json",
        "color": PUB_COLORS["ochre"],
        "ls": "-.",
        "lw": 1.85,
        "marker": "D",
        "is_primary": False,
    },
    {
        "key": "ap_ppo_wo_aux",
        "label": "AP-PPO (w/o Aux)",
        "summary_path": "runs/models/seed42/ap_ppo_wo_aux/train_summary.json",
        "color": PUB_COLORS["crimson"],
        "ls": (0, (4, 1.8)),
        "lw": 1.9,
        "marker": "h",
        "is_primary": False,
    },
    {
        "key": "ap_ppo",
        "label": "AP-PPO",
        "summary_path": "runs/models/seed42/ap_ppo/train_summary.json",
        "color": PUB_COLORS["primary"],
        "ls": "-",
        "lw": 2.45,
        "marker": "*",
        "is_primary": True,
    },
)


def _ema(arr: np.ndarray, alpha: float = 0.08) -> np.ndarray:
    """双向居中平滑兼顾无相位滞后与高可读性。"""
    if arr.size <= 2:
        return arr.copy()
    fwd = np.empty_like(arr, dtype=np.float64)
    fwd[0] = arr[0]
    for i in range(1, arr.size):
        fwd[i] = alpha * arr[i] + (1.0 - alpha) * fwd[i - 1]
    bwd = np.empty_like(arr, dtype=np.float64)
    bwd[-1] = arr[-1]
    for i in range(arr.size - 2, -1, -1):
        bwd[i] = alpha * arr[i] + (1.0 - alpha) * bwd[i + 1]
    return 0.5 * (fwd + bwd)


def _load_runs() -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = []
    for spec in TRAIN_SERIES:
        fp = PROJECT_ROOT / spec["summary_path"]
        if not fp.exists():
            raise FileNotFoundError(f"Missing train_summary.json: {fp}")
        data = json.loads(fp.read_text(encoding="utf-8"))
        hist = data.get("history", [])
        vhist = data.get("val_history", [])
        steps_m = np.array([float(h["global_step"]) / 1e6 for h in hist], dtype=np.float64)
        ret = np.array([float(h["mean_return"]) for h in hist], dtype=np.float64)
        vloss = np.array([float(h["v_loss"]) for h in hist], dtype=np.float64)
        ev = np.array([float(h["explained_var"]) for h in hist], dtype=np.float64)
        val_steps_m = np.array([float(v["global_step"]) / 1e6 for v in vhist], dtype=np.float64)
        val_sr = np.array([float(v["val_success_rate"]) * 100.0 for v in vhist], dtype=np.float64)
        # 记录 AP-PPO 进入最终混浪阶段的步数位置，仅画极淡竖线不堆字
        mixed_step_m = None
        for h in hist:
            if h.get("stage") == "wave_mixed":
                mixed_step_m = float(h["global_step"]) / 1e6
                break
        loaded.append(
            {
                **spec,
                "steps_m": steps_m,
                "ret": ret,
                "vloss": vloss,
                "ev": ev,
                "val_steps_m": val_steps_m,
                "val_sr": val_sr,
                "mixed_step_m": mixed_step_m,
            }
        )
    return loaded


def _apply_minimal_pub_rc() -> None:
    apply_pub_style()
    plt.rcParams.update(
        {
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10.2,
            "ytick.labelsize": 10.2,
            "legend.fontsize": 10.2,
        }
    )


def _shared_legend_handles(runs: list[dict[str, Any]], *, with_markers: bool = False) -> list[mlines.Line2D]:
    handles: list[mlines.Line2D] = []
    for r in runs:
        handles.append(
            mlines.Line2D(
                [],
                [],
                color=r["color"],
                linestyle=r["ls"],
                linewidth=r["lw"],
                marker=r["marker"] if with_markers else None,
                markersize=(7.5 if r["is_primary"] else 5.2) if with_markers else 0,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.6,
                label=r["label"],
            )
        )
    return handles


def _draw_return(ax: plt.Axes, runs: list[dict[str, Any]], *, tag: str = "") -> None:
    style_ax(ax, grid_axis="both", minor_x=True, minor_y=True)
    for r in runs:
        ax.plot(r["steps_m"], r["ret"], color=r["color"], lw=0.65, alpha=0.14, zorder=2)
        ax.plot(
            r["steps_m"],
            _ema(r["ret"], alpha=0.07),
            color=r["color"],
            linestyle=r["ls"],
            linewidth=r["lw"],
            zorder=5 if r["is_primary"] else 3,
        )
    ax.set_xlim(0.0, 5.0)
    ax.set_ylim(-14.0, 24.0)
    ax.set_xlabel(r"训练步数 ($\times 10^6$)")
    ax.set_ylabel("回合平均回报")
    if tag:
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")


def _draw_val_sr(ax: plt.Axes, runs: list[dict[str, Any]], *, tag: str = "") -> None:
    style_ax(ax, grid_axis="both", minor_x=True, minor_y=True)
    for r in runs:
        ax.plot(
            r["val_steps_m"],
            r["val_sr"],
            color=r["color"],
            linestyle=r["ls"],
            linewidth=r["lw"],
            marker=r["marker"],
            markersize=7.2 if r["is_primary"] else 4.8,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.6,
            zorder=5 if r["is_primary"] else 3,
        )
    ax.set_xlim(0.0, 5.05)
    ax.set_ylim(45.0, 100.0)
    ax.set_xlabel(r"训练步数 ($\times 10^6$)")
    ax.set_ylabel("多海况验证成功率 (%)")
    if tag:
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")


def _draw_vloss(ax: plt.Axes, runs: list[dict[str, Any]], *, tag: str = "") -> None:
    style_ax(ax, grid_axis="both", minor_x=True, minor_y=True)
    # 聚焦进混浪后的稳态降方差演进（从 0.25M 起跳过初始冷启动尖峰，使 3.6× 差距一目了然）
    for r in runs:
        mask = r["steps_m"] >= 0.25
        xs = r["steps_m"][mask]
        ys = r["vloss"][mask]
        ax.plot(xs, ys, color=r["color"], lw=0.65, alpha=0.14, zorder=2)
        ax.plot(
            xs,
            _ema(ys, alpha=0.07),
            color=r["color"],
            linestyle=r["ls"],
            linewidth=r["lw"],
            zorder=5 if r["is_primary"] else 3,
        )
    ax.set_xlim(0.25, 5.0)
    ax.set_ylim(0.0, 0.055)
    ax.set_xlabel(r"训练步数 ($\times 10^6$)")
    ax.set_ylabel(r"Critic 价值损失 $L_V$")
    if tag:
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")


def _draw_ev(ax: plt.Axes, runs: list[dict[str, Any]], *, tag: str = "") -> None:
    style_ax(ax, grid_axis="both", minor_x=True, minor_y=True)
    for r in runs:
        mask = r["steps_m"] >= 0.25
        xs = r["steps_m"][mask]
        ys = r["ev"][mask]
        ax.plot(xs, ys, color=r["color"], lw=0.65, alpha=0.14, zorder=2)
        ax.plot(
            xs,
            _ema(ys, alpha=0.07),
            color=r["color"],
            linestyle=r["ls"],
            linewidth=r["lw"],
            zorder=5 if r["is_primary"] else 3,
        )
    ax.set_xlim(0.25, 5.0)
    ax.set_ylim(0.74, 1.00)
    ax.set_xlabel(r"训练步数 ($\times 10^6$)")
    ax.set_ylabel(r"价值解释方差 $\mathrm{EV}$")
    if tag:
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")


def _save_pair(
    runs: list[dict[str, Any]],
    draw_left: Any,
    draw_right: Any,
    out_path: Path,
    *,
    with_markers: bool = False,
) -> None:
    _apply_minimal_pub_rc()
    fig = plt.figure(figsize=(12.6, 5.0), dpi=180)
    gs = gridspec.GridSpec(
        1,
        2,
        figure=fig,
        left=0.072,
        right=0.980,
        top=0.825,
        bottom=0.135,
        wspace=0.22,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    draw_left(ax1, runs, tag="(a)")
    draw_right(ax2, runs, tag="(b)")
    fig.legend(
        handles=_shared_legend_handles(runs, with_markers=with_markers),
        loc="upper center",
        bbox_to_anchor=(0.525, 0.975),
        ncol=len(runs),
        frameon=False,
        columnspacing=2.0,
        handlelength=2.4,
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _save_single(
    runs: list[dict[str, Any]],
    draw_fn: Any,
    out_path: Path,
    *,
    with_markers: bool = False,
) -> None:
    _apply_minimal_pub_rc()
    fig = plt.figure(figsize=(7.6, 4.7), dpi=240)
    gs = gridspec.GridSpec(1, 1, figure=fig, left=0.125, right=0.970, top=0.855, bottom=0.140)
    ax = fig.add_subplot(gs[0, 0])
    draw_fn(ax, runs, tag="")
    fig.legend(
        handles=_shared_legend_handles(runs, with_markers=with_markers),
        loc="upper center",
        bbox_to_anchor=(0.545, 0.985),
        ncol=2,
        frameon=False,
        columnspacing=1.8,
        handlelength=2.2,
    )
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot minimalist training convergence & Critic variance reduction figures.")
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--copy-dir", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    single_dir = out_dir / "single"
    out_dir.mkdir(parents=True, exist_ok=True)
    single_dir.mkdir(parents=True, exist_ok=True)

    runs = _load_runs()

    p1 = out_dir / "fig_train_convergence.png"
    p2 = out_dir / "fig_train_critic_mechanism.png"
    _save_pair(runs, _draw_return, _draw_val_sr, p1, with_markers=True)
    _save_pair(runs, _draw_vloss, _draw_ev, p2, with_markers=False)

    _save_single(runs, _draw_return, single_dir / "train_return.png", with_markers=False)
    _save_single(runs, _draw_val_sr, single_dir / "train_val_sr.png", with_markers=True)
    _save_single(runs, _draw_vloss, single_dir / "train_critic_vloss.png", with_markers=False)
    _save_single(runs, _draw_ev, single_dir / "train_critic_ev.png", with_markers=False)

    print("[OK] Exported minimalist training figures:")
    for fp in (p1, p2):
        print(f"  - {fp}")
    print(f"  + 4 standalone single-panel figures in {single_dir}")

    if args.copy_dir.strip():
        dst = Path(args.copy_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for src in (p1, p2):
            shutil.copy2(src, dst / src.name)


if __name__ == "__main__":
    main()
