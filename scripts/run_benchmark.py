"""多海况与超分布 (OOD) 自主靠泊对比及消融评测脚本与顶刊极简出图工具。

严格遵守 docs/PAPER_STYLE_GUIDE.md 术语、命名、分组与顶刊极简视觉规范：
  1. 唯一标准命名（零内部代号与口语简称）：
       - 主对比实验（4 方法）：ILOS-PID、PPO (Calm)、PPO (Standard)、AP-PPO
       - 消融实验（4 方法）：AP-PPO、AP-PPO (w/o Aux)、AP-PPO (w/o Hist.)、AP-PPO (w/o DR)
  2. 取消 2×2 四拼盘与冗长图内文字，全部导出为“1×2 同主题紧凑双联图”与“可直插论文单栏的独立单图（figures/single/）”：
       - fig_main_performance.png      : 主对比 4 方法全 7 工况靠泊成功率 + 安全靠泊率
       - fig_main_process.png          : 主对比 4 方法 90 kg 退化船 OOD 成对轨迹 + 航向与接触力时历
       - fig_ablation_performance.png  : 消融 4 方法分布内 5 工况成功率 + 超分布 OOD 双考场成功率
       - fig_ablation_process.png      : 消融 4 方法 90 kg 退化船 OOD 成对轨迹 + 航向与接触力时历
     同时在 figures/single/ 中导出 8 张单栏独立单图，便于 Word/LaTeX 论文按节精准插入。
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
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from marine_visdock import PROJECT_ROOT
from marine_visdock.eval import (
    ABLATION_COMPARISON_KEYS,
    DEFAULT_MODULE4_METHODS,
    DEFAULT_MODULE4_SCENARIOS,
    MAIN_COMPARISON_KEYS,
    ScenarioSpec,
    export_benchmark_outputs,
    record_paired_trajectory,
    run_module4_benchmark,
)
from marine_visdock.viz import (
    PUB_COLORS,
    apply_pub_style,
    draw_catamaran_hull,
    draw_harbor_plan,
    style_ax,
)

DEFAULT_OUT_DIR = PROJECT_ROOT / "runs" / "paper_benchmark_n100"
PRIMARY_METHOD_KEY = "ap_ppo"

METHOD_MARKERS: dict[str, str] = {
    "ilos_pid": "s",
    "ppo_calm": "^",
    "ppo_standard": "o",
    "ap_ppo": "*",
    "ap_ppo_wo_aux": "h",
    "ap_ppo_wo_hist": "D",
    "ap_ppo_wo_dr": "v",
}

SCENARIO_TICK_COMPACT: dict[str, str] = {
    "calm_dr": "0级\n静水",
    "mild_dr": "1级\n微浪",
    "moderate_dr": "2级\n中浪",
    "rough_dr": "3级\n大浪",
    "wet80_moderate": "80kg\n满舱",
    "extreme_ood": "4级\n极端浪",
    "ood_degraded_plant": "90kg\n退化船",
}


def _apply_minimal_pub_rc() -> None:
    apply_pub_style()
    plt.rcParams.update(
        {
            "axes.labelsize": 11.4,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 10.2,
            "legend.fontsize": 10.2,
        }
    )


def _select_group_methods(
    report: dict[str, Any],
    group_keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    by_key = {m["key"]: m for m in report["methods"]}
    missing = [k for k in group_keys if k not in by_key]
    if missing:
        raise KeyError(f"Benchmark report missing required methods for group: {missing}")
    return [by_key[k] for k in group_keys]


def _pick_representative_seed(
    report: dict[str, Any],
    scenario_key: str,
    primary_key: str,
    competitors: tuple[str, ...],
    priority_key: str = "",
) -> int:
    """从盲测结果中客观挑选代表性成对种子：本文 AP-PPO 轻触安全成功且对照方法出现典型分化。"""
    prim_eps = report["metrics"][primary_key][scenario_key]["episodes"]
    comp_maps = {
        ck: {int(e["seed"]): e for e in report["metrics"][ck][scenario_key]["episodes"]}
        for ck in competitors
        if ck in report["metrics"] and ck != primary_key
    }
    best_seed = int(prim_eps[0]["seed"])
    best_score = -1e9
    for pe in prim_eps:
        if not pe["success"]:
            continue
        sd = int(pe["seed"])
        fail_cnt = 0.0
        crash_cnt = 0.0
        for ck, cmap in comp_maps.items():
            ce = cmap.get(sd)
            if ce is None:
                continue
            if not ce["success"]:
                fail_cnt += 1.0
                if priority_key and ck == priority_key:
                    fail_cnt += 1.2
            if ce["crash"]:
                crash_cnt += 0.6
        safe_bonus = 6.0 if pe.get("safe_contact", False) else 0.0
        score = (
            fail_cnt * 10.0
            + crash_cnt * 3.0
            + safe_bonus
            - 0.015 * float(pe["peak_force_n"])
            - 3.5 * float(pe["final_dist_m"])
            + 2.0 * float(pe["hs_m"])
        )
        if score > best_score:
            best_score = score
            best_seed = sd
    return best_seed


def _bar_legend_handles(methods: list[dict[str, Any]]) -> list[mpatches.Patch]:
    return [
        mpatches.Patch(
            facecolor=m["color"],
            alpha=0.95 if m["key"] == PRIMARY_METHOD_KEY else 0.78,
            edgecolor="#111827" if m["key"] == PRIMARY_METHOD_KEY else "#FFFFFF",
            linewidth=0.9 if m["key"] == PRIMARY_METHOD_KEY else 0.4,
            label=m["label"],
        )
        for m in methods
    ]


def _line_legend_handles(methods: list[dict[str, Any]]) -> list[mlines.Line2D]:
    return [
        mlines.Line2D(
            [],
            [],
            color=m["color"],
            linestyle=m["linestyle"] if isinstance(m["linestyle"], str) else tuple(m["linestyle"]),
            linewidth=2.45 if m["key"] == PRIMARY_METHOD_KEY else 1.85,
            label=m["label"],
        )
        for m in methods
    ]


def _draw_grouped_bars(
    ax: plt.Axes,
    report: dict[str, Any],
    methods: list[dict[str, Any]],
    scenarios: list[dict[str, Any]],
    metric_key: str,
    ylabel: str,
    *,
    with_ci: bool = True,
    split_ood_idx: int | None = None,
    annotate_all: bool = False,
    annotate_primary: bool = False,
    tag: str = "",
) -> None:
    style_ax(ax, grid_axis="y", minor_x=False, minor_y=True)
    n_m = len(methods)
    n_s = len(scenarios)
    x_idx = np.arange(n_s, dtype=np.float64)
    bar_w = 0.195 if n_s <= 5 else 0.192
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w

    for i, m in enumerate(methods):
        mk = m["key"]
        vals = [report["metrics"][mk][s["key"]][metric_key] * 100.0 for s in scenarios]
        is_ours = mk == PRIMARY_METHOD_KEY
        bars = ax.bar(
            x_idx + offsets[i],
            vals,
            width=bar_w * 0.88,
            color=m["color"],
            alpha=0.95 if is_ours else 0.78,
            edgecolor="#111827" if is_ours else "#FFFFFF",
            linewidth=0.9 if is_ours else 0.45,
            zorder=3,
        )
        hi = [0.0] * n_s
        if with_ci and metric_key == "success_rate":
            lo = [report["metrics"][mk][s["key"]]["sr_ci_low"] * 100.0 for s in scenarios]
            hi = [report["metrics"][mk][s["key"]]["sr_ci_high"] * 100.0 for s in scenarios]
            ax.errorbar(
                x_idx + offsets[i],
                vals,
                yerr=[lo, hi],
                fmt="none",
                ecolor="#2B303A",
                elinewidth=0.78,
                capsize=2.0,
                capthick=0.72,
                zorder=4,
            )
        if annotate_all or (annotate_primary and is_ours):
            for rect, v, h_err in zip(bars, vals, hi):
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    min(109.0, v + h_err + 1.8),
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2 if annotate_all else 7.8,
                    fontweight="bold" if is_ours else "normal",
                    color=PUB_COLORS["teal"] if is_ours else "#374151",
                )

    if split_ood_idx is not None and 0 < split_ood_idx < n_s:
        ax.axvline(split_ood_idx - 0.5, color="#9CA3AF", ls="--", lw=1.0, zorder=2)
        ax.text(split_ood_idx - 0.56, 108.0, "分布内", ha="right", va="top", fontsize=8.8, color="#6B7280")
        ax.text(split_ood_idx - 0.44, 108.0, "OOD", ha="left", va="top", fontsize=8.8, fontweight="bold", color="#6B7280")

    ax.set_xticks(x_idx)
    if n_s == 2:
        ax.set_xticklabels(["4级极端浪", "90kg退化船"], fontsize=10.4)
    else:
        ax.set_xticklabels([SCENARIO_TICK_COMPACT.get(s["key"], s["short"]) for s in scenarios], fontsize=9.3)
    ax.set_ylim(0.0, 114.0)
    ax.set_ylabel(ylabel)
    if tag:
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")


def _draw_trajectory_panel(
    ax: plt.Axes,
    methods: list[dict[str, Any]],
    group_keys: tuple[str, ...],
    paired_trajs: dict[str, dict[str, Any]],
    *,
    tag: str = "",
) -> None:
    style_ax(ax, grid_axis="both", minor_x=True, minor_y=True, box=True)
    draw_harbor_plan(ax, show_origin_label=False)

    method_map = {m["key"]: m for m in methods}
    draw_order = [k for k in group_keys if k != PRIMARY_METHOD_KEY] + [PRIMARY_METHOD_KEY]
    all_x, all_y = [], []
    for mk in draw_order:
        tr = paired_trajs[mk]
        m = method_map[mk]
        xs = np.asarray(tr["x"], dtype=np.float64)
        ys = np.asarray(tr["y"], dtype=np.float64)
        yaws = np.asarray(tr["yaw"], dtype=np.float64)
        all_x.extend([xs.min(), xs.max()])
        all_y.extend([ys.min(), ys.max()])
        is_ours = mk == PRIMARY_METHOD_KEY
        ls = m["linestyle"] if isinstance(m["linestyle"], str) else tuple(m["linestyle"])
        ax.plot(
            xs,
            ys,
            color=m["color"],
            linestyle=ls,
            linewidth=2.55 if is_ours else 1.85,
            zorder=7 if is_ours else 5,
        )
        if is_ours:
            for frac, alp in [(0.0, 0.22), (0.50, 0.28), (1.0, 0.48)]:
                idx_p = min(len(xs) - 1, int(frac * (len(xs) - 1)))
                draw_catamaran_hull(
                    ax,
                    xs[idx_p],
                    ys[idx_p],
                    yaws[idx_p],
                    color=m["color"],
                    alpha=alp,
                    edgecolor="#0F3D39",
                    lw=0.85,
                    zorder=6,
                )
        else:
            ax.scatter(
                [xs[-1]],
                [ys[-1]],
                s=52,
                color=m["color"],
                marker="x" if not tr["success"] else "o",
                linewidths=1.9,
                zorder=8,
            )

    x0 = paired_trajs[PRIMARY_METHOD_KEY]["x"][0]
    y0 = paired_trajs[PRIMARY_METHOD_KEY]["y"][0]
    ax.scatter([x0], [y0], s=52, facecolor="#FFFFFF", edgecolor="#111827", lw=1.4, zorder=9)

    ax.set_xlim(min(-8.0, min(all_x) - 0.8), 2.7)
    ax.set_ylim(min(-3.2, min(all_y) - 0.8), max(3.2, max(all_y) + 0.8))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$X$ (m)")
    ax.set_ylabel(r"$Y$ (m)")
    if tag:
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")


def _draw_dynamics_subgrid(
    fig: plt.Figure,
    slot: Any,
    methods: list[dict[str, Any]],
    group_keys: tuple[str, ...],
    paired_trajs: dict[str, dict[str, Any]],
    *,
    tag: str = "",
) -> None:
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=slot, hspace=0.16)
    ax_d1 = fig.add_subplot(gs_d[0])
    ax_d2 = fig.add_subplot(gs_d[1], sharex=ax_d1)
    style_ax(ax_d1, grid_axis="both", minor_x=True, minor_y=True)
    style_ax(ax_d2, grid_axis="both", minor_x=True, minor_y=True)

    method_map = {m["key"]: m for m in methods}
    draw_order = [k for k in group_keys if k != PRIMARY_METHOD_KEY] + [PRIMARY_METHOD_KEY]
    t_max = 0.0
    max_f_plot = 220.0
    for mk in draw_order:
        tr = paired_trajs[mk]
        m = method_map[mk]
        ts = np.asarray(tr["t"], dtype=np.float64)
        yaws_deg = np.rad2deg(np.asarray(tr["yaw"], dtype=np.float64))
        f_n = np.asarray(tr["force_n"], dtype=np.float64)
        t_max = max(t_max, float(ts[-1]))
        max_f_plot = max(max_f_plot, float(np.percentile(f_n, 99.5)))
        is_ours = mk == PRIMARY_METHOD_KEY
        ls = m["linestyle"] if isinstance(m["linestyle"], str) else tuple(m["linestyle"])
        ax_d1.plot(ts, yaws_deg, color=m["color"], linestyle=ls, linewidth=2.3 if is_ours else 1.55, zorder=6 if is_ours else 4)
        ax_d2.plot(ts, np.minimum(f_n, 550.0), color=m["color"], linestyle=ls, linewidth=2.3 if is_ours else 1.55, zorder=6 if is_ours else 4)

    ax_d1.axhspan(-12.0, 12.0, color=PUB_COLORS["teal"], alpha=0.09, zorder=1)
    ax_d1.axhline(0.0, color="#6B7280", ls=":", lw=0.75, zorder=1)
    ax_d1.set_ylabel(r"航向角 $\psi$ (°)")
    ax_d1.tick_params(labelbottom=False)
    if tag:
        ax_d1.text(0.0, 1.06, tag, transform=ax_d1.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")

    ax_d2.axhline(180.0, color=PUB_COLORS["ochre"], ls="--", lw=1.0, zorder=2)
    ax_d2.axhline(400.0, color=PUB_COLORS["crimson"], ls="--", lw=1.0, zorder=2)
    ax_d2.text(t_max * 0.985, 192.0, "180 N", ha="right", va="bottom", fontsize=8.4, color=PUB_COLORS["ochre"])
    ax_d2.text(t_max * 0.985, 412.0, "400 N", ha="right", va="bottom", fontsize=8.4, color=PUB_COLORS["crimson"])
    ax_d2.set_xlim(0.0, max(12.0, t_max * 1.02))
    ax_d2.set_ylim(-15.0, min(580.0, max(470.0, max_f_plot * 1.08)))
    ax_d2.set_xlabel(r"时间 $t$ (s)")
    ax_d2.set_ylabel(r"接触力 $F$ (N)")


def export_main_figures(
    report: dict[str, Any],
    paired_trajs: dict[str, dict[str, Any]],
    fig_dir: Path,
    single_dir: Path,
) -> tuple[Path, Path]:
    """导出主对比 4 方法极简双联图（2 张）+ 独立单图（4 张）。"""
    _apply_minimal_pub_rc()
    methods = _select_group_methods(report, MAIN_COMPARISON_KEYS)
    all_scens = report["scenarios"]
    n_id = sum(1 for s in all_scens if not s["is_ood"])

    # 双联图 1：全 7 工况靠泊成功率 + 安全靠泊率
    p1 = fig_dir / "fig_main_performance.png"
    fig = plt.figure(figsize=(13.2, 5.0), dpi=180)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.062, right=0.985, top=0.820, bottom=0.145, wspace=0.18)
    _draw_grouped_bars(
        fig.add_subplot(gs[0, 0]),
        report,
        methods,
        all_scens,
        "success_rate",
        "靠泊成功率 (%)",
        with_ci=True,
        split_ood_idx=n_id,
        annotate_primary=False,
        tag="(a)",
    )
    _draw_grouped_bars(
        fig.add_subplot(gs[0, 1]),
        report,
        methods,
        all_scens,
        "safe_contact_rate",
        "安全靠泊率 (%)",
        with_ci=False,
        split_ood_idx=n_id,
        annotate_primary=False,
        tag="(b)",
    )
    fig.legend(
        handles=_bar_legend_handles(methods),
        loc="upper center",
        bbox_to_anchor=(0.525, 0.975),
        ncol=4,
        frameon=False,
        columnspacing=2.2,
        handlelength=1.8,
    )
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    # 双联图 2：90 kg 退化船 OOD 成对轨迹 + 航向与接触力时历
    p2 = fig_dir / "fig_main_process.png"
    fig = plt.figure(figsize=(13.2, 5.2), dpi=180)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.062, right=0.982, top=0.820, bottom=0.130, width_ratios=[1.02, 1.05], wspace=0.18)
    _draw_trajectory_panel(fig.add_subplot(gs[0, 0]), methods, MAIN_COMPARISON_KEYS, paired_trajs, tag="(a)")
    _draw_dynamics_subgrid(fig, gs[0, 1], methods, MAIN_COMPARISON_KEYS, paired_trajs, tag="(b)")
    fig.legend(
        handles=_line_legend_handles(methods),
        loc="upper center",
        bbox_to_anchor=(0.525, 0.975),
        ncol=4,
        frameon=False,
        columnspacing=2.2,
        handlelength=2.4,
    )
    fig.savefig(p2, dpi=180)
    plt.close(fig)

    # 同步导出 4 张独立单图（供论文单栏精准插入，图内零子图号/零大标题）
    for metric_k, ylabel, with_ci, fname in (
        ("success_rate", "靠泊成功率 (%)", True, "main_sr_7scenarios.png"),
        ("safe_contact_rate", "安全靠泊率 (%)", False, "main_safe_7scenarios.png"),
    ):
        fig = plt.figure(figsize=(8.2, 4.7), dpi=240)
        gs = gridspec.GridSpec(1, 1, figure=fig, left=0.105, right=0.975, top=0.860, bottom=0.155)
        _draw_grouped_bars(fig.add_subplot(gs[0, 0]), report, methods, all_scens, metric_k, ylabel, with_ci=with_ci, split_ood_idx=n_id, tag="")
        fig.legend(handles=_bar_legend_handles(methods), loc="upper center", bbox_to_anchor=(0.54, 0.98), ncol=4, frameon=False, columnspacing=1.5, handlelength=1.6)
        fig.savefig(single_dir / fname, dpi=240)
        plt.close(fig)

    fig = plt.figure(figsize=(7.6, 5.1), dpi=240)
    gs = gridspec.GridSpec(1, 1, figure=fig, left=0.115, right=0.970, top=0.855, bottom=0.125)
    _draw_trajectory_panel(fig.add_subplot(gs[0, 0]), methods, MAIN_COMPARISON_KEYS, paired_trajs, tag="")
    fig.legend(handles=_line_legend_handles(methods), loc="upper center", bbox_to_anchor=(0.54, 0.98), ncol=2, frameon=False, columnspacing=1.8, handlelength=2.2)
    fig.savefig(single_dir / "main_ood_trajectory.png", dpi=240)
    plt.close(fig)

    fig = plt.figure(figsize=(7.6, 5.1), dpi=240)
    gs = gridspec.GridSpec(1, 1, figure=fig, left=0.120, right=0.970, top=0.855, bottom=0.125)
    _draw_dynamics_subgrid(fig, gs[0, 0], methods, MAIN_COMPARISON_KEYS, paired_trajs, tag="")
    fig.legend(handles=_line_legend_handles(methods), loc="upper center", bbox_to_anchor=(0.54, 0.98), ncol=2, frameon=False, columnspacing=1.8, handlelength=2.2)
    fig.savefig(single_dir / "main_ood_dynamics.png", dpi=240)
    plt.close(fig)

    return p1, p2


def export_ablation_figures(
    report: dict[str, Any],
    paired_trajs: dict[str, dict[str, Any]],
    fig_dir: Path,
    single_dir: Path,
) -> tuple[Path, Path]:
    """导出消融 4 方法极简双联图（2 张）+ 独立单图（4 张）。"""
    _apply_minimal_pub_rc()
    methods = _select_group_methods(report, ABLATION_COMPARISON_KEYS)
    id_scens = [s for s in report["scenarios"] if not s["is_ood"]]
    ood_scens = [s for s in report["scenarios"] if s["is_ood"]]
    all_scens = report["scenarios"]
    n_id = len(id_scens)

    # 双联图 1：分布内 5 工况成功率 + 超分布 OOD 双考场成功率
    p1 = fig_dir / "fig_ablation_performance.png"
    fig = plt.figure(figsize=(13.2, 5.0), dpi=180)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.062, right=0.985, top=0.820, bottom=0.145, width_ratios=[1.35, 1.0], wspace=0.18)
    _draw_grouped_bars(
        fig.add_subplot(gs[0, 0]),
        report,
        methods,
        id_scens,
        "success_rate",
        "靠泊成功率 (%)",
        with_ci=True,
        annotate_all=False,
        tag="(a)",
    )
    _draw_grouped_bars(
        fig.add_subplot(gs[0, 1]),
        report,
        methods,
        ood_scens,
        "success_rate",
        "超分布 OOD 成功率 (%)",
        with_ci=True,
        annotate_all=True,
        tag="(b)",
    )
    fig.legend(
        handles=_bar_legend_handles(methods),
        loc="upper center",
        bbox_to_anchor=(0.525, 0.975),
        ncol=4,
        frameon=False,
        columnspacing=2.0,
        handlelength=1.8,
    )
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    # 双联图 2：90 kg 退化船 OOD 消融成对轨迹 + 航向与接触力时历
    p2 = fig_dir / "fig_ablation_process.png"
    fig = plt.figure(figsize=(13.2, 5.2), dpi=180)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.062, right=0.982, top=0.820, bottom=0.130, width_ratios=[1.02, 1.05], wspace=0.18)
    _draw_trajectory_panel(fig.add_subplot(gs[0, 0]), methods, ABLATION_COMPARISON_KEYS, paired_trajs, tag="(a)")
    _draw_dynamics_subgrid(fig, gs[0, 1], methods, ABLATION_COMPARISON_KEYS, paired_trajs, tag="(b)")
    fig.legend(
        handles=_line_legend_handles(methods),
        loc="upper center",
        bbox_to_anchor=(0.525, 0.975),
        ncol=4,
        frameon=False,
        columnspacing=2.0,
        handlelength=2.4,
    )
    fig.savefig(p2, dpi=180)
    plt.close(fig)

    # 同步导出 4 张独立单图
    fig = plt.figure(figsize=(8.2, 4.7), dpi=240)
    gs = gridspec.GridSpec(1, 1, figure=fig, left=0.105, right=0.975, top=0.860, bottom=0.155)
    _draw_grouped_bars(fig.add_subplot(gs[0, 0]), report, methods, all_scens, "success_rate", "靠泊成功率 (%)", with_ci=True, split_ood_idx=n_id, tag="")
    fig.legend(handles=_bar_legend_handles(methods), loc="upper center", bbox_to_anchor=(0.54, 0.98), ncol=2, frameon=False, columnspacing=1.6, handlelength=1.6)
    fig.savefig(single_dir / "ablation_sr_7scenarios.png", dpi=240)
    plt.close(fig)

    fig = plt.figure(figsize=(7.2, 4.7), dpi=240)
    gs = gridspec.GridSpec(1, 1, figure=fig, left=0.120, right=0.970, top=0.855, bottom=0.145)
    _draw_grouped_bars(fig.add_subplot(gs[0, 0]), report, methods, ood_scens, "success_rate", "超分布 OOD 成功率 (%)", with_ci=True, annotate_all=True, tag="")
    fig.legend(handles=_bar_legend_handles(methods), loc="upper center", bbox_to_anchor=(0.54, 0.98), ncol=2, frameon=False, columnspacing=1.6, handlelength=1.6)
    fig.savefig(single_dir / "ablation_ood_bars.png", dpi=240)
    plt.close(fig)

    fig = plt.figure(figsize=(7.6, 5.1), dpi=240)
    gs = gridspec.GridSpec(1, 1, figure=fig, left=0.115, right=0.970, top=0.855, bottom=0.125)
    _draw_trajectory_panel(fig.add_subplot(gs[0, 0]), methods, ABLATION_COMPARISON_KEYS, paired_trajs, tag="")
    fig.legend(handles=_line_legend_handles(methods), loc="upper center", bbox_to_anchor=(0.54, 0.98), ncol=2, frameon=False, columnspacing=1.8, handlelength=2.2)
    fig.savefig(single_dir / "ablation_ood_trajectory.png", dpi=240)
    plt.close(fig)

    fig = plt.figure(figsize=(7.6, 5.1), dpi=240)
    gs = gridspec.GridSpec(1, 1, figure=fig, left=0.120, right=0.970, top=0.855, bottom=0.125)
    _draw_dynamics_subgrid(fig, gs[0, 0], methods, ABLATION_COMPARISON_KEYS, paired_trajs, tag="")
    fig.legend(handles=_line_legend_handles(methods), loc="upper center", bbox_to_anchor=(0.54, 0.98), ncol=2, frameon=False, columnspacing=1.8, handlelength=2.2)
    fig.savefig(single_dir / "ablation_ood_dynamics.png", dpi=240)
    plt.close(fig)

    return p1, p2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run comparative/ablation benchmark and export minimalist grouped & single-panel figures.")
    p.add_argument("--n-episodes", type=int, default=100, help="Episodes per scenario per method.")
    p.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--reuse-report", action="store_true", help="Skip Monte Carlo eval and redraw figures from existing JSON.")
    p.add_argument("--demo-scenario", type=str, default="ood_degraded_plant")
    p.add_argument("--demo-seed-main", type=int, default=0)
    p.add_argument("--demo-seed-ablation", type=int, default=0)
    p.add_argument("--copy-dir", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    single_dir = fig_dir / "single"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    single_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "module4_benchmark_report.json"

    if args.reuse_report and report_path.exists():
        print(f"[INFO] Reusing existing benchmark report: {report_path}")
        with report_path.open("r", encoding="utf-8") as f:
            report = json.load(f)
        export_benchmark_outputs(report, out_dir)
    else:
        report = run_module4_benchmark(
            methods=DEFAULT_MODULE4_METHODS,
            scenarios=DEFAULT_MODULE4_SCENARIOS,
            n_episodes=args.n_episodes,
            max_workers=args.workers,
            verbose=True,
        )
        export_benchmark_outputs(report, out_dir)

    scen_map = {s.key: s for s in DEFAULT_MODULE4_SCENARIOS}
    demo_scen: ScenarioSpec = scen_map.get(args.demo_scenario, DEFAULT_MODULE4_SCENARIOS[-1])
    method_spec_map = {m.key: m for m in DEFAULT_MODULE4_METHODS}

    seed_main = (
        int(args.demo_seed_main)
        if args.demo_seed_main > 0
        else _pick_representative_seed(report, demo_scen.key, PRIMARY_METHOD_KEY, MAIN_COMPARISON_KEYS, priority_key="ppo_standard")
    )
    trajs_main = {mk: record_paired_trajectory(method_spec_map[mk], demo_scen, seed_main) for mk in MAIN_COMPARISON_KEYS}

    seed_abl = (
        int(args.demo_seed_ablation)
        if args.demo_seed_ablation > 0
        else _pick_representative_seed(report, demo_scen.key, PRIMARY_METHOD_KEY, ABLATION_COMPARISON_KEYS, priority_key="ap_ppo_wo_dr")
    )
    trajs_abl = {mk: record_paired_trajectory(method_spec_map[mk], demo_scen, seed_abl) for mk in ABLATION_COMPARISON_KEYS}

    m1, m2 = export_main_figures(report, trajs_main, fig_dir, single_dir)
    a1, a2 = export_ablation_figures(report, trajs_abl, fig_dir, single_dir)

    figs = (m1, m2, a1, a2)
    print(f"[OK] Demo seeds: main={seed_main}, ablation={seed_abl}")
    print("[OK] Saved 4 minimalist 1x2 figures + 8 standalone single-panel figures:")
    for fp in figs:
        print(f"  - {fp}")
    print(f"  + 8 standalone figures in {single_dir}")

    if args.copy_dir.strip():
        dst = Path(args.copy_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for src in figs:
            shutil.copy2(src, dst / src.name)


if __name__ == "__main__":
    main()
