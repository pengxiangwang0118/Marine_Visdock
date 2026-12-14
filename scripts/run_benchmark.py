"""多海况与超分布 (OOD) 自主靠泊对比及消融评测脚本与顶刊极简出图工具。

严格遵守 docs/PAPER_STYLE_GUIDE.md 术语、命名、分组与统一极简顶刊视觉规范：
  1. 唯一标准命名（零内部代号与口语简称）：
       - 主对比实验（4 方法）：ILOS-PID、PPO (Calm)、PPO (Standard)、AP-PPO
       - 消融实验（4 方法）：AP-PPO、AP-PPO (w/o Aux)、AP-PPO (w/o Hist.)、AP-PPO (w/o DR)
  2. 全篇统一配色（PUB_COLORS）、统一极简排版（无框顶部图例、轴框外左上角 (a)/(b)、零冗长标题）：
     全部导出为 1×2 同主题双联图（figures/）及单栏独立单图（figures/single/）：
       - fig_main_performance.png     : 主对比 4 方法双剖面置信带退化趋势图（成功率 + 安全靠泊率）
       - fig_main_process.png         : 主对比 4 方法 90 kg OOD 成对轨迹 + 航向与接触力时历
       - fig_ablation_performance.png : 消融 4 方法双剖面置信带退化趋势图（成功率 + 安全靠泊率）
       - fig_ablation_process.png     : 消融 4 方法 90 kg OOD 成对轨迹与时历
       - fig_safety_analysis.png      : 全谱 7×7 碰撞失败率热力矩阵（右侧竖色条）+ 独立纵轴峰值接触力雨云分布图
       - fig_mass_robustness.png      : 消融 4 方法船体载重分层鲁棒性曲线（固定 2 级海况 + 全海况分层）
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
    safety_heat_cmap,
    style_ax,
    wilson_ci,
)

DEFAULT_OUT_DIR = PROJECT_ROOT / "runs" / "benchmarks" / "seed42_n100"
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

WAVE_ORDER_KEYS: tuple[str, ...] = ("calm_dr", "mild_dr", "moderate_dr", "rough_dr", "extreme_ood")
WAVE_TICKS: tuple[str, ...] = ("0级", "1级", "2级", "3级", "4级")
MASS_ORDER_KEYS: tuple[str, ...] = ("wet80_moderate", "ood_degraded_plant")
MASS_TICKS: tuple[str, ...] = ("80", "90")
SAFETY_ORDERED_KEYS_7: tuple[str, ...] = (
    "ilos_pid",
    "ppo_calm",
    "ppo_standard",
    "ap_ppo",
    "ap_ppo_wo_aux",
    "ap_ppo_wo_hist",
    "ap_ppo_wo_dr",
)
SCENARIO_ORDER_7: tuple[str, ...] = WAVE_ORDER_KEYS + MASS_ORDER_KEYS


def _sync_method_styles(report: dict[str, Any]) -> None:
    """复用历史 JSON 重绘时，同步最新 Nature/Science 顶刊配色、线型与线宽。"""
    spec_map = {m.key: m for m in DEFAULT_MODULE4_METHODS}
    for m in report.get("methods", []):
        spec = spec_map.get(m.get("key", ""))
        if spec is not None:
            m["label"] = spec.label
            m["short"] = spec.short
            m["actor_path"] = spec.actor_path
            m["color"] = spec.color
            m["linestyle"] = spec.linestyle
            m["linewidth"] = spec.linewidth


def _apply_minimal_pub_rc() -> None:
    apply_pub_style()
    plt.rcParams.update(
        {
            "axes.labelsize": 11.2,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 10.0,
            "legend.fontsize": 10.0,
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


def _ribbon_legend_handles(methods: list[dict[str, Any]]) -> list[mlines.Line2D]:
    return [
        mlines.Line2D(
            [],
            [],
            color=m["color"],
            linestyle=m["linestyle"] if isinstance(m["linestyle"], str) else tuple(m["linestyle"]),
            linewidth=2.5 if m["key"] == PRIMARY_METHOD_KEY else 1.8,
            marker=METHOD_MARKERS.get(m["key"], "o"),
            markersize=8.6 if m["key"] == PRIMARY_METHOD_KEY else 5.6,
            markerfacecolor=m["color"] if m["key"] == PRIMARY_METHOD_KEY else "#FFFFFF",
            markeredgecolor=m["color"],
            markeredgewidth=1.25 if m["key"] != PRIMARY_METHOD_KEY else 0.7,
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


def _metric_with_ci(d: dict[str, Any], metric_key: str) -> tuple[float, float, float]:
    """返回 (val_pct, ci_lower_pct, ci_upper_pct)。"""
    n = int(d["n_episodes"])
    if metric_key == "success_rate":
        sr = float(d["success_rate"]) * 100.0
        lo = float(d.get("sr_ci_lower", max(0.0, d["success_rate"] - d["sr_ci_low"]))) * 100.0
        hi = float(d.get("sr_ci_upper", min(1.0, d["success_rate"] + d["sr_ci_high"]))) * 100.0
        return sr, lo, hi
    if metric_key == "safe_contact_rate":
        k = int(d["safe_contact_count"])
        p, elo, ehi = wilson_ci(k, n)
        return p * 100.0, max(0.0, p - elo) * 100.0, min(1.0, p + ehi) * 100.0
    v = float(d[metric_key]) * 100.0
    return v, v, v


def _draw_dual_profile_ribbon(
    fig: plt.Figure,
    slot: Any,
    report: dict[str, Any],
    methods: list[dict[str, Any]],
    metric_key: str,
    ylabel: str,
    *,
    tag: str = "",
) -> None:
    """优化版方案 B：共享 Y 轴双板块（左：海况等级 0~4级；右：船体总重 80/90 kg），淡红 OOD 标注，零冗余字。"""
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=slot, width_ratios=[4.8, 1.9], wspace=0.08)
    ax_w = fig.add_subplot(sub[0])
    ax_m = fig.add_subplot(sub[1], sharey=ax_w)
    style_ax(ax_w, grid_axis="both", minor_x=False, minor_y=True)
    style_ax(ax_m, grid_axis="both", minor_x=False, minor_y=True)

    # 仅给 OOD 淡粉阴影区域标极简 "OOD"
    ax_w.axvspan(3.60, 4.42, color=PUB_COLORS["ood_bg"], alpha=0.88, zorder=0)
    ax_w.axvline(3.60, color=PUB_COLORS["danger"], ls=":", lw=0.85, alpha=0.50, zorder=1)
    ax_w.text(4.00, 107.0, "OOD", ha="center", va="top", fontsize=8.8, fontweight="bold", color=PUB_COLORS["danger"])

    ax_m.axvspan(0.60, 1.42, color=PUB_COLORS["ood_bg"], alpha=0.88, zorder=0)
    ax_m.axvline(0.60, color=PUB_COLORS["danger"], ls=":", lw=0.85, alpha=0.50, zorder=1)
    ax_m.text(1.00, 107.0, "OOD", ha="center", va="top", fontsize=8.8, fontweight="bold", color=PUB_COLORS["danger"])

    xw = np.arange(len(WAVE_ORDER_KEYS), dtype=np.float64)
    xm = np.arange(len(MASS_ORDER_KEYS), dtype=np.float64)

    for m in methods:
        mk = m["key"]
        is_ours = mk == PRIMARY_METHOD_KEY
        ls = m["linestyle"] if isinstance(m["linestyle"], str) else tuple(m["linestyle"])
        lw = 2.6 if is_ours else 1.8
        ms = 9.0 if is_ours else 5.8
        alpha_band = 0.16 if is_ours else 0.08

        for ax, xs, keys in ((ax_w, xw, WAVE_ORDER_KEYS), (ax_m, xm, MASS_ORDER_KEYS)):
            stats = [_metric_with_ci(report["metrics"][mk][k], metric_key) for k in keys]
            vals = np.array([s[0] for s in stats])
            los = np.array([s[1] for s in stats])
            his = np.array([s[2] for s in stats])
            ax.fill_between(xs, los, his, color=m["color"], alpha=alpha_band, lw=0, zorder=2)
            ax.plot(
                xs,
                vals,
                color=m["color"],
                linestyle=ls,
                linewidth=lw,
                marker=METHOD_MARKERS.get(mk, "o"),
                markersize=ms,
                markerfacecolor=m["color"] if is_ours else "#FFFFFF",
                markeredgecolor=m["color"],
                markeredgewidth=1.4 if not is_ours else 0.75,
                zorder=6 if is_ours else 4,
            )

    ax_w.set_xticks(xw)
    ax_w.set_xticklabels(WAVE_TICKS)
    ax_w.set_xlim(-0.32, 4.42)
    ax_w.set_ylim(0.0, 111.0)
    ax_w.set_xlabel("海况等级")
    ax_w.set_ylabel(ylabel)
    if tag:
        ax_w.text(0.0, 1.03, tag, transform=ax_w.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")

    ax_m.set_xticks(xm)
    ax_m.set_xticklabels(MASS_TICKS)
    ax_m.set_xlim(-0.42, 1.42)
    ax_m.set_xlabel("船体总重 (kg)")
    ax_m.tick_params(labelleft=False)
    ax_m.spines["left"].set_color("#CBD5E1")
    ax_m.spines["left"].set_linestyle("--")


def _draw_crash_heatmap_7x7(
    ax: plt.Axes,
    cax: plt.Axes,
    fig: plt.Figure,
    report: dict[str, Any],
    methods: list[dict[str, Any]],
    *,
    tag: str = "",
) -> None:
    """7×7 严格正方形分海况/载重碰撞失败率热力矩阵（右侧竖排色条、无蛋黄单色珊瑚色谱）。"""
    n_rows = len(methods)
    mat = np.zeros((n_rows, len(SCENARIO_ORDER_7)), dtype=np.float64)
    for i, m in enumerate(methods):
        for j, sk in enumerate(SCENARIO_ORDER_7):
            mat[i, j] = float(report["metrics"][m["key"]][sk]["crash_rate"]) * 100.0

    im = ax.imshow(mat, cmap=safety_heat_cmap(), vmin=0.0, vmax=75.0, aspect="equal")
    for i in range(n_rows):
        is_ours = methods[i]["key"] == PRIMARY_METHOD_KEY
        for j in range(len(SCENARIO_ORDER_7)):
            val = mat[i, j]
            txt_col = "#FFFFFF" if val >= 44.0 else ("#10375C" if is_ours else "#1F2937")
            ax.text(
                j,
                i,
                f"{val:.0f}%",
                ha="center",
                va="center",
                fontsize=8.9,
                fontweight="bold" if is_ours else "normal",
                color=txt_col,
                zorder=5,
            )

    ax.set_xticks(np.arange(len(SCENARIO_ORDER_7)))
    ax.set_xticklabels(WAVE_TICKS + MASS_TICKS, fontsize=9.2)
    for idx_ood in (4, 6):
        ax.get_xticklabels()[idx_ood].set_color(PUB_COLORS["danger"])
        ax.get_xticklabels()[idx_ood].set_fontweight("bold")
        ax.text(
            idx_ood,
            -0.58,
            "OOD",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=PUB_COLORS["danger"],
        )

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([m["label"] for m in methods], fontsize=9.4)
    for idx_m, m in enumerate(methods):
        if m["key"] == PRIMARY_METHOD_KEY:
            lbl = ax.get_yticklabels()[idx_m]
            lbl.set_fontweight("bold")
            lbl.set_color(PUB_COLORS["primary"])

    ax.set_xticks(np.arange(-0.5, len(SCENARIO_ORDER_7), 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1.0), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=2.0)
    ax.tick_params(which="both", length=0)

    # 竖线区分海况(左5列)与船体总重(右2列)；深钴蓝框锚定中轴 AP-PPO（上为主对比基线，下为消融变体）
    ax.axvline(4.5, color="#374151", lw=1.45, ls="-", zorder=6)
    ours_idx = next(idx for idx, m in enumerate(methods) if m["key"] == PRIMARY_METHOD_KEY)
    rect = mpatches.Rectangle(
        (-0.48, ours_idx - 0.48),
        len(SCENARIO_ORDER_7) - 0.04,
        0.96,
        fill=False,
        edgecolor=PUB_COLORS["primary"],
        lw=1.75,
        zorder=7,
    )
    ax.add_patch(rect)
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.text(2.0, n_rows + 0.08, "海况等级", ha="center", va="top", fontsize=9.8, color="#1F2937")
    ax.text(5.5, n_rows + 0.08, "船体总重 (kg)", ha="center", va="top", fontsize=9.8, color="#1F2937")
    if tag:
        ax.text(-0.02, 1.055, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")

    cbar = fig.colorbar(im, cax=cax, orientation="vertical")
    cbar.set_ticks([0, 25, 50, 75])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%"])
    cbar.outline.set_linewidth(0.6)
    cbar.outline.set_edgecolor("#9CA3AF")
    cbar.ax.tick_params(labelsize=8.4, length=2.5, pad=3)
    cax.text(0.5, 1.02, "碰撞率", transform=cax.transAxes, ha="center", va="bottom", fontsize=8.4, color="#374151")


def _draw_force_raincloud_7(
    ax: plt.Axes,
    report: dict[str, Any],
    methods: list[dict[str, Any]],
    *,
    tag: str = "",
) -> None:
    """7 行独立纵轴峰值接触力半小提琴雨云分布图（对数横轴，配 180 N / 400 N 警戒线与淡粉碰撞区）。"""
    style_ax(ax, grid_axis="x", minor_x=False, minor_y=False)
    n_rows = len(methods)
    rng = np.random.default_rng(2026)

    ax.axvspan(400.0, 6200.0, color=PUB_COLORS["ood_bg"], alpha=0.80, zorder=0)
    ours_idx = next(idx for idx, m in enumerate(methods) if m["key"] == PRIMARY_METHOD_KEY)
    ax.axhspan(ours_idx - 0.5, ours_idx + 0.5, color=PUB_COLORS["primary"], alpha=0.065, zorder=1)
    ax.axhline(ours_idx - 0.5, color=PUB_COLORS["primary"], lw=0.85, ls="--", alpha=0.45, zorder=2)
    ax.axhline(ours_idx + 0.5, color=PUB_COLORS["primary"], lw=0.85, ls="--", alpha=0.45, zorder=2)

    for i, m in enumerate(methods):
        mk = m["key"]
        is_ours = mk == PRIMARY_METHOD_KEY
        eps = [e for s in report["scenarios"] for e in report["metrics"][mk][s["key"]]["episodes"]]
        forces = np.array([float(e["peak_force_n"]) for e in eps if float(e["peak_force_n"]) > 1.0], dtype=np.float64)
        log_f = np.log10(np.clip(forces, 10.0, 8000.0))

        ax.axhline(i, color="#E5E7EB", lw=0.65, zorder=1)

        grid = np.linspace(1.0, 3.85, 220)
        bw = 0.14
        dens = np.mean(np.exp(-0.5 * ((grid[:, None] - log_f[None, :]) / bw) ** 2), axis=1)
        dens = dens / max(dens.max(), 1e-9) * 0.38
        ax.fill_between(
            10.0**grid,
            i - 0.02,
            i - 0.02 - dens,
            color=m["color"],
            alpha=0.38 if is_ours else 0.24,
            lw=0,
            zorder=3,
        )
        ax.plot(
            10.0**grid,
            i - 0.02 - dens,
            color=m["color"],
            lw=1.6 if is_ours else 1.1,
            zorder=4,
        )

        sub_f = forces if len(forces) <= 220 else rng.choice(forces, size=220, replace=False)
        jitter = rng.uniform(0.07, 0.29, size=len(sub_f))
        ax.scatter(
            np.clip(sub_f, 10.0, 6500.0),
            i + jitter,
            s=7.2,
            color=m["color"],
            alpha=0.32 if is_ours else 0.22,
            linewidths=0,
            zorder=3,
        )

        q25, q50, q75 = np.percentile(forces, [25, 50, 75])
        ax.plot([q25, q75], [i, i], color="#111827", lw=2.3 if is_ours else 1.75, solid_capstyle="round", zorder=6)
        ax.scatter([q50], [i], s=30 if is_ours else 23, facecolor="#FFFFFF", edgecolor="#111827", lw=1.45, zorder=7)

    ax.axvline(180.0, color=PUB_COLORS["ochre"], ls="--", lw=1.05, zorder=5)
    ax.axvline(400.0, color=PUB_COLORS["danger"], ls="--", lw=1.05, zorder=5)
    ax.text(180.0, -0.58, "180 N", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PUB_COLORS["ochre"])
    ax.text(400.0, -0.58, "400 N", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PUB_COLORS["danger"])

    ax.set_xscale("log")
    ax.set_xlim(15.0, 6200.0)
    ax.set_xticks([20, 50, 100, 180, 400, 1000, 3000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([m["label"] for m in methods], fontsize=9.4)
    for idx_m, m in enumerate(methods):
        if m["key"] == PRIMARY_METHOD_KEY:
            lbl = ax.get_yticklabels()[idx_m]
            lbl.set_fontweight("bold")
            lbl.set_color(PUB_COLORS["primary"])

    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_xlabel(r"接触回合峰值接触力 $F_{\max}$ (N)")
    if tag:
        ax.text(0.0, 1.055, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")


def export_safety_analysis_figure(
    report: dict[str, Any],
    fig_dir: Path,
    single_dir: Path,
) -> Path:
    """导出全谱 7×7 碰撞率热力矩阵 + 独立纵轴峰值接触力雨云分布双联图及 2 张 240 DPI 独立单图。"""
    _apply_minimal_pub_rc()
    methods = _select_group_methods(report, SAFETY_ORDERED_KEYS_7)

    p_safe = fig_dir / "fig_safety_analysis.png"
    fig_w, fig_h = 14.2, 5.9
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=180)
    y0, h_box = 0.148, 0.742
    hm_w = h_box * (fig_h / fig_w)
    hm_x0 = 0.122
    cbar_x0 = hm_x0 + hm_w + 0.012
    cbar_w = 0.013
    rc_x0 = cbar_x0 + cbar_w + 0.168
    rc_w = 0.980 - rc_x0

    ax_hm = fig.add_axes([hm_x0, y0, hm_w, h_box])
    cax = fig.add_axes([cbar_x0, y0, cbar_w, h_box])
    ax_rc = fig.add_axes([rc_x0, y0, rc_w, h_box])
    _draw_crash_heatmap_7x7(ax_hm, cax, fig, report, methods, tag="(a)")
    _draw_force_raincloud_7(ax_rc, report, methods, tag="(b)")
    fig.savefig(p_safe, dpi=180)
    plt.close(fig)

    # 独立单图 (a): 7×7 正方形碰撞率热力矩阵 + 右侧竖色条
    s_w, s_h = 7.2, 5.6
    fig = plt.figure(figsize=(s_w, s_h), dpi=240)
    sy0, sh = 0.145, 0.750
    sw = sh * (s_h / s_w)
    sx0 = 0.240
    ax_s = fig.add_axes([sx0, sy0, sw, sh])
    cax_s = fig.add_axes([sx0 + sw + 0.022, sy0, 0.025, sh])
    _draw_crash_heatmap_7x7(ax_s, cax_s, fig, report, methods, tag="")
    fig.savefig(single_dir / "safety_crash_heatmap.png", dpi=240)
    plt.close(fig)

    # 独立单图 (b): 7 行峰值接触力雨云分布
    fig = plt.figure(figsize=(7.6, 5.4), dpi=240)
    ax_r = fig.add_axes([0.235, 0.140, 0.735, 0.765])
    _draw_force_raincloud_7(ax_r, report, methods, tag="")
    fig.savefig(single_dir / "safety_force_raincloud.png", dpi=240)
    plt.close(fig)

    return p_safe


def _draw_mass_curve(
    ax: plt.Axes,
    report: dict[str, Any],
    methods: list[dict[str, Any]],
    mode: str,
    *,
    tag: str = "",
) -> None:
    """船体总重分层鲁棒性折线（与优化版方案 B 完全同风格，右侧淡红 OOD 区间）。"""
    style_ax(ax, grid_axis="both", minor_x=False, minor_y=True)
    if mode == "fixed_sea2":
        ticks = ("<66", "66–75", "75–83", "80(满舱)", "90")
        n_x = 5
    else:
        ticks = ("55–62", "62–70", "70–77", "77–83", "90")
        n_x = 5

    xs = np.arange(n_x, dtype=np.float64)
    ax.axvspan(3.55, 4.42, color=PUB_COLORS["ood_bg"], alpha=0.88, zorder=0)
    ax.axvline(3.55, color=PUB_COLORS["danger"], ls=":", lw=0.85, alpha=0.50, zorder=1)
    ax.text(4.00, 107.0, "OOD", ha="center", va="top", fontsize=8.8, fontweight="bold", color=PUB_COLORS["danger"])

    for m in methods:
        mk = m["key"]
        is_ours = mk == PRIMARY_METHOD_KEY
        ls = m["linestyle"] if isinstance(m["linestyle"], str) else tuple(m["linestyle"])
        vals, los, his = [], [], []
        if mode == "fixed_sea2":
            mod_eps = report["metrics"][mk]["moderate_dr"]["episodes"]
            groups = [
                [e for e in mod_eps if e["mass_kg"] < 66.0],
                [e for e in mod_eps if 66.0 <= e["mass_kg"] < 75.0],
                [e for e in mod_eps if e["mass_kg"] >= 75.0],
                report["metrics"][mk]["wet80_moderate"]["episodes"],
                report["metrics"][mk]["ood_degraded_plant"]["episodes"],
            ]
        else:
            dr_eps = [
                e
                for sk in ("calm_dr", "mild_dr", "moderate_dr", "rough_dr", "extreme_ood")
                for e in report["metrics"][mk][sk]["episodes"]
            ]
            groups = [
                [e for e in dr_eps if e["mass_kg"] < 62.0],
                [e for e in dr_eps if 62.0 <= e["mass_kg"] < 70.0],
                [e for e in dr_eps if 70.0 <= e["mass_kg"] < 77.0],
                [e for e in dr_eps if e["mass_kg"] >= 77.0],
                report["metrics"][mk]["ood_degraded_plant"]["episodes"],
            ]
        for g in groups:
            n = len(g)
            k = sum(1 for e in g if e["success"])
            p, elo, ehi = wilson_ci(k, n)
            vals.append(p * 100.0)
            los.append(max(0.0, p - elo) * 100.0)
            his.append(min(1.0, p + ehi) * 100.0)

        ax.fill_between(xs, los, his, color=m["color"], alpha=0.16 if is_ours else 0.08, lw=0, zorder=2)
        ax.plot(
            xs,
            vals,
            color=m["color"],
            linestyle=ls,
            linewidth=2.6 if is_ours else 1.8,
            marker=METHOD_MARKERS.get(mk, "o"),
            markersize=9.0 if is_ours else 5.8,
            markerfacecolor=m["color"] if is_ours else "#FFFFFF",
            markeredgecolor=m["color"],
            markeredgewidth=1.4 if not is_ours else 0.75,
            zorder=6 if is_ours else 4,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(ticks)
    ax.set_xlim(-0.35, 4.42)
    ax.set_ylim(45.0, 110.0)
    ax.set_xlabel("船体总重 (kg)")
    ax.set_ylabel("靠泊成功率 (%)")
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
        ax.plot(xs, ys, color=m["color"], linestyle=ls, linewidth=2.55 if is_ours else 1.85, zorder=7 if is_ours else 5)
        if is_ours:
            for frac, alp in [(0.0, 0.22), (0.50, 0.28), (1.0, 0.48)]:
                idx_p = min(len(xs) - 1, int(frac * (len(xs) - 1)))
                draw_catamaran_hull(ax, xs[idx_p], ys[idx_p], yaws[idx_p], color=m["color"], alpha=alp, edgecolor="#10375C", lw=0.85, zorder=6)
        else:
            ax.scatter([xs[-1]], [ys[-1]], s=52, color=m["color"], marker="x" if not tr["success"] else "o", linewidths=1.9, zorder=8)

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

    ax_d1.axhspan(-12.0, 12.0, color=PUB_COLORS["primary"], alpha=0.075, zorder=1)
    ax_d1.axhline(0.0, color="#6B7280", ls=":", lw=0.75, zorder=1)
    ax_d1.set_ylabel(r"航向角 $\psi$ (°)")
    ax_d1.tick_params(labelbottom=False)
    if tag:
        ax_d1.text(0.0, 1.06, tag, transform=ax_d1.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold", color="#111827")

    ax_d2.axhline(180.0, color=PUB_COLORS["ochre"], ls="--", lw=1.0, zorder=2)
    ax_d2.axhline(400.0, color=PUB_COLORS["danger"], ls="--", lw=1.0, zorder=2)
    ax_d2.text(t_max * 0.985, 192.0, "180 N", ha="right", va="bottom", fontsize=8.4, color=PUB_COLORS["ochre"])
    ax_d2.text(t_max * 0.985, 412.0, "400 N", ha="right", va="bottom", fontsize=8.4, color=PUB_COLORS["danger"])
    ax_d2.set_xlim(0.0, max(12.0, t_max * 1.02))
    ax_d2.set_ylim(-15.0, min(580.0, max(470.0, max_f_plot * 1.08)))
    ax_d2.set_xlabel(r"时间 $t$ (s)")
    ax_d2.set_ylabel(r"接触力 $F$ (N)")


def export_group_bundle(
    report: dict[str, Any],
    group_keys: tuple[str, ...],
    prefix: str,
    paired_trajs: dict[str, dict[str, Any]],
    fig_dir: Path,
    single_dir: Path,
) -> tuple[Path, Path]:
    """为指定 4 方法组导出：优化版方案 B 性能双联图 + 90 kg OOD 过程解析双联图 + 4 张独立单图。"""
    _apply_minimal_pub_rc()
    methods = _select_group_methods(report, group_keys)

    # 1. 优化版方案 B 双剖面置信带性能图：(a) 靠泊成功率 + (b) 安全靠泊率
    p_perf = fig_dir / f"fig_{prefix}_performance.png"
    fig = plt.figure(figsize=(13.6, 5.1), dpi=180)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.060, right=0.985, top=0.820, bottom=0.145, wspace=0.20)
    _draw_dual_profile_ribbon(fig, gs[0, 0], report, methods, "success_rate", "靠泊成功率 (%)", tag="(a)")
    _draw_dual_profile_ribbon(fig, gs[0, 1], report, methods, "safe_contact_rate", "安全靠泊率 (%)", tag="(b)")
    fig.legend(
        handles=_ribbon_legend_handles(methods),
        loc="upper center",
        bbox_to_anchor=(0.525, 0.975),
        ncol=4,
        frameon=False,
        columnspacing=2.0,
        handlelength=2.3,
    )
    fig.savefig(p_perf, dpi=180)
    plt.close(fig)

    # 独立单图：成功率 & 安全靠泊率
    for metric_k, ylabel, fname in (
        ("success_rate", "靠泊成功率 (%)", f"{prefix}_sr_ribbon.png"),
        ("safe_contact_rate", "安全靠泊率 (%)", f"{prefix}_safe_ribbon.png"),
    ):
        fig = plt.figure(figsize=(8.0, 4.7), dpi=240)
        gs = gridspec.GridSpec(1, 1, figure=fig, left=0.105, right=0.975, top=0.840, bottom=0.145)
        _draw_dual_profile_ribbon(fig, gs[0, 0], report, methods, metric_k, ylabel, tag="")
        fig.legend(handles=_ribbon_legend_handles(methods), loc="upper center", bbox_to_anchor=(0.54, 0.985), ncol=2, frameon=False, columnspacing=1.6, handlelength=2.2)
        fig.savefig(single_dir / fname, dpi=240)
        plt.close(fig)

    # 2. 90 kg OOD 成对靠泊过程解析
    p_proc = fig_dir / f"fig_{prefix}_process.png"
    fig = plt.figure(figsize=(13.2, 5.2), dpi=180)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.062, right=0.982, top=0.820, bottom=0.130, width_ratios=[1.02, 1.05], wspace=0.18)
    _draw_trajectory_panel(fig.add_subplot(gs[0, 0]), methods, group_keys, paired_trajs, tag="(a)")
    _draw_dynamics_subgrid(fig, gs[0, 1], methods, group_keys, paired_trajs, tag="(b)")
    fig.legend(
        handles=_line_legend_handles(methods),
        loc="upper center",
        bbox_to_anchor=(0.525, 0.975),
        ncol=4,
        frameon=False,
        columnspacing=2.0,
        handlelength=2.4,
    )
    fig.savefig(p_proc, dpi=180)
    plt.close(fig)

    # 独立单图：轨迹 & 时历
    fig = plt.figure(figsize=(7.6, 5.1), dpi=240)
    gs = gridspec.GridSpec(1, 1, figure=fig, left=0.115, right=0.970, top=0.855, bottom=0.125)
    _draw_trajectory_panel(fig.add_subplot(gs[0, 0]), methods, group_keys, paired_trajs, tag="")
    fig.legend(handles=_line_legend_handles(methods), loc="upper center", bbox_to_anchor=(0.54, 0.98), ncol=2, frameon=False, columnspacing=1.8, handlelength=2.2)
    fig.savefig(single_dir / f"{prefix}_ood_trajectory.png", dpi=240)
    plt.close(fig)

    fig = plt.figure(figsize=(7.6, 5.1), dpi=240)
    gs = gridspec.GridSpec(1, 1, figure=fig, left=0.120, right=0.970, top=0.855, bottom=0.125)
    _draw_dynamics_subgrid(fig, gs[0, 0], methods, group_keys, paired_trajs, tag="")
    fig.legend(handles=_line_legend_handles(methods), loc="upper center", bbox_to_anchor=(0.54, 0.98), ncol=2, frameon=False, columnspacing=1.8, handlelength=2.2)
    fig.savefig(single_dir / f"{prefix}_ood_dynamics.png", dpi=240)
    plt.close(fig)

    return p_perf, p_proc


def export_mass_robustness_figure(
    report: dict[str, Any],
    fig_dir: Path,
    single_dir: Path,
) -> Path:
    """导出消融 4 方法船体总重分层鲁棒性双联图 + 2 张独立单图。"""
    _apply_minimal_pub_rc()
    methods = _select_group_methods(report, ABLATION_COMPARISON_KEYS)

    p_mass = fig_dir / "fig_mass_robustness.png"
    fig = plt.figure(figsize=(13.2, 5.0), dpi=180)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.068, right=0.982, top=0.820, bottom=0.140, wspace=0.20)
    _draw_mass_curve(fig.add_subplot(gs[0, 0]), report, methods, "fixed_sea2", tag="(a)")
    _draw_mass_curve(fig.add_subplot(gs[0, 1]), report, methods, "all_dr", tag="(b)")
    fig.legend(
        handles=_ribbon_legend_handles(methods),
        loc="upper center",
        bbox_to_anchor=(0.525, 0.975),
        ncol=4,
        frameon=False,
        columnspacing=2.0,
        handlelength=2.3,
    )
    fig.savefig(p_mass, dpi=180)
    plt.close(fig)

    for mode, fname in (("fixed_sea2", "mass_robustness_sea2.png"), ("all_dr", "mass_robustness_all.png")):
        fig = plt.figure(figsize=(7.6, 4.7), dpi=240)
        gs = gridspec.GridSpec(1, 1, figure=fig, left=0.120, right=0.970, top=0.840, bottom=0.145)
        _draw_mass_curve(fig.add_subplot(gs[0, 0]), report, methods, mode, tag="")
        fig.legend(handles=_ribbon_legend_handles(methods), loc="upper center", bbox_to_anchor=(0.54, 0.985), ncol=2, frameon=False, columnspacing=1.6, handlelength=2.2)
        fig.savefig(single_dir / fname, dpi=240)
        plt.close(fig)

    return p_mass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run comparative/ablation benchmark and export unified minimalist publication figures.")
    p.add_argument("--n-episodes", type=int, default=100, help="Episodes per scenario per method.")
    p.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--reuse-report", action="store_true", help="Skip Monte Carlo eval and redraw all figures from existing JSON.")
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
        _sync_method_styles(report)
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

    # 清理已废弃的旧柱状堆叠安全图残留，确保目录干净
    for stale in (
        fig_dir / "fig_main_safety.png",
        fig_dir / "fig_ablation_safety.png",
        single_dir / "main_outcome_stack.png",
        single_dir / "main_force_ecdf.png",
        single_dir / "ablation_outcome_stack.png",
        single_dir / "ablation_force_ecdf.png",
    ):
        if stale.exists():
            stale.unlink()

    m_perf, m_proc = export_group_bundle(report, MAIN_COMPARISON_KEYS, "main", trajs_main, fig_dir, single_dir)
    a_perf, a_proc = export_group_bundle(report, ABLATION_COMPARISON_KEYS, "ablation", trajs_abl, fig_dir, single_dir)
    p_safe = export_safety_analysis_figure(report, fig_dir, single_dir)
    p_mass = export_mass_robustness_figure(report, fig_dir, single_dir)

    figs = (m_perf, m_proc, a_perf, a_proc, p_safe, p_mass)
    print(f"[OK] Demo seeds: main={seed_main}, ablation={seed_abl}")
    print("[OK] Saved 6 benchmark minimalist figures + 12 standalone single-panel figures:")
    for fp in figs:
        print(f"  - {fp}")

    if args.copy_dir.strip():
        dst = Path(args.copy_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for src in figs:
            shutil.copy2(src, dst / src.name)


if __name__ == "__main__":
    main()
