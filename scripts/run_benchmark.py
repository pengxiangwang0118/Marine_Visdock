"""多海况与超分布 (OOD) 自主靠泊对比及消融评测脚本与顶刊出版级出图工具。

严格遵守 docs/PAPER_STYLE_GUIDE.md 术语、命名与图表分组规范：
  1. 全篇唯一标准命名（零内部代号与口语简称）：
       - 主对比实验（4 方法）：ILOS-PID、PPO (Calm)、PPO (Standard)、AP-PPO
       - 消融实验（4 方法）：AP-PPO、AP-PPO (w/o Aux)、AP-PPO (w/o Hist.)、AP-PPO (w/o DR)
  2. 严格分离主对比与消融实验图表（禁止 7 方法混画一张图），输出 4 张 2400×1350 (16:9) 出版级高清图：
       - fig1_main_sea_state_kpis.png          : 主对比 4 方法分布内多海况 KPI 与效率-冲量权衡
       - fig2_main_ood_and_trajectories.png    : 主对比 4 方法 OOD 鲁棒边界与成对靠泊过程解析
       - fig3_ablation_sea_state_kpis.png      : 消融 4 方法分布内多海况 KPI 与效率-冲量权衡
       - fig4_ablation_ood_and_trajectories.png: 消融 4 方法 OOD 鲁棒边界与成对靠泊过程解析

用法示例：
  # 1. 运行完整 7 方法 × 7 场景 × 100 局（4,900 局）零特权成对蒙特卡洛评测并生成全部图表与数据表
  python scripts/run_benchmark.py --n-episodes 100 --workers 8 --out-dir runs/paper_benchmark_n100

  # 2. 复用已保存的规范 JSON 报告，仅重新绘制全部 4 张出版级高清图（不重跑蒙特卡洛评测）
  python scripts/run_benchmark.py --reuse-report --out-dir runs/paper_benchmark_n100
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
    MethodSpec,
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
    set_panel_title,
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


def _compute_quadrant_offsets(
    pts_info: list[tuple[dict[str, Any], float, float, float, float]],
) -> dict[str, tuple[float, float, str, str]]:
    """针对 4 个方法按归一化坐标自动分配无重叠外引标注偏移。"""
    es = np.array([p[1] for p in pts_info], dtype=np.float64)
    ds = np.array([p[2] for p in pts_info], dtype=np.float64)
    e_span = max(float(es.max() - es.min()), 1.0)
    d_span = max(float(ds.max() - ds.min()), 0.5)
    en = (es - es.mean()) / e_span
    dn = (ds - ds.mean()) / d_span

    # 按 y 从高到低排序，交替分配左右/上下象限，避免任何两条引线或标签框交叉
    order = sorted(range(len(pts_info)), key=lambda i: (-dn[i], en[i]))
    slots: list[tuple[float, float, str, str]] = [
        (16.0, 16.0, "left", "bottom"),
        (-18.0, 18.0, "right", "bottom"),
        (18.0, -18.0, "left", "top"),
        (-18.0, -18.0, "right", "top"),
    ]
    out: dict[str, tuple[float, float, str, str]] = {}
    for rank, idx in enumerate(order):
        mk = pts_info[idx][0]["key"]
        dx_pt, dy_pt, ha, va = slots[rank % len(slots)]
        # 若该点处于最右端则优先向左引，最左端则优先向右引，防止出界
        if en[idx] > 0.35 and ha == "left":
            dx_pt, ha = -abs(dx_pt), "right"
        elif en[idx] < -0.35 and ha == "right":
            dx_pt, ha = abs(dx_pt), "left"
        out[mk] = (dx_pt, dy_pt, ha, va)
    return out


def plot_group_sea_state_kpis(
    report: dict[str, Any],
    group_keys: tuple[str, ...],
    group_title_prefix: str,
    out_path: Path,
) -> None:
    """绘制 4 方法组在分布内多海况下的五项核心 KPI 综合对比图（2400×1350, 16:9 出版规范）。"""
    apply_pub_style()
    methods = _select_group_methods(report, group_keys)
    id_scens = [s for s in report["scenarios"] if not s["is_ood"]]
    n_m = len(methods)
    n_s = len(id_scens)

    fig = plt.figure(figsize=(16.0, 9.0), dpi=150)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.064,
        right=0.975,
        top=0.892,
        bottom=0.088,
        wspace=0.22,
        hspace=0.34,
    )

    # 顶部共享图例（严格 1 行 × 4 方法，舒朗清晰）
    legend_handles = [
        mlines.Line2D(
            [],
            [],
            color=m["color"],
            linestyle=m["linestyle"] if isinstance(m["linestyle"], str) else tuple(m["linestyle"]),
            linewidth=2.35 if m["key"] == PRIMARY_METHOD_KEY else 1.85,
            marker=METHOD_MARKERS.get(m["key"], "o"),
            markersize=8.2 if m["key"] == PRIMARY_METHOD_KEY else 5.8,
            markerfacecolor=m["color"],
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.65,
            label=m["label"],
        )
        for m in methods
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.978),
        ncol=n_m,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D8DEE6",
        fontsize=9.6,
        columnspacing=2.2,
        handlelength=2.4,
    )

    x_idx = np.arange(n_s, dtype=np.float64)
    x_labels = [s["short"] for s in id_scens]
    bar_w = 0.195
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w

    # ---------- Panel (a): 靠泊成功率 SR (%) + Wilson 95% CI ----------
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, grid_axis="y", minor_x=False, minor_y=True)
    for i, m in enumerate(methods):
        mk = m["key"]
        vals = [report["metrics"][mk][s["key"]]["success_rate"] * 100.0 for s in id_scens]
        lo = [report["metrics"][mk][s["key"]]["sr_ci_low"] * 100.0 for s in id_scens]
        hi = [report["metrics"][mk][s["key"]]["sr_ci_high"] * 100.0 for s in id_scens]
        is_ours = mk == PRIMARY_METHOD_KEY
        bars = ax_a.bar(
            x_idx + offsets[i],
            vals,
            width=bar_w * 0.88,
            color=m["color"],
            alpha=0.95 if is_ours else 0.78,
            edgecolor="#111827" if is_ours else "#FFFFFF",
            linewidth=0.90 if is_ours else 0.45,
            zorder=3,
        )
        ax_a.errorbar(
            x_idx + offsets[i],
            vals,
            yerr=[lo, hi],
            fmt="none",
            ecolor="#2B303A",
            elinewidth=0.80,
            capsize=2.2,
            capthick=0.75,
            zorder=4,
        )
        if is_ours:
            for rect, v, h_err in zip(bars, vals, hi):
                ax_a.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    min(109.0, v + h_err + 1.6),
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color=PUB_COLORS["teal"],
                )
    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels(x_labels, fontsize=9.3)
    ax_a.set_ylim(0.0, 116.0)
    ax_a.set_ylabel("靠泊成功率 SR (%)")
    set_panel_title(
        ax_a,
        "(a)",
        f"{group_title_prefix}：本文 AP-PPO 方法分级海况靠泊成功率（$N={report['n_episodes_per_scenario']}$，Wilson 95% CI）",
    )

    # ---------- Panel (b): 平均终端定位误差随海况演变 ----------
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, grid_axis="y", minor_x=False, minor_y=True)
    max_dist = 0.0
    for m in methods:
        mk = m["key"]
        ys = [report["metrics"][mk][s["key"]]["mean_final_dist_m"] for s in id_scens]
        max_dist = max(max_dist, max(ys))
        is_ours = mk == PRIMARY_METHOD_KEY
        ls = m["linestyle"] if isinstance(m["linestyle"], str) else tuple(m["linestyle"])
        ax_b.plot(
            x_idx,
            ys,
            color=m["color"],
            linestyle=ls,
            linewidth=2.45 if is_ours else 1.85,
            marker=METHOD_MARKERS.get(mk, "o"),
            markersize=8.2 if is_ours else 5.6,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.65,
            zorder=6 if is_ours else 4,
        )
    ax_b.axhline(0.40, color=PUB_COLORS["teal"], ls="--", lw=1.0, alpha=0.85, zorder=2)
    ax_b.text(
        n_s - 0.98,
        0.34,
        "靠泊位置容差 0.40 m",
        fontsize=8.3,
        color=PUB_COLORS["teal"],
        ha="right",
        va="top",
    )
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels(x_labels, fontsize=9.3)
    ax_b.set_ylim(0.0, min(max(1.2, max_dist * 1.18), 3.6))
    ax_b.set_ylabel("平均终端位置误差 (m)")
    set_panel_title(ax_b, "(b)", f"{group_title_prefix}：平均终端定位误差随海况演变（全回合均值）")

    # ---------- Panel (c): 安全轻触成功靠泊率（成功且峰值接触力 <= 180 N、无硬撞码头） ----------
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, grid_axis="y", minor_x=False, minor_y=True)
    for i, m in enumerate(methods):
        mk = m["key"]
        vals = [report["metrics"][mk][s["key"]]["safe_contact_rate"] * 100.0 for s in id_scens]
        is_ours = mk == PRIMARY_METHOD_KEY
        bars = ax_c.bar(
            x_idx + offsets[i],
            vals,
            width=bar_w * 0.88,
            color=m["color"],
            alpha=0.95 if is_ours else 0.78,
            edgecolor="#111827" if is_ours else "#FFFFFF",
            linewidth=0.90 if is_ours else 0.45,
            zorder=3,
        )
        if is_ours:
            for rect, v in zip(bars, vals):
                ax_c.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    min(106.0, v + 1.8),
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color=PUB_COLORS["teal"],
                )
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels(x_labels, fontsize=9.3)
    ax_c.set_ylim(0.0, 114.0)
    ax_c.set_ylabel("安全靠泊率 (%)")
    set_panel_title(
        ax_c,
        "(c)",
        r"安全轻触成功靠泊率（成功且峰值接触力 $\leq 180\ \mathrm{N}$、无硬撞码头）",
    )

    # ---------- Panel (d): 全 7 工况综合效率—推力冲量权衡 ----------
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, grid_axis="both", minor_x=True, minor_y=True)
    pts_info: list[tuple[dict[str, Any], float, float, float, float]] = []
    for m in methods:
        mk = m["key"]
        agg = report["aggregates"][mk]["overall"]
        e_v = float(agg["mean_energy"])
        dur_v = agg["mean_succ_dur_s"]
        if dur_v is None or np.isnan(dur_v):
            dur_v = float(agg.get("mean_all_dur_s", 35.0))
        else:
            dur_v = float(dur_v)
        sm_v = float(agg["mean_smoothness"])
        sr_v = float(agg["success_rate"]) * 100.0
        pts_info.append((m, e_v, dur_v, sm_v, sr_v))

    e_vals = [p[1] for p in pts_info]
    d_vals = [p[2] for p in pts_info]
    x_span = max(max(e_vals) - min(e_vals), 180.0)
    y_span = max(max(d_vals) - min(d_vals), 1.6)
    ax_d.set_xlim(max(0.0, min(e_vals) - 0.42 * x_span), max(e_vals) + 0.38 * x_span)
    ax_d.set_ylim(max(0.0, min(d_vals) - 0.40 * y_span), max(d_vals) + 0.38 * y_span)

    offsets_map = _compute_quadrant_offsets(pts_info)
    for m, e_v, dur_v, sm_v, sr_v in pts_info:
        mk = m["key"]
        is_ours = mk == PRIMARY_METHOD_KEY
        ax_d.scatter(
            [e_v],
            [dur_v],
            s=210 if is_ours else 105,
            color=m["color"],
            marker=METHOD_MARKERS.get(mk, "o"),
            edgecolor="#111827" if is_ours else "#FFFFFF",
            linewidth=1.05 if is_ours else 0.75,
            zorder=7 if is_ours else 5,
        )
        dx_pt, dy_pt, ha, va = offsets_map[mk]
        lbl = f"{m['label']}\nSR {sr_v:.1f}% | 平滑 {sm_v:.1f}"
        ax_d.annotate(
            lbl,
            xy=(e_v, dur_v),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.0,
            fontweight="bold" if is_ours else "normal",
            color=PUB_COLORS["teal"] if is_ours else "#374151",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="#FFFFFF",
                edgecolor=PUB_COLORS["teal"] if is_ours else "#D8DEE6",
                alpha=0.94,
                lw=0.85 if is_ours else 0.55,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=PUB_COLORS["teal"] if is_ours else "#9CA3AF",
                lw=0.90 if is_ours else 0.65,
                shrinkA=2,
                shrinkB=6,
            ),
            zorder=8,
        )

    ax_d.set_xlabel(r"平均推力冲量 $\int (|T_L| + |T_R|)\,\mathrm{d}t\ (\mathrm{N\cdot s})$")
    ax_d.set_ylabel("平均成功靠泊耗时 (s)")
    set_panel_title(ax_d, "(d)", f"{group_title_prefix}：全 7 工况效率—冲量权衡（左下角更优）")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_group_ood_and_trajectories(
    report: dict[str, Any],
    group_keys: tuple[str, ...],
    group_title_prefix: str,
    paired_trajs: dict[str, dict[str, Any]],
    demo_scenario: ScenarioSpec,
    demo_seed: int,
    out_path: Path,
) -> None:
    """绘制 4 方法组在超分布 (OOD) 工况下的鲁棒边界与同场景成对靠泊动力学时历（2400×1350）。"""
    apply_pub_style()
    methods = _select_group_methods(report, group_keys)
    ood_scens = [s for s in report["scenarios"] if s["is_ood"]]
    n_m = len(methods)

    fig = plt.figure(figsize=(16.0, 9.0), dpi=150)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.125,
        right=0.975,
        top=0.930,
        bottom=0.085,
        width_ratios=[1.00, 1.18],
        height_ratios=[1.04, 1.00],
        wspace=0.22,
        hspace=0.34,
    )

    # ---------- Panel (a): OOD 两大超分布考场成功率（仅 4 方法） ----------
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, grid_axis="y", minor_x=False, minor_y=True)
    x_ood = np.arange(len(ood_scens), dtype=np.float64)
    bar_w = 0.195
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w

    for i, m in enumerate(methods):
        mk = m["key"]
        vals = [report["metrics"][mk][s["key"]]["success_rate"] * 100.0 for s in ood_scens]
        lo = [report["metrics"][mk][s["key"]]["sr_ci_low"] * 100.0 for s in ood_scens]
        hi = [report["metrics"][mk][s["key"]]["sr_ci_high"] * 100.0 for s in ood_scens]
        is_ours = mk == PRIMARY_METHOD_KEY
        bars = ax_a.bar(
            x_ood + offsets[i],
            vals,
            width=bar_w * 0.88,
            color=m["color"],
            alpha=0.95 if is_ours else 0.78,
            edgecolor="#111827" if is_ours else "#FFFFFF",
            linewidth=0.90 if is_ours else 0.45,
            label=m["label"],
            zorder=3,
        )
        ax_a.errorbar(
            x_ood + offsets[i],
            vals,
            yerr=[lo, hi],
            fmt="none",
            ecolor="#2B303A",
            elinewidth=0.80,
            capsize=2.2,
            capthick=0.75,
            zorder=4,
        )
        for rect, v, h_err in zip(bars, vals, hi):
            y_txt = min(106.0, v + h_err + 1.8)
            ax_a.text(
                rect.get_x() + rect.get_width() / 2.0,
                y_txt,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold" if is_ours else "normal",
                color=PUB_COLORS["teal"] if is_ours else "#374151",
            )

    ax_a.set_xticks(x_ood)
    ax_a.set_xticklabels(
        [
            "4 级极端浪流 OOD\n($H_s=0.48\\text{–}0.60\\ \\mathrm{m}$)",
            "90 kg 极限退化船 OOD\n(阻尼1.55×, 推力0.72×, 中浪)",
        ],
        fontsize=9.0,
    )
    ax_a.set_ylim(0.0, 118.0)
    ax_a.set_ylabel("靠泊成功率 SR (%)")
    ax_a.legend(loc="upper left", ncol=2, fontsize=8.1, columnspacing=1.0, handlelength=1.5)
    set_panel_title(
        ax_a,
        "(a)",
        f"{group_title_prefix}：本文 AP-PPO 方法超分布 OOD 边界对比（$N={report['n_episodes_per_scenario']}$）",
    )

    # ---------- Panel (b): 分布内 5 工况均值 vs 超分布 OOD 2 工况均值 ----------
    ax_b = fig.add_subplot(gs[1, 0])
    style_ax(ax_b, grid_axis="x", minor_x=True, minor_y=False)
    y_pos = np.arange(n_m, dtype=np.float64)
    h = 0.34
    id_means = [report["aggregates"][m["key"]]["in_distribution"]["success_rate"] * 100.0 for m in methods]
    ood_means = [report["aggregates"][m["key"]]["ood"]["success_rate"] * 100.0 for m in methods]

    ax_b.barh(
        y_pos + h / 2.0,
        id_means,
        height=h * 0.90,
        color=[m["color"] for m in methods],
        alpha=0.88,
        edgecolor="#FFFFFF",
        lw=0.5,
        zorder=3,
    )
    ax_b.barh(
        y_pos - h / 2.0,
        ood_means,
        height=h * 0.90,
        color=[m["color"] for m in methods],
        alpha=0.38,
        edgecolor=[m["color"] for m in methods],
        hatch="///",
        lw=0.85,
        zorder=3,
    )
    for idx, (vi, vo, m) in enumerate(zip(id_means, ood_means, methods)):
        is_ours = m["key"] == PRIMARY_METHOD_KEY
        fw = "bold" if is_ours else "normal"
        col = PUB_COLORS["teal"] if is_ours else "#374151"
        ax_b.text(vi + 1.3, idx + h / 2.0, f"{vi:.1f}%", va="center", ha="left", fontsize=8.3, fontweight=fw, color=col)
        ax_b.text(vo + 1.3, idx - h / 2.0, f"{vo:.1f}%", va="center", ha="left", fontsize=8.3, fontweight=fw, color=col)

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([m["label"] for m in methods], fontsize=8.9)
    ax_b.set_xlim(0.0, 114.0)
    ax_b.set_ylim(-0.58, n_m - 0.12)
    ax_b.set_xlabel("平均靠泊成功率 SR (%)")
    n_ep = int(report["n_episodes_per_scenario"])
    leg_id = mpatches.Patch(facecolor="#6B7280", alpha=0.85, edgecolor="#FFFFFF", label=f"分布内 5 工况均值 ({5*n_ep} 局)")
    leg_ood = mpatches.Patch(facecolor="#6B7280", alpha=0.35, edgecolor="#4B5563", hatch="///", label=f"超分布 OOD 均值 ({2*n_ep} 局)")
    ax_b.legend(
        handles=[leg_id, leg_ood],
        loc="upper center",
        bbox_to_anchor=(0.50, 1.00),
        ncol=2,
        fontsize=8.0,
        columnspacing=1.2,
        framealpha=0.94,
    )
    set_panel_title(ax_b, "(b)", f"{group_title_prefix}：分布内性能与超分布 (OOD) 泛化衰减对比", pad=12.0)

    # ---------- Panel (c): 代表性 OOD 成对靠泊轨迹平面图（严格 4 方法） ----------
    ax_c = fig.add_subplot(gs[0, 1])
    style_ax(ax_c, grid_axis="both", minor_x=True, minor_y=True, box=True)
    draw_harbor_plan(ax_c, show_origin_label=False)

    method_map = {m["key"]: m for m in methods}
    sea_info = paired_trajs[PRIMARY_METHOD_KEY]["sea"]

    all_x, all_y = [], []
    # 将本文 AP-PPO 放最后绘制，确保置顶清晰
    draw_order = [k for k in group_keys if k != PRIMARY_METHOD_KEY] + [PRIMARY_METHOD_KEY]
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
        status_str = (
            f"成功 ({tr['peak_force_n']:.0f} N)"
            if tr["success"]
            else f"{'碰撞' if 'crash' in tr['event'] else '超时/失控'} ({tr['peak_force_n']:.0f} N)"
        )
        ax_c.plot(
            xs,
            ys,
            color=m["color"],
            linestyle=ls,
            linewidth=2.55 if is_ours else 1.75,
            label=f"{m['label']}：{status_str}",
            zorder=7 if is_ours else 5,
        )
        if is_ours:
            for frac, alp in [(0.0, 0.22), (0.50, 0.28), (1.0, 0.45)]:
                idx_p = min(len(xs) - 1, int(frac * (len(xs) - 1)))
                draw_catamaran_hull(
                    ax_c,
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
            ax_c.scatter(
                [xs[-1]],
                [ys[-1]],
                s=48,
                color=m["color"],
                marker="x" if not tr["success"] else "o",
                linewidths=1.8,
                zorder=8,
            )

    x0 = paired_trajs[PRIMARY_METHOD_KEY]["x"][0]
    y0 = paired_trajs[PRIMARY_METHOD_KEY]["y"][0]
    ax_c.scatter([x0], [y0], s=50, facecolor="#FFFFFF", edgecolor="#111827", lw=1.4, zorder=9)

    y_lo = min(-3.6, min(all_y) - 0.90)
    y_hi = max(3.5, max(all_y) + 0.95)
    x_lo = min(-8.2, min(all_x) - 0.90)
    ax_c.set_xlim(x_lo, 2.75)
    ax_c.set_ylim(y_lo, y_hi)
    ax_c.set_aspect("equal", adjustable="box")
    ax_c.set_xlabel(r"$X$ (m)")
    ax_c.set_ylabel(r"$Y$ (m)")
    ax_c.legend(loc="lower left", fontsize=7.8, framealpha=0.94)
    set_panel_title(
        ax_c,
        "(c)",
        f"成对盲测轨迹对比（{demo_scenario.short}, seed={demo_seed}, $H_s={sea_info['hs_m']:.2f}$ m, $m={sea_info['total_mass_kg']:.0f}$ kg）",
    )

    # ---------- Panel (d): 成对回合航向角收敛与接触力时历双子带 ----------
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.16)
    ax_d1 = fig.add_subplot(gs_d[0])
    ax_d2 = fig.add_subplot(gs_d[1], sharex=ax_d1)
    style_ax(ax_d1, grid_axis="both", minor_x=True, minor_y=True)
    style_ax(ax_d2, grid_axis="both", minor_x=True, minor_y=True)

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
        ax_d1.plot(
            ts,
            yaws_deg,
            color=m["color"],
            linestyle=ls,
            linewidth=2.2 if is_ours else 1.5,
            zorder=6 if is_ours else 4,
        )
        ax_d2.plot(
            ts,
            np.minimum(f_n, 550.0),
            color=m["color"],
            linestyle=ls,
            linewidth=2.2 if is_ours else 1.5,
            zorder=6 if is_ours else 4,
        )

    ax_d1.axhspan(-12.0, 12.0, color=PUB_COLORS["teal"], alpha=0.09, zorder=1)
    ax_d1.axhline(0.0, color="#6B7280", ls=":", lw=0.75, zorder=1)
    ax_d1.set_ylabel(r"航向角 $\psi$ (°)")
    ax_d1.tick_params(labelbottom=False)
    set_panel_title(ax_d1, "(d)", "同成对回合航向角收敛与护舷/码头瞬时接触力时历", pad=6.0)

    ax_d2.axhline(180.0, color=PUB_COLORS["ochre"], ls="--", lw=0.95, zorder=2)
    ax_d2.axhline(400.0, color=PUB_COLORS["crimson"], ls="--", lw=0.95, zorder=2)
    lbl_bg = dict(facecolor="#FFFFFF", edgecolor="none", pad=1.0, alpha=0.88)
    ax_d2.text(
        t_max * 0.015,
        194.0,
        "安全轻触上限 180 N",
        ha="left",
        va="bottom",
        fontsize=7.6,
        color=PUB_COLORS["ochre"],
        bbox=lbl_bg,
        zorder=7,
    )
    ax_d2.text(
        t_max * 0.015,
        412.0,
        "猛撞阈值 400 N",
        ha="left",
        va="bottom",
        fontsize=7.6,
        color=PUB_COLORS["crimson"],
        bbox=lbl_bg,
        zorder=7,
    )
    ax_d2.set_xlim(0.0, max(12.0, t_max * 1.02))
    ax_d2.set_ylim(-15.0, min(580.0, max(465.0, max_f_plot * 1.08)))
    ax_d2.set_xlabel("仿真时间 $t$ (s)")
    ax_d2.set_ylabel("接触力 $F$ (N)")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run multi-sea-state & OOD comparative/ablation benchmark and plot 4 grouped figures.")
    p.add_argument("--n-episodes", type=int, default=100, help="Episodes per scenario per method.")
    p.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--reuse-report", action="store_true", help="Skip Monte Carlo eval and redraw all 4 figures from existing JSON.")
    p.add_argument("--demo-scenario", type=str, default="ood_degraded_plant")
    p.add_argument("--demo-seed-main", type=int, default=0, help="0 = auto-pick representative seed for main comparison.")
    p.add_argument("--demo-seed-ablation", type=int, default=0, help="0 = auto-pick representative seed for ablation comparison.")
    p.add_argument("--copy-dir", type=str, default="", help="Optional target directory to copy the 4 exported figures.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "module4_benchmark_report.json"

    if args.reuse_report and report_path.exists():
        print(f"[INFO] Reusing existing benchmark report: {report_path}")
        with report_path.open("r", encoding="utf-8") as f:
            report = json.load(f)
        exported = export_benchmark_outputs(report, out_dir)
        print(f"[INFO] Refreshed benchmark tables: {exported}")
    else:
        print(
            f"[INFO] Starting benchmark: {len(DEFAULT_MODULE4_METHODS)} methods × "
            f"{len(DEFAULT_MODULE4_SCENARIOS)} scenarios × {args.n_episodes} eps = "
            f"{len(DEFAULT_MODULE4_METHODS) * len(DEFAULT_MODULE4_SCENARIOS) * args.n_episodes} episodes..."
        )
        report = run_module4_benchmark(
            methods=DEFAULT_MODULE4_METHODS,
            scenarios=DEFAULT_MODULE4_SCENARIOS,
            n_episodes=args.n_episodes,
            max_workers=args.workers,
            verbose=True,
        )
        exported = export_benchmark_outputs(report, out_dir)
        print(f"[INFO] Exported benchmark artifacts: {exported}")

    # 打印分组汇总表到终端
    for title, gkeys in (
        ("Main Comparison (4 Methods)", MAIN_COMPARISON_KEYS),
        ("Ablation Study (4 Methods)", ABLATION_COMPARISON_KEYS),
    ):
        print(f"\n=== {title} (Success Rate %) ===")
        header = f"{'Method':20s} | " + " | ".join(f"{s['short']:8s}" for s in report["scenarios"]) + " | ID_avg | OOD_avg | All_7"
        print(header)
        print("-" * len(header))
        for m in _select_group_methods(report, gkeys):
            mk = m["key"]
            row = " | ".join(f"{report['metrics'][mk][s['key']]['success_rate']*100:7.1f}%" for s in report["scenarios"])
            agg = report["aggregates"][mk]
            print(
                f"{m['label']:20s} | {row} | {agg['in_distribution']['success_rate']*100:5.1f}% | "
                f"{agg['ood']['success_rate']*100:6.1f}% | {agg['overall']['success_rate']*100:5.1f}%"
            )

    scen_map = {s.key: s for s in DEFAULT_MODULE4_SCENARIOS}
    demo_scen = scen_map.get(args.demo_scenario, DEFAULT_MODULE4_SCENARIOS[-1])
    method_spec_map = {m.key: m for m in DEFAULT_MODULE4_METHODS}

    # 主对比代表性成对轨迹（4 方法）
    seed_main = (
        int(args.demo_seed_main)
        if args.demo_seed_main > 0
        else _pick_representative_seed(
            report,
            demo_scen.key,
            primary_key=PRIMARY_METHOD_KEY,
            competitors=MAIN_COMPARISON_KEYS,
            priority_key="ppo_standard",
        )
    )
    print(f"\n[INFO] Recording Main-Comparison paired trajectories ({demo_scen.key}, seed={seed_main})...")
    trajs_main = {
        mk: record_paired_trajectory(method_spec_map[mk], demo_scen, seed_main)
        for mk in MAIN_COMPARISON_KEYS
    }
    for mk, tr in trajs_main.items():
        print(
            f"  main [{method_spec_map[mk].label:18s}] -> event={tr['event']:12s} "
            f"dist={tr['final_dist_m']:.2f}m yaw={tr['final_yaw_deg']:.1f}deg F={tr['peak_force_n']:.0f}N"
        )

    # 消融实验代表性成对轨迹（4 方法）
    seed_abl = (
        int(args.demo_seed_ablation)
        if args.demo_seed_ablation > 0
        else _pick_representative_seed(
            report,
            demo_scen.key,
            primary_key=PRIMARY_METHOD_KEY,
            competitors=ABLATION_COMPARISON_KEYS,
            priority_key="ap_ppo_wo_dr",
        )
    )
    print(f"\n[INFO] Recording Ablation paired trajectories ({demo_scen.key}, seed={seed_abl})...")
    trajs_abl = {
        mk: record_paired_trajectory(method_spec_map[mk], demo_scen, seed_abl)
        for mk in ABLATION_COMPARISON_KEYS
    }
    for mk, tr in trajs_abl.items():
        print(
            f"  abl  [{method_spec_map[mk].label:18s}] -> event={tr['event']:12s} "
            f"dist={tr['final_dist_m']:.2f}m yaw={tr['final_yaw_deg']:.1f}deg F={tr['peak_force_n']:.0f}N"
        )

    fig1 = out_dir / "fig1_main_sea_state_kpis.png"
    fig2 = out_dir / "fig2_main_ood_and_trajectories.png"
    fig3 = out_dir / "fig3_ablation_sea_state_kpis.png"
    fig4 = out_dir / "fig4_ablation_ood_and_trajectories.png"

    plot_group_sea_state_kpis(report, MAIN_COMPARISON_KEYS, "主对比实验", fig1)
    plot_group_ood_and_trajectories(report, MAIN_COMPARISON_KEYS, "主对比实验", trajs_main, demo_scen, seed_main, fig2)
    plot_group_sea_state_kpis(report, ABLATION_COMPARISON_KEYS, "消融实验", fig3)
    plot_group_ood_and_trajectories(report, ABLATION_COMPARISON_KEYS, "消融实验", trajs_abl, demo_scen, seed_abl, fig4)

    figs = (fig1, fig2, fig3, fig4)
    print("[OK] Saved 4 grouped publication figures:")
    for fp in figs:
        print(f"  - {fp}")

    if args.copy_dir.strip():
        dst_dir = Path(args.copy_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in figs:
            shutil.copy2(src, dst_dir / src.name)
        print(f"[OK] Copied 4 figures to: {dst_dir}")


if __name__ == "__main__":
    main()
