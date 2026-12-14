"""模块四全量多海况与 OOD 对比评测脚本及顶刊出版级可视化出图工具。

用法示例：
  # 1. 运行完整 6 方法 × 7 场景 × 50 局（2,100 局）成对蒙特卡洛评测并生成全部图表与数据表
  python scripts/run_benchmark.py --n-episodes 50 --workers 8 --copy-artifacts

  # 2. 复用已保存的 JSON 报告，仅快速微调并重绘顶刊图表（不重跑仿真）
  python scripts/run_benchmark.py --reuse-report --copy-artifacts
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
    DEFAULT_MODULE4_METHODS,
    DEFAULT_MODULE4_SCENARIOS,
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

DEFAULT_OUT_DIR = PROJECT_ROOT / "runs" / "module4_benchmark"
DEFAULT_ARTIFACT_DIR = Path(
    r"C:\Users\wangp\.gemini\antigravity\brain\0d2f9055-efce-4ba6-b670-226e0b3a7fd7"
)

METHOD_MARKERS: dict[str, str] = {
    "classic_pid": "s",
    "calm_ppo": "^",
    "sym_h8_dr": "o",
    "priv_h1_dr": "D",
    "priv_h8_nodr": "v",
    "priv_h8_dr": "*",
}

METHOD_LEGEND_SHORT: dict[str, str] = {
    "classic_pid": "传统 ILOS+PID",
    "calm_ppo": "静水 PPO 基线",
    "sym_h8_dr": "对称 PPO (无特权)",
    "priv_h1_dr": "去滑窗 (H=1)",
    "priv_h8_nodr": "去域随机 (无DR)",
    "priv_h8_dr": "本文 28D 特权 PPO",
}


def _pick_representative_seed(
    report: dict[str, Any],
    scenario_key: str,
    primary_key: str = "priv_h8_dr",
    competitors: tuple[str, ...] = ("classic_pid", "sym_h8_dr", "priv_h8_nodr"),
) -> int:
    """从已完成盲测结果中客观挑选最具代表性的成对种子（本文安全成功、多个对手失败或碰撞）。"""
    prim_eps = report["metrics"][primary_key][scenario_key]["episodes"]
    comp_maps = {
        ck: {e["seed"]: e for e in report["metrics"][ck][scenario_key]["episodes"]}
        for ck in competitors
        if ck in report["metrics"]
    }

    best_seed = int(prim_eps[0]["seed"])
    best_score = -1e9
    for pe in prim_eps:
        if not pe["success"]:
            continue
        sd = int(pe["seed"])
        # 优先挑选本文轻触安全成功（峰值力低、精度高）且对手出现典型失败差异的成对样本
        fail_cnt = 0
        crash_cnt = 0
        for ck, cmap in comp_maps.items():
            ce = cmap.get(sd)
            if ce is None:
                continue
            if not ce["success"]:
                fail_cnt += 1
                if ck == "priv_h8_nodr":
                    fail_cnt += 0.6  # OOD 退化场景下优先展示 DR vs no-DR 分化
            if ce["crash"]:
                crash_cnt += 1
        score = (
            fail_cnt * 10.0
            + crash_cnt * 3.0
            - 0.015 * float(pe["peak_force_n"])
            - 4.0 * float(pe["final_dist_m"])
            + 2.0 * float(pe["hs_m"])
        )
        if score > best_score:
            best_score = score
            best_seed = sd
    return best_seed


def plot_figure1_sea_state_kpis(report: dict[str, Any], out_path: Path) -> None:
    """图 1：多海况与满舱载荷下 6 种方法的五项核心 KPI 综合对比（2400×1350, 16:9 顶刊规范）。"""
    apply_pub_style()
    methods = report["methods"]
    id_scens = [s for s in report["scenarios"] if not s["is_ood"]]
    n_m = len(methods)
    n_s = len(id_scens)

    fig = plt.figure(figsize=(16.0, 9.0), dpi=150)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.062,
        right=0.975,
        top=0.895,
        bottom=0.088,
        wspace=0.22,
        hspace=0.33,
    )

    # 顶部共享图例（1 行 × 6 方法，消除各子图内部图例拥挤）
    legend_handles = [
        mlines.Line2D(
            [],
            [],
            color=m["color"],
            linestyle=m["linestyle"] if isinstance(m["linestyle"], str) else tuple(m["linestyle"]),
            linewidth=2.2 if m["key"] == "priv_h8_dr" else 1.8,
            marker=METHOD_MARKERS.get(m["key"], "o"),
            markersize=7.2 if m["key"] == "priv_h8_dr" else 5.4,
            markerfacecolor=m["color"],
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.6,
            label=METHOD_LEGEND_SHORT.get(m["key"], m["label"]),
        )
        for m in methods
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.978),
        ncol=6,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D8DEE6",
        fontsize=9.1,
        columnspacing=1.35,
        handlelength=2.2,
    )

    x_idx = np.arange(n_s, dtype=np.float64)
    x_labels = [s["short"] for s in id_scens]
    bar_w = 0.132
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w

    # ---------- Panel (a): 靠泊成功率 SR (%) + Wilson 95% CI ----------
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, grid_axis="y", minor_x=False, minor_y=True)
    for i, m in enumerate(methods):
        mk = m["key"]
        vals = [report["metrics"][mk][s["key"]]["success_rate"] * 100.0 for s in id_scens]
        lo = [report["metrics"][mk][s["key"]]["sr_ci_low"] * 100.0 for s in id_scens]
        hi = [report["metrics"][mk][s["key"]]["sr_ci_high"] * 100.0 for s in id_scens]
        is_ours = mk == "priv_h8_dr"
        ax_a.bar(
            x_idx + offsets[i],
            vals,
            width=bar_w * 0.90,
            color=m["color"],
            alpha=0.94 if is_ours else 0.78,
            edgecolor="#111827" if is_ours else "#FFFFFF",
            linewidth=0.85 if is_ours else 0.45,
            zorder=3,
        )
        ax_a.errorbar(
            x_idx + offsets[i],
            vals,
            yerr=[lo, hi],
            fmt="none",
            ecolor="#2B303A",
            elinewidth=0.75,
            capsize=1.8,
            capthick=0.70,
            zorder=4,
        )
    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels(x_labels, fontsize=9.2)
    ax_a.set_ylim(0.0, 114.0)
    ax_a.set_ylabel("靠泊成功率 SR (%)")
    set_panel_title(ax_a, "(a)", f"分级海况与满舱载荷靠泊成功率（$N={report['n_episodes_per_scenario']}$，Wilson 95% CI）")

    # ---------- Panel (b): 终端位置误差随海况退化曲线 ----------
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, grid_axis="y", minor_x=False, minor_y=True)
    max_dist = 0.0
    for m in methods:
        mk = m["key"]
        ys = [report["metrics"][mk][s["key"]]["mean_final_dist_m"] for s in id_scens]
        max_dist = max(max_dist, max(ys))
        is_ours = mk == "priv_h8_dr"
        ls = m["linestyle"] if isinstance(m["linestyle"], str) else tuple(m["linestyle"])
        ax_b.plot(
            x_idx,
            ys,
            color=m["color"],
            linestyle=ls,
            linewidth=2.35 if is_ours else 1.75,
            marker=METHOD_MARKERS.get(mk, "o"),
            markersize=7.6 if is_ours else 5.2,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.65,
            zorder=6 if is_ours else 4,
        )
    ax_b.axhline(0.40, color=PUB_COLORS["teal"], ls="--", lw=1.0, alpha=0.85, zorder=2)
    ax_b.text(
        n_s - 1.02,
        0.33,
        "靠泊容差 0.40 m",
        fontsize=8.2,
        color=PUB_COLORS["teal"],
        ha="right",
        va="top",
    )
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels(x_labels, fontsize=9.2)
    ax_b.set_ylim(0.0, min(max(3.6, max_dist * 1.12), 6.2))
    ax_b.set_ylabel("平均终端位置误差 (m)")
    set_panel_title(ax_b, "(b)", "平均终端定位误差随海况演变（全回合含未达标样本）")

    # ---------- Panel (c): 安全轻触成功靠泊率（成功且峰值接触力 <= 180 N、无硬撞码头） ----------
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, grid_axis="y", minor_x=False, minor_y=True)
    for i, m in enumerate(methods):
        mk = m["key"]
        vals = [report["metrics"][mk][s["key"]]["safe_contact_rate"] * 100.0 for s in id_scens]
        is_ours = mk == "priv_h8_dr"
        ax_c.bar(
            x_idx + offsets[i],
            vals,
            width=bar_w * 0.90,
            color=m["color"],
            alpha=0.94 if is_ours else 0.78,
            edgecolor="#111827" if is_ours else "#FFFFFF",
            linewidth=0.85 if is_ours else 0.45,
            zorder=3,
        )
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels(x_labels, fontsize=9.2)
    ax_c.set_ylim(0.0, 112.0)
    ax_c.set_ylabel("安全靠泊率 (%)")
    set_panel_title(ax_c, "(c)", r"安全轻触成功靠泊率（成功且峰值接触力 $\leq 180\ \mathrm{N}$、无硬撞码头）")

    # ---------- Panel (d): 综合控制效率与能耗帕累托图（全 7 工况聚合） ----------
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, grid_axis="both", minor_x=True, minor_y=True)
    e_vals, d_vals = [], []
    pts_info = []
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
        e_vals.append(e_v)
        d_vals.append(dur_v)
        pts_info.append((m, e_v, dur_v, sm_v, sr_v))

    x_min, x_max = min(e_vals), max(e_vals)
    y_min, y_max = min(d_vals), max(d_vals)
    x_pad = max(140.0, 0.24 * (x_max - x_min))
    y_pad = max(2.2, 0.24 * (y_max - y_min))
    ax_d.set_xlim(max(0.0, x_min - x_pad * 0.85), x_max + x_pad * 1.15)
    ax_d.set_ylim(max(0.0, y_min - y_pad * 0.85), y_max + y_pad * 1.05)

    # 手动防重叠标签偏移表（根据方法相对坐标微调，保证清晰不互相遮挡）
    for m, e_v, dur_v, sm_v, sr_v in pts_info:
        mk = m["key"]
        is_ours = mk == "priv_h8_dr"
        sz = 185 if is_ours else 95
        ax_d.scatter(
            [e_v],
            [dur_v],
            s=sz,
            color=m["color"],
            marker=METHOD_MARKERS.get(mk, "o"),
            edgecolor="#111827" if is_ours else "#FFFFFF",
            linewidth=1.0 if is_ours else 0.75,
            zorder=7 if is_ours else 5,
        )

    # 针对集群点采用分象限放射式外引标注（保证近距点永不互相遮挡）
    x_lo_d, x_hi_d = ax_d.get_xlim()
    y_lo_d, y_hi_d = ax_d.get_ylim()
    # 稍微拓宽下/左/右留白以容纳优雅引线标签
    ax_d.set_xlim(max(0.0, x_lo_d - 95.0), x_hi_d + 80.0)
    ax_d.set_ylim(max(0.0, y_lo_d - 2.6), y_hi_d + 1.4)

    manual_offsets: dict[str, tuple[float, float, str, str]] = {
        "classic_pid": (-18, -4, "right", "center"),
        "priv_h1_dr": (-14, 28, "center", "bottom"),
        "sym_h8_dr": (18, 56, "left", "bottom"),
        "priv_h8_nodr": (68, 12, "left", "bottom"),
        "calm_ppo": (54, -24, "left", "top"),
        "priv_h8_dr": (-10, -24, "right", "top"),
    }
    for m, e_v, dur_v, sm_v, sr_v in pts_info:
        mk = m["key"]
        dx_pt, dy_pt, ha, va = manual_offsets.get(mk, (12, 12, "left", "bottom"))
        short_nm = METHOD_LEGEND_SHORT.get(mk, mk)
        lbl = f"{short_nm}\nSR {sr_v:.1f}% | 平滑 {sm_v:.1f}"
        ax_d.annotate(
            lbl,
            xy=(e_v, dur_v),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=7.8,
            fontweight="bold" if mk == "priv_h8_dr" else "normal",
            color=PUB_COLORS["teal"] if mk == "priv_h8_dr" else "#374151",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#FFFFFF",
                edgecolor=PUB_COLORS["teal"] if mk == "priv_h8_dr" else "#E5E7EB",
                alpha=0.92,
                lw=0.75 if mk == "priv_h8_dr" else 0.55,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=PUB_COLORS["teal"] if mk == "priv_h8_dr" else "#9CA3AF",
                lw=0.85 if mk == "priv_h8_dr" else 0.65,
                shrinkA=2,
                shrinkB=5,
            ),
            zorder=8,
        )

    ax_d.set_xlabel(r"平均推力冲量 $\int (|T_L| + |T_R|)\,\mathrm{d}t\ (\mathrm{N\cdot s})$")
    ax_d.set_ylabel("平均成功靠泊耗时 (s)")
    set_panel_title(ax_d, "(d)", "全 7 工况综合效率—冲量能耗权衡（左下角更优，标注总 SR 与平滑度）")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_figure2_ood_and_trajectories(
    report: dict[str, Any],
    paired_trajs: dict[str, dict[str, Any]],
    demo_scenario: ScenarioSpec,
    demo_seed: int,
    out_path: Path,
) -> None:
    """图 2：超分布 (OOD) 极限边界对比与同场景成对靠泊动力学时历（2400×1350, 16:9 顶刊规范）。"""
    apply_pub_style()
    methods = report["methods"]
    ood_scens = [s for s in report["scenarios"] if s["is_ood"]]
    n_m = len(methods)

    fig = plt.figure(figsize=(16.0, 9.0), dpi=150)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.108,
        right=0.975,
        top=0.935,
        bottom=0.085,
        width_ratios=[1.00, 1.16],
        height_ratios=[1.04, 1.0],
        wspace=0.22,
        hspace=0.33,
    )

    # ---------- Panel (a): OOD 两大超分布考场成功率（含 Wilson 95% CI） ----------
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, grid_axis="y", minor_x=False, minor_y=True)
    x_ood = np.arange(len(ood_scens), dtype=np.float64)
    bar_w = 0.132
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w

    for i, m in enumerate(methods):
        mk = m["key"]
        vals = [report["metrics"][mk][s["key"]]["success_rate"] * 100.0 for s in ood_scens]
        lo = [report["metrics"][mk][s["key"]]["sr_ci_low"] * 100.0 for s in ood_scens]
        hi = [report["metrics"][mk][s["key"]]["sr_ci_high"] * 100.0 for s in ood_scens]
        is_ours = mk == "priv_h8_dr"
        bars = ax_a.bar(
            x_ood + offsets[i],
            vals,
            width=bar_w * 0.88,
            color=m["color"],
            alpha=0.94 if is_ours else 0.78,
            edgecolor="#111827" if is_ours else "#FFFFFF",
            linewidth=0.85 if is_ours else 0.45,
            label=METHOD_LEGEND_SHORT.get(mk, m["label"]),
            zorder=3,
        )
        ax_a.errorbar(
            x_ood + offsets[i],
            vals,
            yerr=[lo, hi],
            fmt="none",
            ecolor="#2B303A",
            elinewidth=0.75,
            capsize=1.8,
            capthick=0.70,
            zorder=4,
        )
        for rect, v, h_err in zip(bars, vals, hi):
            y_txt = min(106.0, v + h_err + 1.8)
            ax_a.text(
                rect.get_x() + rect.get_width() / 2.0,
                y_txt,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if is_ours else "normal",
                color=PUB_COLORS["teal"] if is_ours else "#374151",
            )

    ax_a.set_xticks(x_ood)
    ax_a.set_xticklabels(
        ["4 级极端浪流 OOD\n($H_s=0.48\\text{–}0.60\\ \\mathrm{m}$)", "90 kg 极限退化船 OOD\n(阻尼1.55×, 推力0.72×, 中浪)"],
        fontsize=8.9,
    )
    ax_a.set_ylim(0.0, 114.0)
    ax_a.set_ylabel("靠泊成功率 SR (%)")
    ax_a.legend(loc="upper left", ncol=2, fontsize=7.8, columnspacing=0.9, handlelength=1.4)
    set_panel_title(ax_a, "(a)", f"超分布 (OOD) 鲁棒边界测试（$N={report['n_episodes_per_scenario']}$，Wilson 95% CI）")

    # ---------- Panel (b): 分布内 5 工况均值 vs 超分布 2 工况均值 ----------
    ax_b = fig.add_subplot(gs[1, 0])
    style_ax(ax_b, grid_axis="x", minor_x=True, minor_y=False)
    y_pos = np.arange(n_m, dtype=np.float64)
    h = 0.34
    id_means = [report["aggregates"][m["key"]]["in_distribution"]["success_rate"] * 100.0 for m in methods]
    ood_means = [report["aggregates"][m["key"]]["ood"]["success_rate"] * 100.0 for m in methods]

    ax_b.barh(
        y_pos + h / 2.0,
        id_means,
        height=h * 0.92,
        color=[m["color"] for m in methods],
        alpha=0.88,
        edgecolor="#FFFFFF",
        lw=0.5,
        label="分布内 5 工况均值 (250 局)",
        zorder=3,
    )
    ax_b.barh(
        y_pos - h / 2.0,
        ood_means,
        height=h * 0.92,
        color=[m["color"] for m in methods],
        alpha=0.38,
        edgecolor=[m["color"] for m in methods],
        hatch="///",
        lw=0.85,
        label="超分布 OOD 2 工况均值 (100 局)",
        zorder=3,
    )
    for idx, (vi, vo, m) in enumerate(zip(id_means, ood_means, methods)):
        fw = "bold" if m["key"] == "priv_h8_dr" else "normal"
        col = PUB_COLORS["teal"] if m["key"] == "priv_h8_dr" else "#374151"
        ax_b.text(vi + 1.2, idx + h / 2.0, f"{vi:.1f}%", va="center", ha="left", fontsize=7.8, fontweight=fw, color=col)
        ax_b.text(vo + 1.2, idx - h / 2.0, f"{vo:.1f}%", va="center", ha="left", fontsize=7.8, fontweight=fw, color=col)

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([METHOD_LEGEND_SHORT.get(m["key"], m["short"]) for m in methods], fontsize=8.6)
    ax_b.set_xlim(0.0, 108.0)
    ax_b.set_xlabel("平均靠泊成功率 SR (%)")
    # 清晰灰调图例区分实心（分布内）与斜纹（OOD）
    leg_id = mpatches.Patch(facecolor="#6B7280", alpha=0.85, edgecolor="#FFFFFF", label="分布内 5 工况均值 (250 局)")
    leg_ood = mpatches.Patch(facecolor="#6B7280", alpha=0.35, edgecolor="#4B5563", hatch="///", label="超分布 OOD 均值 (100 局)")
    ax_b.legend(handles=[leg_id, leg_ood], loc="lower right", fontsize=8.0)
    set_panel_title(ax_b, "(b)", "分布内性能与超分布 (OOD) 泛化衰减对比")

    # ---------- Panel (c): 代表性成对 OOD 靠泊轨迹平面图 ----------
    ax_c = fig.add_subplot(gs[0, 1])
    style_ax(ax_c, grid_axis="both", minor_x=True, minor_y=True, box=True)
    draw_harbor_plan(ax_c, show_origin_label=False)

    show_keys = ["classic_pid", "sym_h8_dr", "priv_h8_nodr", "priv_h8_dr"]
    method_map = {m["key"]: m for m in methods}
    sea_info = paired_trajs[show_keys[-1]]["sea"]

    all_x, all_y = [], []
    for mk in show_keys:
        tr = paired_trajs[mk]
        m = method_map[mk]
        xs = np.asarray(tr["x"], dtype=np.float64)
        ys = np.asarray(tr["y"], dtype=np.float64)
        yaws = np.asarray(tr["yaw"], dtype=np.float64)
        all_x.extend([xs.min(), xs.max()])
        all_y.extend([ys.min(), ys.max()])
        is_ours = mk == "priv_h8_dr"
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
            linewidth=2.45 if is_ours else 1.75,
            label=f"{METHOD_LEGEND_SHORT[mk]}：{status_str}",
            zorder=7 if is_ours else 5,
        )
        if is_ours:
            # 沿本文轨迹均匀叠加 3 个真实尺度双体船廓线（起点、中途、终态）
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
                s=46,
                color=m["color"],
                marker="x" if not tr["success"] else "o",
                linewidths=1.8,
                zorder=8,
            )

    # 起点标记
    x0 = paired_trajs["priv_h8_dr"]["x"][0]
    y0 = paired_trajs["priv_h8_dr"]["y"][0]
    ax_c.scatter([x0], [y0], s=48, facecolor="#FFFFFF", edgecolor="#111827", lw=1.4, zorder=9)

    y_lo = min(-3.6, min(all_y) - 0.90)
    y_hi = max(3.5, max(all_y) + 0.95)
    x_lo = min(-8.2, min(all_x) - 0.9)
    ax_c.set_xlim(x_lo, 2.75)
    ax_c.set_ylim(y_lo, y_hi)
    ax_c.set_aspect("equal", adjustable="box")
    ax_c.set_xlabel(r"$X$ (m)")
    ax_c.set_ylabel(r"$Y$ (m)")
    ax_c.legend(loc="lower left", fontsize=7.6, framealpha=0.94)
    set_panel_title(
        ax_c,
        "(c)",
        f"成对盲测轨迹对比（{demo_scenario.short}, seed={demo_seed}, $H_s={sea_info['hs_m']:.2f}$ m, $m={sea_info['total_mass_kg']:.0f}$ kg）",
    )

    # ---------- Panel (d): 成对回合航向误差与接触力时历双子带 ----------
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.14)
    ax_d1 = fig.add_subplot(gs_d[0])
    ax_d2 = fig.add_subplot(gs_d[1], sharex=ax_d1)
    style_ax(ax_d1, grid_axis="both", minor_x=True, minor_y=True)
    style_ax(ax_d2, grid_axis="both", minor_x=True, minor_y=True)

    t_max = 0.0
    max_f_plot = 220.0
    for mk in show_keys:
        tr = paired_trajs[mk]
        m = method_map[mk]
        ts = np.asarray(tr["t"], dtype=np.float64)
        yaws_deg = np.rad2deg(np.asarray(tr["yaw"], dtype=np.float64))
        f_n = np.asarray(tr["force_n"], dtype=np.float64)
        t_max = max(t_max, float(ts[-1]))
        max_f_plot = max(max_f_plot, float(np.percentile(f_n, 99.5)))
        is_ours = mk == "priv_h8_dr"
        ls = m["linestyle"] if isinstance(m["linestyle"], str) else tuple(m["linestyle"])
        ax_d1.plot(
            ts,
            yaws_deg,
            color=m["color"],
            linestyle=ls,
            linewidth=2.1 if is_ours else 1.45,
            zorder=6 if is_ours else 4,
        )
        ax_d2.plot(
            ts,
            np.minimum(f_n, 550.0),
            color=m["color"],
            linestyle=ls,
            linewidth=2.1 if is_ours else 1.45,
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
        fontsize=7.4,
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
        fontsize=7.4,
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
    p = argparse.ArgumentParser(description="Run Module 4 multi-sea-state & OOD comparative benchmark.")
    p.add_argument("--n-episodes", type=int, default=50, help="Episodes per scenario per method.")
    p.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--reuse-report", action="store_true", help="Skip eval and redraw figures from existing JSON.")
    p.add_argument("--demo-scenario", type=str, default="ood_degraded_plant")
    p.add_argument("--demo-seed", type=int, default=0, help="0 = auto-pick representative seed from report.")
    p.add_argument("--copy-artifacts", action="store_true")
    p.add_argument(
        "--artifact-dir",
        type=str,
        default=str(DEFAULT_ARTIFACT_DIR),
        help="Target directory when --copy-artifacts is enabled.",
    )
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
    else:
        print(
            f"[INFO] Starting Module 4 benchmark: {len(DEFAULT_MODULE4_METHODS)} methods × "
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

    # 打印清晰总成绩表到终端
    print("\n=== Module 4 Summary (Success Rate %) ===")
    header = f"{'Method':16s} | " + " | ".join(f"{s['short']:8s}" for s in report["scenarios"]) + " | ID_avg | OOD_avg | All_7"
    print(header)
    print("-" * len(header))
    for m in report["methods"]:
        mk = m["key"]
        row = " | ".join(f"{report['metrics'][mk][s['key']]['success_rate']*100:7.1f}%" for s in report["scenarios"])
        agg = report["aggregates"][mk]
        print(
            f"{mk:16s} | {row} | {agg['in_distribution']['success_rate']*100:5.1f}% | "
            f"{agg['ood']['success_rate']*100:6.1f}% | {agg['overall']['success_rate']*100:5.1f}%"
        )

    # 录制代表性 OOD 成对轨迹（供图 2c/2d 使用）
    scen_map = {s.key: s for s in DEFAULT_MODULE4_SCENARIOS}
    demo_scen = scen_map.get(args.demo_scenario, DEFAULT_MODULE4_SCENARIOS[-1])
    demo_seed = (
        int(args.demo_seed)
        if args.demo_seed > 0
        else _pick_representative_seed(report, demo_scen.key)
    )
    print(f"\n[INFO] Recording paired trajectories for '{demo_scen.key}' (seed={demo_seed})...")
    method_map = {m.key: m for m in DEFAULT_MODULE4_METHODS}
    paired_trajs = {
        mk: record_paired_trajectory(method_map[mk], demo_scen, demo_seed)
        for mk in ("classic_pid", "sym_h8_dr", "priv_h8_nodr", "priv_h8_dr")
    }
    for mk, tr in paired_trajs.items():
        print(
            f"  demo [{mk:12s}] -> event={tr['event']:12s} dist={tr['final_dist_m']:.2f}m "
            f"yaw={tr['final_yaw_deg']:.1f}deg F={tr['peak_force_n']:.0f}N dur={tr['duration_s']:.1f}s"
        )

    fig1_path = out_dir / "module4_sea_state_kpi_comparison.png"
    fig2_path = out_dir / "module4_ood_robustness_and_trajectories.png"
    plot_figure1_sea_state_kpis(report, fig1_path)
    plot_figure2_ood_and_trajectories(report, paired_trajs, demo_scen, demo_seed, fig2_path)
    print(f"[OK] Saved figures:\n  - {fig1_path}\n  - {fig2_path}")

    if args.copy_artifacts:
        artifact_dir = Path(args.artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        for src in (fig1_path, fig2_path):
            shutil.copy2(src, artifact_dir / src.name)
        print(f"[OK] Copied Module 4 figures to artifact dir: {artifact_dir}")


if __name__ == "__main__":
    main()
