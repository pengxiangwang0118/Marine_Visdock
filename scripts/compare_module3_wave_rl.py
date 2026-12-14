"""模块三：28 维非对称特权 PPO、普通对称 PPO 与两组消融实验的训练对比、解耦核验及多海况盲测出图脚本。

遵循 IEEE T-RO / Ocean Engineering / Nature 顶刊绘图规范（2400×1350, 150 DPI, 纯白底）：
  1. 严格核验导出的 `best_actor.pt` 已彻底剥离 Critic 与特权维度（纯低成本传感解耦部署）；
  2. 多进程并行执行跨海况盲测（静水+DR、1 级微浪、2 级中浪、3 级大浪、80 kg 满舱强晃荡+中浪，
     每工况固定 40 个随机种子，全程开启 RTK/IMU 传感器噪声），计算含 Wilson 95% CI 的统计报告；
  3. 产出两张 16:9 顶刊高清图：
     - `module3_learning_curves_and_critic.png`: 四组训练收敛曲线 + 特权/对称 Critic 估值误差与解释方差对比；
     - `module3_wave_berthing_blind_eval.png`: 80 kg 满舱横斜中浪同起点工程海图轨迹 + 五工况 Wilson 95% CI 盲测柱图 + 高难安全精度对比。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import marine_visdock
from marine_visdock.algos import load_standalone_actor
from marine_visdock.envs import USVBerthingEnv
from marine_visdock.viz import (
    PUB_COLORS,
    add_wave_vector_inset,
    apply_pub_style,
    draw_catamaran_hull,
    draw_harbor_plan,
    set_panel_title,
    style_ax,
    style_twin_ax,
    wilson_ci,
)

OUT_DIR = marine_visdock.PROJECT_ROOT / "runs" / "archive" / "v1_calm_and_early_wave" / "module3_wave_rl_comparison"
ARTIFACT_DIR = Path(
    r"C:\Users\wangp\.gemini\antigravity\brain\0d2f9055-efce-4ba6-b670-226e0b3a7fd7"
)

MODEL_SPECS = [
    {
        "key": "priv_h8_dr",
        "label": "非对称特权 PPO (完整, 28D+8帧+DR)",
        "short": "特权 PPO\n(完整)",
        "run_dir": "runs/archive/v2_v3_aligned_270w/v3_270w_priv_h8_dr",
        "color": PUB_COLORS["teal"],
        "ls": "-",
        "lw": 2.3,
    },
    {
        "key": "sym_h8_dr",
        "label": "普通对称 PPO (无特权, 8帧+DR)",
        "short": "对称 PPO\n(无特权)",
        "run_dir": "runs/archive/v2_v3_aligned_270w/v3_270w_sym_h8_dr",
        "color": PUB_COLORS["steel"],
        "ls": "--",
        "lw": 2.0,
    },
    {
        "key": "priv_h1_dr",
        "label": "消融 1: 去滑窗 (28D+1帧+DR)",
        "short": "去滑窗\n(H=1)",
        "run_dir": "runs/archive/v2_v3_aligned_270w/v3_270w_priv_h1_dr",
        "color": PUB_COLORS["ochre"],
        "ls": "-.",
        "lw": 1.95,
    },
    {
        "key": "priv_h8_nodr",
        "label": "消融 2: 去域随机 (28D+8帧, 无DR)",
        "short": "去域随机\n(无DR)",
        "run_dir": "runs/archive/v2_v3_aligned_270w/v3_270w_priv_h8_nodr",
        "color": PUB_COLORS["plum"],
        "ls": ":",
        "lw": 2.05,
    },
]

EVAL_SCENARIOS = [
    {
        "key": "calm_dr",
        "label": "静水\n(DR+噪声)",
        "stage": "wave_moderate",
        "sea_state": "calm",
        "domain_rand": True,
        "sensor_noise": True,
        "physics_overrides": None,
    },
    {
        "key": "mild_dr",
        "label": "1 级微浪\n(DR+噪声)",
        "stage": "wave_mild",
        "sea_state": "mild",
        "domain_rand": True,
        "sensor_noise": True,
        "physics_overrides": None,
    },
    {
        "key": "moderate_dr",
        "label": "2 级中浪\n(DR+噪声)",
        "stage": "wave_moderate",
        "sea_state": "moderate",
        "domain_rand": True,
        "sensor_noise": True,
        "physics_overrides": None,
    },
    {
        "key": "rough_dr",
        "label": "3 级大浪\n(DR+噪声)",
        "stage": "wave_rough",
        "sea_state": "rough",
        "domain_rand": True,
        "sensor_noise": True,
        "physics_overrides": None,
    },
    {
        "key": "wet80_moderate",
        "label": "80 kg 满舱晃荡\n+ 2 级中浪",
        "stage": "wave_moderate",
        "sea_state": "moderate",
        "domain_rand": False,
        "sensor_noise": True,
        "physics_overrides": {
            "payload_mass": 25.0,
            "cg_x": 0.06,
            "cg_y": 0.028,
            "fse_factor": 0.80,
            "slosh_mass_ratio": 0.60,
            "linear_damping_scale": 1.18,
            "quad_damping_scale": 1.18,
            "thruster_gain": 0.92,
            "time_constant": 0.13,
        },
    },
]


def verify_decoupled_actor(actor_path: Path) -> dict[str, Any]:
    """严格检查导出的部署态权重文件是否完全脱离 Critic 与特权通道。"""
    ckpt = torch.load(actor_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("actor_state_dict", {})
    has_critic_key = any("critic" in k.lower() or "priv" in k.lower() for k in sd.keys())
    actor, meta = load_standalone_actor(actor_path, device="cpu")
    n_params = sum(p.numel() for p in actor.parameters())
    obs_dim = int(actor.obs_dim)
    history_len = int(meta.get("history_len", obs_dim // 17))
    assert not has_critic_key, f"Decoupling violation: critic/priv key found in {actor_path}"
    assert obs_dim == 17 * history_len, f"Unexpected obs_dim={obs_dim} for history_len={history_len}"
    return {
        "actor_path": str(actor_path),
        "format": str(ckpt.get("format", "unknown")),
        "obs_dim": obs_dim,
        "history_len": history_len,
        "num_parameters": int(n_params),
        "file_size_kb": round(actor_path.stat().st_size / 1024.0, 1),
        "zero_privileged_verified": True,
        "train_stage": str(meta.get("stage", "")),
        "train_step": int(meta.get("global_step", 0)),
        "train_sr": float(meta.get("success_rate", 0.0)),
    }


def _eval_worker(task: tuple[str, str, dict[str, Any], int, int]) -> tuple[str, str, dict[str, Any]]:
    """子进程评估单个 (model, scenario) 组合的 N 局固定种子盲测。"""
    model_key, actor_path_str, sc, n_episodes, base_seed = task
    actor, meta = load_standalone_actor(actor_path_str, device="cpu")
    history_len = int(meta.get("history_len", actor.obs_dim // 17))

    env = USVBerthingEnv(
        curriculum_stage=sc["stage"],
        sea_state=sc["sea_state"],
        history_len=history_len,
        domain_randomization=sc["domain_rand"],
        sensor_noise=sc["sensor_noise"],
        include_ideal_thrust_obs=False,
    )
    succ = crash = timeout = hard_dock = 0
    dists: list[float] = []
    yaws: list[float] = []
    succ_dists: list[float] = []
    succ_yaws: list[float] = []
    succ_durs: list[float] = []
    peak_forces: list[float] = []
    peak_tilts: list[float] = []
    energies: list[float] = []
    smooths: list[float] = []
    returns: list[float] = []

    try:
        for i in range(n_episodes):
            opts = (
                {"physics_overrides": sc["physics_overrides"]}
                if sc["physics_overrides"] is not None
                else None
            )
            obs, _ = env.reset(seed=base_seed + i, options=opts)
            ep_ret = 0.0
            terminated = truncated = False
            info: dict[str, Any] = {}
            while not (terminated or truncated):
                act = actor.act_deterministic(obs, device="cpu")
                obs, r, terminated, truncated, info = env.step(act)
                ep_ret += float(r)

            ev = str(info["event"])
            if bool(info["is_success"]):
                succ += 1
                succ_dists.append(float(info["dist_m"]))
                succ_yaws.append(float(info["yaw_err_deg"]))
                succ_durs.append(float(info["sim_time_s"]))
            elif ev in ("dock_crash", "fender_crash", "capsize", "out_of_bounds"):
                crash += 1
            else:
                timeout += 1

            if float(info["max_dock_force_ep_n"]) > 1.0:
                hard_dock += 1

            dists.append(float(info["dist_m"]))
            yaws.append(float(info["yaw_err_deg"]))
            peak_forces.append(
                float(max(info["max_fender_force_ep_n"], info["max_dock_force_ep_n"]))
            )
            peak_tilts.append(float(info["max_tilt_ep_deg"]))
            energies.append(float(info["energy_acc"]))
            smooths.append(float(info["smooth_acc"]))
            returns.append(ep_ret)
    finally:
        env.close()

    res = {
        "n_episodes": n_episodes,
        "success_count": succ,
        "crash_count": crash,
        "success_rate": succ / n_episodes,
        "crash_rate": crash / n_episodes,
        "timeout_rate": timeout / n_episodes,
        "hard_dock_hits": hard_dock,
        "mean_return": float(np.mean(returns)),
        "mean_final_dist_m": float(np.mean(dists)),
        "mean_final_yaw_deg": float(np.mean(yaws)),
        "mean_succ_dist_cm": float(np.mean(succ_dists) * 100.0) if succ_dists else float("nan"),
        "mean_succ_yaw_deg": float(np.mean(succ_yaws)) if succ_yaws else float("nan"),
        "mean_succ_dur_s": float(np.mean(succ_durs)) if succ_durs else float("nan"),
        "mean_peak_force_n": float(np.mean(peak_forces)),
        "p95_peak_force_n": float(np.percentile(peak_forces, 95)),
        "mean_peak_tilt_deg": float(np.mean(peak_tilts)),
        "mean_energy": float(np.mean(energies)),
        "mean_smoothness": float(np.mean(smooths)),
    }
    return model_key, sc["key"], res


def run_shared_demo_trajectories(
    root: Path, demo_seed: int = 2026, use_blind_wet80_seed: bool = False
) -> dict[str, Any]:
    """在同一 80 kg 满载强晃荡 + 2 级中浪场景下录制 4 组模型的对比靠泊轨迹。"""
    if use_blind_wet80_seed:
        demo_opts: dict[str, Any] = {
            "physics_overrides": dict(EVAL_SCENARIOS[-1]["physics_overrides"]),
        }
    else:
        demo_opts = {
            "init_pos": (-6.2, -1.9, 0.0),
            "init_yaw": float(np.deg2rad(25.0)),
            "init_vel_body": np.array([0.15, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
            "wave_overrides": {
                "hs_m": 0.27,
                "tp_s": 3.1,
                "wave_dir_deg": 80.0,
                "current_speed_mps": 0.24,
                "current_dir_deg": 80.0,
            },
            "physics_overrides": {
                "payload_mass": 25.0,
                "cg_x": 0.06,
                "cg_y": 0.025,
                "fse_factor": 0.80,
                "slosh_mass_ratio": 0.58,
                "linear_damping_scale": 1.15,
                "quad_damping_scale": 1.15,
                "thruster_gain": 0.93,
                "time_constant": 0.13,
            },
        }
    trajs: dict[str, Any] = {}
    meta_wave: dict[str, float] = {}
    for spec in MODEL_SPECS:
        actor_path = root / spec["run_dir"] / "best_actor.pt"
        actor, meta = load_standalone_actor(actor_path, device="cpu")
        history_len = int(meta.get("history_len", actor.obs_dim // 17))
        env = USVBerthingEnv(
            curriculum_stage="wave_moderate",
            sea_state="moderate",
            history_len=history_len,
            domain_randomization=False,
            sensor_noise=True,
            include_ideal_thrust_obs=False,
        )
        try:
            obs, info0 = env.reset(seed=demo_seed, options=demo_opts)
            if not meta_wave:
                meta_wave = {
                    "seed": int(demo_seed),
                    "hs_m": float(info0["hs_m"]),
                    "tp_s": float(info0["tp_s"]),
                    "wave_dir_deg": float(info0["wave_dir_deg"]),
                    "current_speed_mps": float(info0["current_speed_mps"]),
                    "current_dir_deg": float(info0["current_dir_deg"]),
                }
            st = env._last_state
            assert st is not None
            xs = [float(st.pos_world[0])]
            ys = [float(st.pos_world[1])]
            yaws = [float(st.euler_rpy[2])]
            terminated = truncated = False
            info = info0
            while not (terminated or truncated):
                act = actor.act_deterministic(obs, device="cpu")
                obs, _, terminated, truncated, info = env.step(act)
                st = env._last_state
                assert st is not None
                xs.append(float(st.pos_world[0]))
                ys.append(float(st.pos_world[1]))
                yaws.append(float(st.euler_rpy[2]))
            trajs[spec["key"]] = {
                "x": xs,
                "y": ys,
                "yaw": yaws,
                "event": str(info["event"]),
                "is_success": bool(info["is_success"]),
                "dist_m": float(info["dist_m"]),
                "yaw_err_deg": float(info["yaw_err_deg"]),
                "duration_s": float(info["sim_time_s"]),
                "max_force_n": float(
                    max(info["max_fender_force_ep_n"], info["max_dock_force_ep_n"])
                ),
            }
        finally:
            env.close()
    trajs["_meta"] = meta_wave
    return trajs


def _ema(arr: np.ndarray, alpha: float = 0.22) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float64)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def plot_learning_and_critic_comparison(
    summaries: dict[str, dict[str, Any]], out_path: Path
) -> None:
    """绘制顶刊规范 16:9 图 1 (2400×1350, 纯白底)：训练收敛与 Critic 估值精度对比。"""
    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.0), dpi=150, facecolor="#FFFFFF")
    ax_ret, ax_sr = axes[0, 0], axes[0, 1]
    ax_vl, ax_ev = axes[1, 0], axes[1, 1]

    for ax in (ax_ret, ax_sr, ax_vl, ax_ev):
        style_ax(ax)

    all_vloss_ema: list[float] = []
    max_step_m = 0.0
    for spec in MODEL_SPECS:
        key = spec["key"]
        hist = summaries[key]["history"]
        steps_m = np.array([h["global_step"] / 1e6 for h in hist], dtype=np.float64)
        max_step_m = max(max_step_m, float(steps_m[-1]))
        rets = np.array([h["mean_return"] for h in hist], dtype=np.float64)
        srs = np.array([h["success_rate"] * 100.0 for h in hist], dtype=np.float64)
        vloss = np.array([h["v_loss"] for h in hist], dtype=np.float64)
        ev = np.array([h.get("explained_var", 0.0) for h in hist], dtype=np.float64)

        col, ls, lw, lbl = spec["color"], spec["ls"], spec["lw"], spec["label"]

        ax_ret.plot(steps_m, rets, color=col, alpha=0.13, lw=0.8)
        ax_ret.plot(steps_m, _ema(rets, 0.16), color=col, ls=ls, lw=lw, label=lbl)

        ax_sr.plot(steps_m, srs, color=col, alpha=0.13, lw=0.8)
        ax_sr.plot(steps_m, _ema(srs, 0.16), color=col, ls=ls, lw=lw, label=lbl)

        sl = slice(4, None)
        vl_smooth = _ema(vloss[sl], 0.14)
        all_vloss_ema.extend(vl_smooth.tolist())
        ax_vl.plot(steps_m[sl], vloss[sl], color=col, alpha=0.12, lw=0.8)
        ax_vl.plot(steps_m[sl], vl_smooth, color=col, ls=ls, lw=lw, label=lbl)

        ax_ev.plot(steps_m[sl], ev[sl], color=col, alpha=0.12, lw=0.8)
        ax_ev.plot(steps_m[sl], _ema(ev[sl], 0.14), color=col, ls=ls, lw=lw, label=lbl)

    # 标出本文完整方法的课程晋级位置（错层标注防挤叠）
    priv_hist = summaries["priv_h8_dr"]["history"]
    stage_meta = {
        "wave_mild": ("微浪", -26.5),
        "wave_moderate": ("中浪", -21.0),
        "wave_mixed": ("全海况混训 ({step:.2f}M)", -15.5),
    }
    for idx in range(1, len(priv_hist)):
        st_now = priv_hist[idx]["stage"]
        if st_now != priv_hist[idx - 1]["stage"] and st_now in stage_meta:
            xm = priv_hist[idx]["global_step"] / 1e6
            txt_tmpl, y_lbl = stage_meta[st_now]
            txt = txt_tmpl.format(step=xm)
            for ax in (ax_ret, ax_sr, ax_vl, ax_ev):
                ax.axvline(xm, color=PUB_COLORS["muted"], ls=":", lw=0.95, alpha=0.72)
            ax_ret.text(xm + 0.025, y_lbl, txt, color="#4B5563", fontsize=7.9, va="bottom")

    half_step = int(max_step_m * 0.5e6)

    def _late_mean(key: str, field: str) -> float:
        vals = [h[field] for h in summaries[key]["history"] if h["global_step"] >= half_step]
        return float(np.mean(vals)) if vals else 0.0

    vl_priv = _late_mean("priv_h8_dr", "v_loss")
    vl_sym = _late_mean("sym_h8_dr", "v_loss")
    ev_priv = _late_mean("priv_h8_dr", "explained_var")
    ev_sym = _late_mean("sym_h8_dr", "explained_var")
    vl_ratio = vl_sym / max(vl_priv, 1e-6)
    half_m = half_step / 1e6

    ax_vl.text(
        0.18, 0.94,
        f"后半程 (>{half_m:.2f}M 步) 均值\n"
        f"28D 特权 Critic: {vl_priv:.2f}  |  对称 Critic: {vl_sym:.2f} ({vl_ratio:.1f}×)",
        transform=ax_vl.transAxes, va="top", ha="left", fontsize=8.3, color="#1F2937",
        bbox=dict(boxstyle="square,pad=0.32", fc="#FFFFFF", ec="#D1D5DB", lw=0.7, alpha=0.94),
    )
    ax_ev.text(
        0.18, 0.07,
        f"后半程 (>{half_m:.2f}M 步) 均值\n"
        f"28D 特权 Critic: EV = {ev_priv:.3f}  |  对称 Critic: EV = {ev_sym:.3f}",
        transform=ax_ev.transAxes, va="bottom", ha="left", fontsize=8.3, color="#1F2937",
        bbox=dict(boxstyle="square,pad=0.32", fc="#FFFFFF", ec="#D1D5DB", lw=0.7, alpha=0.94),
    )

    for ax in (ax_ret, ax_sr, ax_vl, ax_ev):
        ax.set_xlim(0.0, max_step_m * 1.02)
        ax.set_xlabel(r"训练总步数 ($\times 10^6$ steps)")

    ax_ret.set_ylabel("近 40 局平均回报")
    ax_ret.set_ylim(-29.0, 29.0)
    ax_ret.legend(loc="lower right", frameon=True, fontsize=8.0)
    set_panel_title(ax_ret, "(a)", "四组策略训练期回合平均回报曲线（同种子/同课程/2.70M 步）")

    ax_sr.set_ylabel("训练态探索成功率 (%)")
    ax_sr.set_ylim(-4.0, 102.0)
    ax_sr.legend(loc="lower right", frameon=True, fontsize=8.0)
    set_panel_title(ax_sr, "(b)", "四组策略训练期靠泊成功率演进")

    ax_vl.set_ylabel(r"Critic 价值均方误差 $L_V$")
    vl_top = max(1.05, float(max(all_vloss_ema)) * 1.18 if all_vloss_ema else 1.2)
    ax_vl.set_ylim(0.0, min(vl_top, 2.05))
    ax_vl.legend(loc="upper right", frameon=True, fontsize=7.9)
    set_panel_title(ax_vl, "(c)", "Critic 价值函数预测误差对比")

    ax_ev.set_ylabel("价值解释方差 (Explained Variance)")
    ax_ev.set_ylim(0.55, 1.02)
    ax_ev.legend(loc="lower right", frameon=True, fontsize=7.9)
    set_panel_title(ax_ev, "(d)", "Critic 价值函数解释方差对比")

    fig.subplots_adjust(left=0.055, right=0.978, top=0.945, bottom=0.075, wspace=0.19, hspace=0.31)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_blind_eval_and_trajectories(
    report: dict[str, Any], out_path: Path
) -> None:
    """绘制顶刊规范 16:9 图 2 (2400×1350, 纯白底)：纯部署态 Actor 轨迹与五工况 Wilson 95% CI 盲测。"""
    apply_pub_style()
    fig = plt.figure(figsize=(16.0, 9.0), dpi=150, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.10, 1.18], height_ratios=[1.05, 0.95], wspace=0.24, hspace=0.36)

    # ---------- (a) 左侧整列：80 kg 满载强晃荡 + 80° 横斜中浪四方法轨迹 ----------
    ax_map = fig.add_subplot(gs[:, 0])
    draw_harbor_plan(ax_map)
    event_cn = {
        "success": "停稳",
        "dock_crash": "撞墙",
        "fender_crash": "撞护舷",
        "timeout": "超时",
        "out_of_bounds": "越界",
        "capsize": "倾覆",
    }
    trajs = report["demo_trajectories"]
    for idx, spec in enumerate(MODEL_SPECS):
        tr = trajs[spec["key"]]
        ev_str = event_cn.get(tr["event"], tr["event"])
        name_short = spec["short"].replace("\n", " ")
        lbl = f"{name_short}: {ev_str} ({tr['duration_s']:.1f} s, $d={tr['dist_m']*100:.0f}$ cm, $F={tr['max_force_n']:.0f}$ N)"
        ax_map.plot(
            tr["x"], tr["y"], color=spec["color"], ls=spec["ls"], lw=spec["lw"], alpha=0.95, label=lbl, zorder=5
        )
        ax_map.scatter(
            tr["x"][-1], tr["y"][-1], facecolor="#FFFFFF", edgecolor=spec["color"], s=46, lw=1.6, zorder=7
        )
        if idx == 0:
            # 为本文完整方法绘制起止及过程双体船真尺度轮廓
            draw_catamaran_hull(ax_map, tr["x"][0], tr["y"][0], tr["yaw"][0], color=PUB_COLORS["slate"], alpha=0.24, lw=0.85)
            mid_k = len(tr["x"]) // 2
            draw_catamaran_hull(ax_map, tr["x"][mid_k], tr["y"][mid_k], tr["yaw"][mid_k], color=spec["color"], alpha=0.18, lw=0.8)
            draw_catamaran_hull(ax_map, tr["x"][-1], tr["y"][-1], tr["yaw"][-1], color=spec["color"], alpha=0.45, lw=1.05)

    dm = trajs.get("_meta", {"hs_m": 0.27, "wave_dir_deg": 80.0, "current_speed_mps": 0.24})
    w_deg = float(dm.get("wave_dir_deg", 80.0))
    add_wave_vector_inset(
        ax_map,
        -6.3,
        2.95,
        w_deg,
        rf"波浪 $H_s={dm.get('hs_m', 0.27):.2f}\ \mathrm{{m}}$ ({w_deg:+.0f}°), 流 ${dm.get('current_speed_mps', 0.24):.2f}\ \mathrm{{m/s}}$"
        + "\n"
        + r"80 kg 满舱强晃荡 (FSE=0.80, 含噪声)",
        length=1.15,
        color=PUB_COLORS["steel"],
    )
    style_ax(ax_map, box=True)
    ax_map.set_xlim(-7.6, 2.75)
    ax_map.set_ylim(-5.0, 4.9)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel(r"港区纵向 $X$ (m)")
    ax_map.set_ylabel(r"港区横向 $Y$ (m)")
    ax_map.legend(loc="lower left", fontsize=7.8, frameon=True)
    set_panel_title(ax_map, "(a)", "80 kg 满载强晃荡 + 2 级中浪同起点纯部署态轨迹")

    # ---------- (b) 右上：五工况盲测靠泊成功率（含 Wilson 95% 置信区间） ----------
    ax_sr = fig.add_subplot(gs[0, 1])
    style_ax(ax_sr, grid_axis="y", minor_x=False)
    n_sc = len(EVAL_SCENARIOS)
    n_m = len(MODEL_SPECS)
    n_ep = int(report["n_episodes_per_scenario"])
    x_idx = np.arange(n_sc)
    w = 0.19
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * w
    metrics = report["eval_metrics"]
    err_kw = dict(ecolor="#374151", elinewidth=0.85, capsize=2.0, capthick=0.75)

    for m_i, spec in enumerate(MODEL_SPECS):
        vals, lo_e, hi_e = [], [], []
        for sc in EVAL_SCENARIOS:
            m = metrics[spec["key"]][sc["key"]]
            p = float(m["success_rate"])
            k = int(m.get("success_count", round(p * n_ep)))
            _, el, eh = wilson_ci(k, n_ep)
            vals.append(p * 100.0)
            lo_e.append(el * 100.0)
            hi_e.append(eh * 100.0)
        bars = ax_sr.bar(
            x_idx + offsets[m_i],
            vals,
            width=w * 0.90,
            yerr=np.array([lo_e, hi_e]),
            error_kw=err_kw,
            color=spec["color"],
            alpha=0.92,
            edgecolor="#1F2937",
            lw=0.45,
            label=spec["short"].replace("\n", " "),
        )
        for b_i, rect in enumerate(bars):
            h = rect.get_height()
            ax_sr.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + hi_e[b_i] + 1.8,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#1F2937",
            )

    ax_sr.set_xticks(x_idx)
    ax_sr.set_xticklabels([sc["label"] for sc in EVAL_SCENARIOS], fontsize=8.4)
    ax_sr.set_ylim(0.0, 122.0)
    ax_sr.set_ylabel("盲测靠泊成功率 (%)")
    ax_sr.legend(loc="upper center", ncol=4, frameon=False, fontsize=7.8)
    set_panel_title(ax_sr, "(b)", rf"五大波浪与满载工况纯传感盲测成功率 ($N={n_ep}$ / 工况, Wilson 95% CI)")

    # ---------- (c) & (d) 右下分栏：杜绝双轴重叠，独立展示高难三工况碰撞率与峰值接触力 ----------
    gs_bot = gs[1, 1].subgridspec(1, 2, wspace=0.30)
    ax_cr = fig.add_subplot(gs_bot[0, 0])
    ax_fc = fig.add_subplot(gs_bot[0, 1])
    style_ax(ax_cr, grid_axis="y", minor_x=False)
    style_ax(ax_fc, grid_axis="y", minor_x=False)

    hard_keys = ("moderate_dr", "rough_dr", "wet80_moderate")
    mx = np.arange(n_m)
    bar_cols = [s["color"] for s in MODEL_SPECS]
    short_lbls = [s["short"] for s in MODEL_SPECS]

    avg_crash_hard = [
        float(np.mean([metrics[s["key"]][k]["crash_rate"] * 100.0 for k in hard_keys]))
        for s in MODEL_SPECS
    ]
    avg_force_hard = [
        float(np.mean([metrics[s["key"]][k]["mean_peak_force_n"] for k in hard_keys]))
        for s in MODEL_SPECS
    ]

    b_cr = ax_cr.bar(mx, avg_crash_hard, width=0.52, color=bar_cols, alpha=0.90, edgecolor="#1F2937", lw=0.5)
    for rect in b_cr:
        h = rect.get_height()
        ax_cr.text(rect.get_x() + rect.get_width() / 2.0, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, color="#1F2937")
    ax_cr.set_xticks(mx)
    ax_cr.set_xticklabels(short_lbls, fontsize=8.2)
    ax_cr.set_ylim(0.0, max(avg_crash_hard) * 1.24 + 8.0)
    ax_cr.set_ylabel("高难三工况平均撞击率 (%)")
    set_panel_title(ax_cr, "(c)", "高难三工况平均碰撞/失控率")

    b_fc = ax_fc.bar(mx, avg_force_hard, width=0.52, color=bar_cols, alpha=0.90, edgecolor="#1F2937", lw=0.5)
    ax_fc.axhline(180.0, color=PUB_COLORS["teal"], ls=":", lw=1.15, label="安全轻触上限 (180 N)")
    ax_fc.axhline(400.0, color=PUB_COLORS["crimson"], ls="--", lw=1.15, label="猛撞终止红线 (400 N)")
    for rect in b_fc:
        h = rect.get_height()
        if 355.0 <= h <= 415.0:
            # 恰好贴近 400 N 红线时置于柱内顶部白字，避免压线或产生 >400 N 错觉
            ax_fc.text(
                rect.get_x() + rect.get_width() / 2.0,
                h - 14.0,
                f"{h:.0f} N",
                ha="center",
                va="top",
                fontsize=7.5,
                fontweight="bold",
                color="#FFFFFF",
            )
        else:
            y_txt = h + 14.0 if h > 415.0 else h + 8.0
            ax_fc.text(
                rect.get_x() + rect.get_width() / 2.0,
                y_txt,
                f"{h:.0f} N",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#1F2937",
            )
    ax_fc.set_xticks(mx)
    ax_fc.set_xticklabels(short_lbls, fontsize=8.2)
    ax_fc.set_xlim(-0.55, n_m - 0.45)
    ax_fc.set_ylim(0.0, max(avg_force_hard) * 1.22 + 120.0)
    ax_fc.set_ylabel(r"平均峰值接触力 $F_{\max}$ (N)")
    ax_fc.legend(loc="upper left", frameon=True, fontsize=7.5)
    set_panel_title(ax_fc, "(d)", "高难三工况平均峰值接触力")

    fig.subplots_adjust(left=0.052, right=0.975, top=0.940, bottom=0.088)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Compare Module 3 wave RL models and generate top-journal 16:9 figures.")
    p.add_argument("--n-eval", type=int, default=40)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reuse-report", action="store_true")
    p.add_argument("--refresh-demo", action="store_true")
    p.add_argument("--demo-seed", type=int, default=2026)
    p.add_argument("--blind-demo", action="store_true")
    p.add_argument("--copy-artifacts", action="store_true")
    p.add_argument("--artifact-dir", type=str, default=str(ARTIFACT_DIR))
    args = p.parse_args()

    root = marine_visdock.PROJECT_ROOT
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "module3_eval_report.json"

    summaries: dict[str, dict[str, Any]] = {}
    for spec in MODEL_SPECS:
        sp = root / spec["run_dir"] / "train_summary.json"
        with sp.open("r", encoding="utf-8") as f:
            summaries[spec["key"]] = json.load(f)

    if args.reuse_report and report_path.exists():
        with report_path.open("r", encoding="utf-8") as f:
            report = json.load(f)
        if args.refresh_demo:
            report["demo_trajectories"] = run_shared_demo_trajectories(
                root, demo_seed=args.demo_seed, use_blind_wet80_seed=args.blind_demo
            )
            with report_path.open("w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Reusing existing report: {report_path}", flush=True)
    else:
        t0 = time.perf_counter()
        decoupled_checks = {
            spec["key"]: verify_decoupled_actor(root / spec["run_dir"] / "best_actor.pt")
            for spec in MODEL_SPECS
        }
        print("[1/3] Decoupled standalone Actor verification PASSED for all 4 models.", flush=True)

        tasks = []
        for s_idx, sc in enumerate(EVAL_SCENARIOS):
            base_seed = 3000 + s_idx * 200
            for spec in MODEL_SPECS:
                actor_path = str((root / spec["run_dir"] / "best_actor.pt").resolve())
                tasks.append((spec["key"], actor_path, sc, args.n_eval, base_seed))

        eval_metrics: dict[str, dict[str, Any]] = {spec["key"]: {} for spec in MODEL_SPECS}
        print(
            f"[2/3] Running {len(tasks)} evaluation batches ({len(tasks) * args.n_eval} episodes) "
            f"across {args.workers} workers...",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for model_key, sc_key, res in pool.map(_eval_worker, tasks):
                eval_metrics[model_key][sc_key] = res
                print(
                    f"  [{model_key:12s} | {sc_key:14s}] SR={res['success_rate']*100:5.1f}% | "
                    f"crash={res['crash_rate']*100:4.1f}% | dist={res['mean_final_dist_m']:.2f}m | "
                    f"maxF={res['mean_peak_force_n']:.0f}N",
                    flush=True,
                )

        demo_trajs = run_shared_demo_trajectories(root)
        report = {
            "n_episodes_per_scenario": args.n_eval,
            "elapsed_eval_s": round(time.perf_counter() - t0, 1),
            "decoupled_checks": decoupled_checks,
            "eval_metrics": eval_metrics,
            "demo_trajectories": demo_trajs,
        }
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[3/3] Saved report -> {report_path} ({report['elapsed_eval_s']}s)", flush=True)

    fig1 = OUT_DIR / "module3_learning_curves_and_critic.png"
    fig2 = OUT_DIR / "module3_wave_berthing_blind_eval.png"
    plot_learning_and_critic_comparison(summaries, fig1)
    plot_blind_eval_and_trajectories(report, fig2)
    print(f"[FIG1] {fig1.resolve()}", flush=True)
    print(f"[FIG2] {fig2.resolve()}", flush=True)

    if args.copy_artifacts:
        artifact_dir = Path(args.artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fig1, artifact_dir / fig1.name)
        shutil.copy2(fig2, artifact_dir / fig2.name)
        print(f"[ARTIFACTS] Copied both figures -> {artifact_dir}", flush=True)


if __name__ == "__main__":
    main()
