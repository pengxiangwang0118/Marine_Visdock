"""6-DOF 随机波浪、湿垃圾类自由液面晃荡海试验证与静水 PPO 抗浪压力测试脚本。

产出两张 16:9 高清（1600x900）专业诊断图（同时输出 JSON 统计报告）：
  1. wave_and_sloshing_sea_trials.png:
       (a) JONSWAP 瞬时波场等高线与统计有效波高核验；
       (b) 顶浪 vs 横浪 6-DOF 横摇/纵摇/垂荡方向性响应对比；
       (c) 满载湿垃圾类自由液面效应（FSE + 动态晃荡 + 横向偏载）对比；
       (d) 四级海况 12 秒无推力漂移轨迹与最大倾角对比。
  2. calm_ppo_wave_stress_test.png:
       加载静水基线 Actor，在静水/微浪/中浪/大浪下各跑 30 回合批量测试，
       直观对比轨迹漂偏、成功率崩塌与撞击风险上升，定量证明特权抗浪学习的必要性。
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import marine_visdock
from marine_visdock.algos import load_standalone_actor
from marine_visdock.envs import USVBerthingEnv
from marine_visdock.physics import (
    Fossen6DOFHydrodynamics,
    build_otter_params,
    build_wave_current_field,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

XML_PATH = str(marine_visdock.ASSETS_DIR / "usv_berthing.xml")
ARTIFACT_DIR = Path(
    r"C:\Users\wangp\.gemini\antigravity\brain\0d2f9055-efce-4ba6-b670-226e0b3a7fd7"
)
OUT_DIR = marine_visdock.PROJECT_ROOT / "runs" / "wave_physics_validation"


def _run_open_loop_wave(
    sea_state: str,
    duration_s: float = 12.0,
    seed: int = 42,
    wave_overrides: dict | None = None,
    physics_overrides: dict | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """运行单次 6-DOF 开放海面零推力波浪海试并返回全时历轨迹与稳性指标。"""
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    params = build_otter_params(randomize=False, overrides=physics_overrides)
    hydro = Fossen6DOFHydrodynamics(params)
    hydro.sync_to_mujoco(model)

    field = build_wave_current_field(
        sea_state,
        rng=np.random.default_rng(seed),
        overrides=wave_overrides,
        gravity=params.gravity,
    )
    st = hydro.reset(model, data, pos_xyz=(-6.0, 0.0, params.equilibrium_z))
    n_steps = int(round(duration_s / model.opt.timestep))

    t_arr = np.zeros(n_steps + 1)
    x_arr = np.zeros(n_steps + 1)
    y_arr = np.zeros(n_steps + 1)
    z_arr = np.zeros(n_steps + 1)
    roll_arr = np.zeros(n_steps + 1)
    pitch_arr = np.zeros(n_steps + 1)
    slosh_y_arr = np.zeros(n_steps + 1)
    eta_arr = np.zeros(n_steps + 1)

    x_arr[0], y_arr[0], z_arr[0] = st.pos_world
    roll_arr[0] = np.rad2deg(st.euler_rpy[0])
    pitch_arr[0] = np.rad2deg(st.euler_rpy[1])
    slosh_y_arr[0] = st.slosh_disp[1]
    eta_arr[0] = float(field.surface_elevation(st.pos_world[0], st.pos_world[1], 0.0))

    zero_cmd = np.zeros(2, dtype=np.float64)
    for i in range(1, n_steps + 1):
        cur, wave = field.compute_disturbance(float(data.time), st, params)
        st = hydro.step(model, data, zero_cmd, current_vel_world=cur, wave_wrench_body=wave)
        t_arr[i] = float(data.time)
        x_arr[i], y_arr[i], z_arr[i] = st.pos_world
        roll_arr[i] = np.rad2deg(st.euler_rpy[0])
        pitch_arr[i] = np.rad2deg(st.euler_rpy[1])
        slosh_y_arr[i] = st.slosh_disp[1]
        eta_arr[i] = float(field.surface_elevation(st.pos_world[0], st.pos_world[1], float(data.time)))

    sm = params.stability_metrics
    meta = {
        "hs_m": float(field.sample.hs_m),
        "tp_s": float(field.sample.tp_s),
        "cur_mps": float(field.sample.current_speed_mps),
        "draft_m": float(sm["draft"]),
        "eq_z_m": float(params.equilibrium_z),
        "gm_t_rigid": float(sm["gm_t_rigid"]),
        "gm_t_eff": float(sm["gm_t_eff"]),
        "delta_gm_t": float(sm["delta_gm_t"]),
        "fse_ratio_pct": float(sm["fse_gm_t_ratio"] * 100.0),
        "max_roll_deg": float(np.max(np.abs(roll_arr))),
        "max_pitch_deg": float(np.max(np.abs(pitch_arr))),
        "drift_m": float(np.hypot(x_arr[-1] - (-6.0), y_arr[-1])),
    }
    series = {
        "t": t_arr,
        "x": x_arr,
        "y": y_arr,
        "z": z_arr,
        "roll_deg": roll_arr,
        "pitch_deg": pitch_arr,
        "slosh_y": slosh_y_arr,
        "eta": eta_arr,
    }
    return series, meta


def generate_sea_trials_figure(save_paths: list[Path]) -> dict[str, dict[str, float]]:
    """绘制 16:9 2x2 专业波浪与湿垃圾自由液面海试验证图。"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor("#F8FAFC")

    # ---- 子图 (a): JONSWAP 瞬时波面高程俯视等高线 ----
    ax = axes[0, 0]
    wave_vis = build_wave_current_field(
        "moderate",
        rng=np.random.default_rng(42),
        overrides={"hs_m": 0.28, "tp_s": 3.0, "wave_dir_deg": 65.0, "dir_spreading_deg": 15.0},
    )
    xs = np.linspace(-10.0, 4.0, 140)
    ys = np.linspace(-5.5, 5.5, 110)
    xx, yy = np.meshgrid(xs, ys)
    eta_grid = wave_vis.surface_elevation(xx, yy, 4.0)
    # 120s 统计有效波高核验
    eta_t = [wave_vis.surface_elevation(0.0, 0.0, t) for t in np.linspace(0.0, 120.0, 1200)]
    hs_est = 4.0 * float(np.std(eta_t))

    cf = ax.contourf(xx, yy, eta_grid, levels=25, cmap="RdBu_r", vmin=-0.22, vmax=0.22)
    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("波面高程 η (m)", fontsize=9)
    # 标出波浪传播主方向箭头与 2m 双体船尺寸参考框
    ax.annotate(
        "",
        xy=(-4.8, 3.8),
        xytext=(-7.6, 1.5),
        arrowprops={"arrowstyle": "->,head_width=0.35,head_length=0.5", "color": "#0F172A", "lw": 2.2},
    )
    ax.text(-7.8, 4.15, "主浪向 65° (短峰 ±15°)", fontsize=9, fontweight="bold", color="#0F172A",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#CBD5E1"})
    boat_rect = patches.Rectangle((-1.0, -0.54), 2.0, 1.08, linewidth=2.0, edgecolor="#FACC15",
                                  facecolor="#0F172A", alpha=0.55)
    ax.add_patch(boat_rect)
    ax.text(0.0, -1.25, "2.0m × 1.08m 清洁船尺度", fontsize=8.5, ha="center", color="#0F172A",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FEF9C3", "alpha": 0.9, "edgecolor": "#CA8A04"})
    ax.set_title(
        f"(a) JONSWAP 方向波场快照 (目标 Hs=0.28m, 120s实测 4σ={hs_est:.3f}m, Tp=3.0s)",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax.set_xlabel("世界 X (m)", fontsize=9.5)
    ax.set_ylabel("世界 Y (m)", fontsize=9.5)
    ax.set_aspect("equal", adjustable="box")

    # ---- 子图 (b): 顶浪 vs 横浪 6-DOF 方向性摇荡对比 ----
    ax = axes[0, 1]
    head_s, head_m = _run_open_loop_wave(
        "moderate",
        duration_s=12.0,
        seed=12,
        wave_overrides={"hs_m": 0.28, "tp_s": 2.8, "wave_dir_deg": 180.0, "dir_spreading_deg": 0.0, "current_speed_mps": 0.0},
    )
    beam_s, beam_m = _run_open_loop_wave(
        "moderate",
        duration_s=12.0,
        seed=12,
        wave_overrides={"hs_m": 0.28, "tp_s": 2.8, "wave_dir_deg": 90.0, "dir_spreading_deg": 0.0, "current_speed_mps": 0.0},
    )
    ax.plot(beam_s["t"], beam_s["roll_deg"], color="#DC2626", lw=2.0,
            label=f"横浪 90° 横摇 φ (峰值 {beam_m['max_roll_deg']:.1f}°)")
    ax.plot(head_s["t"], head_s["pitch_deg"], color="#2563EB", lw=2.0,
            label=f"顶浪 180° 纵摇 θ (峰值 {head_m['max_pitch_deg']:.1f}°)")
    ax.plot(head_s["t"], head_s["roll_deg"], color="#94A3B8", lw=1.4, ls="--",
            label=f"顶浪 180° 横摇 φ (峰值 {head_m['max_roll_deg']:.2f}° ≈ 0)")
    ax.axhline(0.0, color="#CBD5E1", lw=0.9)
    ax.set_title("(b) 顶浪 vs 横浪 6-DOF 摇荡方向性验证 (Hs=0.28m, Tp=2.8s)", fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("时间 t (s)", fontsize=9.5)
    ax.set_ylabel("摇荡倾角 (deg)", fontsize=9.5)
    ax.set_ylim(-14.0, 14.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    # ---- 子图 (c): 满载湿垃圾类自由液面效应（FSE + 晃荡 + 偏载）对比 ----
    ax = axes[1, 0]
    rigid_s, rigid_m = _run_open_loop_wave(
        "rough",
        duration_s=12.0,
        seed=23,
        wave_overrides={"hs_m": 0.38, "tp_s": 2.8, "wave_dir_deg": 90.0, "dir_spreading_deg": 0.0, "current_speed_mps": 0.0},
        physics_overrides={"payload_mass": 25.0, "fse_factor": 0.0, "cg_y": 0.0},
    )
    wet_s, wet_m = _run_open_loop_wave(
        "rough",
        duration_s=12.0,
        seed=23,
        wave_overrides={"hs_m": 0.38, "tp_s": 2.8, "wave_dir_deg": 90.0, "dir_spreading_deg": 0.0, "current_speed_mps": 0.0},
        physics_overrides={"payload_mass": 25.0, "fse_factor": 0.85, "slosh_mass_ratio": 0.60, "cg_y": 0.025},
    )
    l1 = ax.plot(rigid_s["t"], rigid_s["roll_deg"], color="#64748B", lw=1.7, ls="--",
                 label=f"满载固死载荷 (GM_T={rigid_m['gm_t_eff']:.2f}m, 峰{rigid_m['max_roll_deg']:.1f}°)")
    l2 = ax.plot(wet_s["t"], wet_s["roll_deg"], color="#EA580C", lw=2.0,
                 label=f"满载湿垃圾+偏载 (ΔGM_T=-{wet_m['fse_ratio_pct']:.1f}%, 峰{wet_m['max_roll_deg']:.1f}°)")
    ax2 = ax.twinx()
    l3 = ax2.plot(wet_s["t"], wet_s["slosh_y"] * 100.0, color="#0D9488", lw=1.5, alpha=0.85,
                  label="湿垃圾横向晃荡位移 η_sy (cm)")
    ax2.set_ylabel("舱内湿垃圾晃荡位移 (cm)", fontsize=9.2, color="#0D9488")
    ax2.tick_params(axis="y", labelcolor="#0D9488")
    ax2.set_ylim(-22.0, 22.0)

    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="upper right", fontsize=8.3, framealpha=0.92)
    ax.set_title(
        f"(c) 满载 80kg 湿垃圾类自由液面晃荡对比 (吃水下沉 Δz={wet_m['eq_z_m']*100:+.1f}cm)",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax.set_xlabel("时间 t (s)", fontsize=9.5)
    ax.set_ylabel("横摇角 φ (deg)", fontsize=9.5)
    ax.set_ylim(-18.0, 18.0)
    ax.grid(True, linestyle=":", alpha=0.6)

    # ---- 子图 (d): 四级海况 12 秒无推力漂移轨迹对比 ----
    ax = axes[1, 1]
    sea_specs = [
        ("calm", "0级静水 (Hs=0m)", "#64748B", {"wave_dir_deg": 70.0, "current_dir_deg": 70.0}),
        ("mild", "1级微浪 (Hs=0.12m, Uc=0.10m/s)", "#10B981", {"hs_m": 0.12, "tp_s": 2.5, "wave_dir_deg": 70.0, "current_speed_mps": 0.10, "current_dir_deg": 70.0}),
        ("moderate", "2级中浪 (Hs=0.25m, Uc=0.22m/s)", "#F59E0B", {"hs_m": 0.25, "tp_s": 3.0, "wave_dir_deg": 70.0, "current_speed_mps": 0.22, "current_dir_deg": 70.0}),
        ("rough", "3级大浪 (Hs=0.40m, Uc=0.35m/s)", "#DC2626", {"hs_m": 0.40, "tp_s": 3.5, "wave_dir_deg": 70.0, "current_speed_mps": 0.35, "current_dir_deg": 70.0}),
    ]
    drift_summary: dict[str, dict[str, float]] = {}
    for sea_name, label, color, ov in sea_specs:
        s_d, m_d = _run_open_loop_wave(sea_name, duration_s=12.0, seed=55, wave_overrides=ov)
        drift_summary[sea_name] = m_d
        ax.plot(
            s_d["x"],
            s_d["y"],
            color=color,
            lw=2.2,
            label=f"{label} → 漂移 {m_d['drift_m']:.2f}m | 倾角峰 {max(m_d['max_roll_deg'], m_d['max_pitch_deg']):.1f}°",
        )
        ax.scatter(s_d["x"][-1], s_d["y"][-1], color=color, s=45, zorder=5)

    ax.scatter(-6.0, 0.0, color="#0F172A", s=70, marker="s", zorder=6, label="初始位置 (-6.0, 0.0)")
    ax.annotate(
        "",
        xy=(-5.7, 2.3),
        xytext=(-6.3, 0.4),
        arrowprops={"arrowstyle": "->,head_width=0.3,head_length=0.4", "color": "#334155", "lw": 1.6, "ls": "--"},
    )
    ax.text(-6.65, 2.55, "70° 斜浪+海流方向", fontsize=8.5, color="#334155",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85, "edgecolor": "#CBD5E1"})
    ax.set_title("(d) 四级海况 12 秒无推力波流耦合漂移轨迹对比", fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("世界 X (m)", fontsize=9.5)
    ax.set_ylabel("世界 Y (m)", fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=8.1, framealpha=0.94)
    ax.set_xlim(-6.8, -1.6)
    ax.set_ylim(-0.6, 6.9)

    fig.suptitle(
        "6-DOF 无人清洁船物理内核升级与 JONSWAP 随机波浪海试验证（2.0m 双体船尺度）",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    for p in save_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=100)
    plt.close(fig)

    return {
        "head_sea": head_m,
        "beam_sea": beam_m,
        "full_rigid": rigid_m,
        "full_wet_fse": wet_m,
        "drift_by_sea": drift_summary,
        "hs_est_120s": hs_est,
    }


def _draw_berth_topdown(ax: plt.Axes) -> None:
    """在平面图上绘制 U 型混凝土码头、橡胶护舷与目标停泊区。"""
    # 混凝土码头主体
    ax.add_patch(patches.Rectangle((1.60, -2.45), 0.90, 4.90, facecolor="#94A3B8", edgecolor="#475569", lw=1.2))
    ax.add_patch(patches.Rectangle((-1.60, 1.25), 3.20, 1.20, facecolor="#94A3B8", edgecolor="#475569", lw=1.2))
    ax.add_patch(patches.Rectangle((-1.60, -2.45), 3.20, 1.20, facecolor="#94A3B8", edgecolor="#475569", lw=1.2))
    # 橙黄色橡胶护舷
    ax.add_patch(patches.Rectangle((1.40, -1.10), 0.20, 2.20, facecolor="#F59E0B", edgecolor="#B45309", lw=1.0))
    ax.add_patch(patches.Rectangle((-1.45, 1.06), 2.85, 0.19, facecolor="#F59E0B", edgecolor="#B45309", lw=1.0))
    ax.add_patch(patches.Rectangle((-1.45, -1.25), 2.85, 0.19, facecolor="#F59E0B", edgecolor="#B45309", lw=1.0))
    for sy in (1.26, -1.26):
        ax.add_patch(patches.Circle((-1.58, sy), 0.15, facecolor="#F59E0B", edgecolor="#B45309", lw=1.0))
    # 绿色目标引导区与精准容差圆
    ax.add_patch(
        patches.Rectangle((-1.20, -0.80), 2.40, 1.60, facecolor="#22C55E", alpha=0.14, edgecolor="#16A34A", ls="--", lw=1.2)
    )
    ax.add_patch(patches.Circle((0.0, 0.0), 0.30, facecolor="#22C55E", alpha=0.25, edgecolor="#15803D", lw=1.4))


def run_calm_ppo_stress_test(
    actor_path: Path,
    save_paths: list[Path],
    num_episodes: int = 30,
    cached_stats: dict[str, dict[str, float]] | None = None,
) -> dict[str, dict[str, float]]:
    """加载静水基线 Actor，在四级海况下跑批量压测并绘制 16:9 对比诊断图。"""
    actor, _ = load_standalone_actor(actor_path, device="cpu")
    use_legacy_19d = actor.obs_dim == 19

    # 1. 四组批量定量评测（各 30 固定种子回合）
    conditions = [
        ("calm", "静水基线\n(0级无浪)", False, "#16A34A"),
        ("mild", "1级微浪\n+湿垃圾DR", True, "#0EA5E9"),
        ("moderate", "2级中浪\n+湿垃圾DR", True, "#F59E0B"),
        ("rough", "3级大浪\n+湿垃圾DR", True, "#DC2626"),
    ]
    stats: dict[str, dict[str, float]] = {}

    if cached_stats is not None:
        stats = cached_stats
    else:
        for sea_name, _, use_dr, _ in conditions:
            env = USVBerthingEnv(
                curriculum_stage="calm_std",
                sea_state=sea_name,
                domain_randomization=use_dr,
                sensor_noise=False,
                include_ideal_thrust_obs=use_legacy_19d,
            )
            succ = 0
            crash = 0
            timeout = 0
            oob = 0
            capsize = 0
            final_dists: list[float] = []
            peak_forces: list[float] = []
            peak_tilts: list[float] = []
            try:
                for ep in range(num_episodes):
                    obs, info = env.reset(seed=2000 + ep)
                    terminated = False
                    truncated = False
                    while not (terminated or truncated):
                        act = actor.act_deterministic(obs, device="cpu")
                        obs, _, terminated, truncated, info = env.step(act)
                    ev = info["event"]
                    if ev == "success":
                        succ += 1
                    elif ev in ("dock_crash", "fender_crash"):
                        crash += 1
                    elif ev == "timeout":
                        timeout += 1
                    elif ev == "capsize":
                        capsize += 1
                    else:
                        oob += 1
                    final_dists.append(float(info["dist_m"]))
                    peak_forces.append(float(max(info["max_fender_force_ep_n"], info["max_dock_force_ep_n"])))
                    peak_tilts.append(float(info["max_tilt_ep_deg"]))
            finally:
                env.close()

            stats[sea_name] = {
                "episodes": num_episodes,
                "success_rate": succ / num_episodes,
                "crash_rate": (crash + capsize + oob) / num_episodes,
                "timeout_rate": timeout / num_episodes,
                "mean_final_dist_m": float(np.mean(final_dists)),
                "mean_peak_force_n": float(np.mean(peak_forces)),
                "mean_peak_tilt_deg": float(np.mean(peak_tilts)),
            }

    # 2. 同起点 (-6.0, -1.6, +20 deg) 下的典型靠泊轨迹对比（固定 75° 横斜浪流）
    demo_trajs: dict[str, dict[str, object]] = {}
    fixed_opts_base = {
        "init_pos": (-6.0, -1.6),
        "init_yaw": float(np.deg2rad(20.0)),
        "init_vel_body": np.array([0.15, 0.0, 0.0, 0.0, 0.0, 0.0]),
    }
    demo_wave_overrides = {
        "calm": None,
        "mild": {"hs_m": 0.13, "tp_s": 2.5, "wave_dir_deg": 80.0, "current_speed_mps": 0.12, "current_dir_deg": 80.0},
        "moderate": {"hs_m": 0.26, "tp_s": 3.0, "wave_dir_deg": 80.0, "current_speed_mps": 0.24, "current_dir_deg": 80.0},
        "rough": {"hs_m": 0.40, "tp_s": 3.4, "wave_dir_deg": 80.0, "current_speed_mps": 0.35, "current_dir_deg": 80.0},
    }
    for sea_name, _, use_dr, _ in conditions:
        env = USVBerthingEnv(
            curriculum_stage="calm_std",
            sea_state=sea_name,
            domain_randomization=False,
            sensor_noise=False,
            include_ideal_thrust_obs=use_legacy_19d,
        )
        opts = dict(fixed_opts_base)
        if demo_wave_overrides[sea_name] is not None:
            opts["wave_overrides"] = demo_wave_overrides[sea_name]
        if use_dr:
            opts["physics_overrides"] = {"payload_mass": 22.0, "fse_factor": 0.75, "cg_y": 0.02}
        try:
            obs, info = env.reset(seed=777, options=opts)
            xs = [float(env._last_state.pos_world[0])]
            ys = [float(env._last_state.pos_world[1])]
            terminated = False
            truncated = False
            while not (terminated or truncated):
                act = actor.act_deterministic(obs, device="cpu")
                obs, _, terminated, truncated, info = env.step(act)
                xs.append(float(env._last_state.pos_world[0]))
                ys.append(float(env._last_state.pos_world[1]))
            demo_trajs[sea_name] = {
                "x": xs,
                "y": ys,
                "event": str(info["event"]),
                "dist_m": float(info["dist_m"]),
                "max_force_n": float(max(info["max_fender_force_ep_n"], info["max_dock_force_ep_n"])),
            }
        finally:
            env.close()

    # 3. 绘制 16:9 高清对比图
    fig = plt.figure(figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor("#F8FAFC")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.28, 1.0], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.34)

    # 左侧大图：同起点跨海况靠泊轨迹对比
    ax_traj = fig.add_subplot(gs[:, 0])
    _draw_berth_topdown(ax_traj)
    event_cn = {
        "success": "成功停稳",
        "dock_crash": "撞混凝土墙",
        "fender_crash": "猛撞护舷",
        "timeout": "漂偏超时",
        "out_of_bounds": "漂出边界",
        "capsize": "倾覆失稳",
    }
    for sea_name, label, _, color in conditions:
        tr = demo_trajs[sea_name]
        ev_str = event_cn.get(str(tr["event"]), str(tr["event"]))
        clean_lbl = label.replace("\n", " ")
        ax_traj.plot(
            tr["x"],
            tr["y"],
            color=color,
            lw=2.5,
            label=f"{clean_lbl}: {ev_str} (终距 {tr['dist_m']:.2f}m, 峰撞 {tr['max_force_n']:.0f}N)",
        )
        ax_traj.scatter(tr["x"][-1], tr["y"][-1], color=color, s=60, zorder=6, edgecolors="white", lw=0.9)

    ax_traj.scatter(-6.0, -1.6, color="#0F172A", s=85, marker="s", zorder=7, label="共同起点 (-6.0, -1.6, +20°)")
    # 标出 80° 横斜浪流方向
    ax_traj.annotate(
        "",
        xy=(-4.4, 2.9),
        xytext=(-4.8, 0.8),
        arrowprops={"arrowstyle": "->,head_width=0.38,head_length=0.55", "color": "#0284C7", "lw": 2.4},
    )
    ax_traj.text(-5.9, 3.15, "80° 横斜波浪 + 海流\n(静水策略缺乏顶浪压流能力)", fontsize=9.2, fontweight="bold",
                 color="#0369A1", bbox={"boxstyle": "round,pad=0.3", "facecolor": "#E0F2FE", "edgecolor": "#38BDF8"})
    ax_traj.set_title("(a) 静水基线 PPO 在不同海况下的同起点靠泊轨迹对比", fontsize=11.5, fontweight="bold", pad=10)
    ax_traj.set_xlabel("世界 X (m)", fontsize=10)
    ax_traj.set_ylabel("世界 Y (m)", fontsize=10)
    ax_traj.set_xlim(-7.2, 2.8)
    ax_traj.set_ylim(-3.8, 4.3)
    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.grid(True, linestyle=":", alpha=0.6)
    ax_traj.legend(loc="lower left", fontsize=8.5, framealpha=0.94)

    # 右上：四海况 30 回合成功率 / 失败率分组柱状图
    ax_bar = fig.add_subplot(gs[0, 1])
    x_idx = np.arange(len(conditions))
    w = 0.26
    sr_vals = [stats[s]["success_rate"] * 100.0 for s, _, _, _ in conditions]
    cr_vals = [stats[s]["crash_rate"] * 100.0 for s, _, _, _ in conditions]
    to_vals = [stats[s]["timeout_rate"] * 100.0 for s, _, _, _ in conditions]

    b1 = ax_bar.bar(x_idx - w, sr_vals, width=w, color="#16A34A", label="靠泊成功率 (%)")
    b2 = ax_bar.bar(x_idx, cr_vals, width=w, color="#DC2626", label="碰撞/失控率 (%)")
    b3 = ax_bar.bar(x_idx + w, to_vals, width=w, color="#F59E0B", label="漂偏超时率 (%)")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            if h >= 1.0:
                ax_bar.text(rect.get_x() + rect.get_width() / 2.0, h + 1.8, f"{h:.0f}%",
                            ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax_bar.set_xticks(x_idx)
    ax_bar.set_xticklabels([lbl for _, lbl, _, _ in conditions], fontsize=9)
    ax_bar.set_ylim(0, 112)
    ax_bar.set_ylabel("比例 (%)", fontsize=9.5)
    ax_bar.set_title(f"(b) 静水基线 PPO 跨海况抗浪压力测试（每海况 N={num_episodes} 回合）", fontsize=11, fontweight="bold", pad=8)
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_bar.legend(loc="upper right", fontsize=8.5, ncol=3, framealpha=0.92)

    # 右下：终端位置误差与平均峰值撞击力变化（上下错开标注，避免双轴标签重叠）
    ax_err = fig.add_subplot(gs[1, 1])
    dist_vals = [stats[s]["mean_final_dist_m"] for s, _, _, _ in conditions]
    force_vals = [stats[s]["mean_peak_force_n"] for s, _, _, _ in conditions]
    tilt_vals = [stats[s]["mean_peak_tilt_deg"] for s, _, _, _ in conditions]

    ln1 = ax_err.plot(x_idx, dist_vals, marker="o", ms=7, lw=2.3, color="#2563EB", label="平均终端距离误差 (m)")
    ax_err.set_ylabel("平均终端距离误差 (m)", fontsize=9.5, color="#2563EB")
    ax_err.tick_params(axis="y", labelcolor="#2563EB")
    ax_err.set_ylim(0.0, max(dist_vals) * 1.48 + 0.35)

    ax_err2 = ax_err.twinx()
    ln2 = ax_err2.plot(x_idx, force_vals, marker="s", ms=6.5, lw=2.1, ls="--", color="#DC2626", label="平均峰值接触力 (N)")
    ax_err2.set_ylabel("平均峰值接触力 (N)", fontsize=9.5, color="#DC2626")
    ax_err2.tick_params(axis="y", labelcolor="#DC2626")
    ax_err2.set_ylim(0.0, max(max(force_vals) * 1.38, 120.0))

    # 针对每个点动态检查双轴归一化高度，高者标上方、低者标下方，彻底杜绝重叠
    y1_hi = ax_err.get_ylim()[1]
    y2_hi = ax_err2.get_ylim()[1]
    for i, (d_v, f_v, t_v) in enumerate(zip(dist_vals, force_vals, tilt_vals)):
        d_norm = d_v / y1_hi
        f_norm = f_v / y2_hi
        if d_norm >= f_norm:
            ax_err.annotate(
                f"{d_v:.2f}m (倾{t_v:.1f}°)",
                xy=(i, d_v),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#1E40AF",
            )
            ax_err2.annotate(
                f"{f_v:.0f}N",
                xy=(i, f_v),
                xytext=(0, -14),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=8.2,
                fontweight="bold",
                color="#991B1B",
            )
        else:
            ax_err.annotate(
                f"{d_v:.2f}m (倾{t_v:.1f}°)",
                xy=(i, d_v),
                xytext=(0, -14),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=8.2,
                fontweight="bold",
                color="#1E40AF",
            )
            ax_err2.annotate(
                f"{f_v:.0f}N",
                xy=(i, f_v),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#991B1B",
            )

    ax_err.set_xticks(x_idx)
    ax_err.set_xticklabels([lbl for _, lbl, _, _ in conditions], fontsize=9)
    ax_err.set_xlim(-0.45, len(conditions) - 0.55)
    ax_err.set_title("(c) 海况升级后的终端误差、最大倾角与撞击风险退化", fontsize=11, fontweight="bold", pad=8)
    ax_err.grid(True, linestyle=":", alpha=0.6)
    lines = ln1 + ln2
    ax_err.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8.5, framealpha=0.92)

    fig.suptitle(
        "静水 PPO 基线在 6-DOF 波浪 + 湿垃圾随机化下的抗浪压力测试（证明非对称特权学习的必要性）",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.055, right=0.935, top=0.91, bottom=0.085)
    for p in save_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=100)
    plt.close(fig)
    return stats


def benchmark_wave_env_throughput(steps: int = 1000) -> float:
    """实测开启 6-DOF 波浪 + 湿垃圾晃荡 DR + 传感器噪声后的单环境控制步吞吐率 (ctrl-steps/s)。"""
    env = USVBerthingEnv(
        curriculum_stage="wave_moderate",
        domain_randomization=True,
        sensor_noise=True,
        history_len=8,
    )
    try:
        env.reset(seed=42)
        act = np.array([0.3, 0.3], dtype=np.float32)
        t0 = time.perf_counter()
        for _ in range(steps):
            _, _, term, trunc, _ = env.step(act)
            if term or trunc:
                env.reset()
        dt = time.perf_counter() - t0
        return steps / dt
    finally:
        env.close()


def main() -> None:
    import sys

    reuse_report = "--reuse-report" in sys.argv
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "wave_validation_report.json"
    fig1_paths = [
        OUT_DIR / "wave_and_sloshing_sea_trials.png",
        ARTIFACT_DIR / "wave_and_sloshing_sea_trials.png",
    ]
    fig2_paths = [
        OUT_DIR / "calm_ppo_wave_stress_test.png",
        ARTIFACT_DIR / "calm_ppo_wave_stress_test.png",
    ]

    print("[1/3] Running 6-DOF wave & wet-cargo FSE sloshing sea trials...", flush=True)
    sea_summary = generate_sea_trials_figure(fig1_paths)

    actor_path = marine_visdock.PROJECT_ROOT / "runs" / "calm_ppo_baseline_v2" / "best_actor.pt"
    cached_stress = None
    cached_sps = None
    if reuse_report and report_path.exists():
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        cached_stress = prev.get("calm_ppo_stress_test")
        cached_sps = prev.get("wave_env_single_sps")

    print(f"[2/3] Running calm PPO stress test across 4 sea states ({actor_path})...", flush=True)
    stress_summary = run_calm_ppo_stress_test(
        actor_path, fig2_paths, num_episodes=30, cached_stats=cached_stress
    )

    if cached_sps is not None:
        sps = float(cached_sps)
    else:
        print("[3/3] Benchmarking upgraded wave+sloshing+noise env throughput...", flush=True)
        sps = benchmark_wave_env_throughput(1000)

    report = {
        "sea_trials": sea_summary,
        "calm_ppo_stress_test": stress_summary,
        "wave_env_single_sps": round(sps, 1),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[DONE] Single wave+DR+noise env throughput: {sps:.1f} ctrl-steps/s", flush=True)
    for sea, s in stress_summary.items():
        print(
            f"  - {sea:8s}: SR={s['success_rate']*100:5.1f}% | Crash/OOB={s['crash_rate']*100:5.1f}% | "
            f"Timeout={s['timeout_rate']*100:5.1f}% | Dist={s['mean_final_dist_m']:.2f}m | "
            f"PeakF={s['mean_peak_force_n']:.1f}N | PeakTilt={s['mean_peak_tilt_deg']:.1f}deg",
            flush=True,
        )
    print(f"Report saved to: {report_path}", flush=True)


if __name__ == "__main__":
    main()
