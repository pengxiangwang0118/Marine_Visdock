"""6-DOF 随机波浪、湿垃圾类自由液面晃荡海试验证与静水 PPO 抗浪压力测试脚本。

产出两张 IEEE T-RO / Ocean Engineering 顶刊规范 16:9 高清图（2400×1350, 150 DPI, 纯白底）：
  1. wave_and_sloshing_sea_trials.png:
       (a) JONSWAP 短峰方向波面高程等高线与统计有效波高核验；
       (b) 顶浪与横浪 6-DOF 摇荡方向性响应对比；
       (c) 满载 80 kg 湿垃圾类自由液面效应（FSE + 晃荡 + 偏载）耦合对比；
       (d) 分级海况 12 s 无推力波流耦合漂移轨迹对比。
  2. calm_ppo_wave_stress_test.png:
       加载静水基线 Actor，在四级海况下展示同起点靠泊轨迹漂偏、含 Wilson 95% 置信区间的
       批量统计退化与终端误差/峰值撞击力恶化规律。
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import matplotlib

matplotlib.use("Agg")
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
from marine_visdock.viz import (
    PUB_COLORS,
    add_wave_vector_inset,
    apply_pub_style,
    draw_catamaran_hull,
    draw_harbor_plan,
    marine_wave_cmap,
    set_panel_title,
    style_ax,
    style_twin_ax,
    wilson_ci,
)

XML_PATH = str(marine_visdock.ASSETS_DIR / "usv_berthing.xml")
ARTIFACT_DIR = Path(
    r"C:\Users\wangp\.gemini\antigravity\brain\0d2f9055-efce-4ba6-b670-226e0b3a7fd7"
)
OUT_DIR = marine_visdock.PROJECT_ROOT / "runs" / "physics_checks" / "wave_validation"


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
    """绘制顶刊规范 16:9 (2400×1350) 2×2 波浪与湿垃圾自由液面海试验证图。"""
    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.0), dpi=150, facecolor="#FFFFFF")

    # ---- (a) JONSWAP 短峰方向波面高程等高线（纵横比精准匹配子图，零侧边空洞） ----
    ax = axes[0, 0]
    wave_vis = build_wave_current_field(
        "moderate",
        rng=np.random.default_rng(42),
        overrides={"hs_m": 0.28, "tp_s": 3.0, "wave_dir_deg": 65.0, "dir_spreading_deg": 15.0},
    )
    xs = np.linspace(-7.6, 3.6, 180)
    ys = np.linspace(-3.3, 3.3, 120)
    xx, yy = np.meshgrid(xs, ys)
    eta_grid = wave_vis.surface_elevation(xx, yy, 4.0)
    eta_t = [wave_vis.surface_elevation(0.0, 0.0, t) for t in np.linspace(0.0, 120.0, 1200)]
    hs_est = 4.0 * float(np.std(eta_t))

    cmap_wave = marine_wave_cmap()
    levels = np.linspace(-0.18, 0.18, 25)
    cf = ax.contourf(xx, yy, eta_grid, levels=levels, cmap=cmap_wave, extend="both")
    ax.contour(xx, yy, eta_grid, levels=levels[::3], colors="#1F2937", linewidths=0.35, alpha=0.32)
    cbar = fig.colorbar(cf, ax=ax, fraction=0.042, pad=0.025)
    cbar.set_label(r"波面高程 $\eta$ (m)", fontsize=9.2)
    cbar.ax.tick_params(labelsize=8.5, direction="in")
    cbar.outline.set_linewidth(0.7)

    # 真实比例双体船廓线与克制波向矢量
    draw_catamaran_hull(
        ax, 0.0, 0.0, 0.0, color="#1F2937", alpha=0.72, edgecolor="#FFFFFF", lw=1.0, zorder=6
    )
    ax.text(0.0, -1.05, r"$2.00\ \mathrm{m} \times 1.08\ \mathrm{m}$ 船体尺度", fontsize=8.3, color="#111827", ha="center", va="top")
    ax.annotate(
        "",
        xy=(-4.7, 2.35),
        xytext=(-6.3, 0.75),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color="#111827", lw=1.6),
    )
    ax.text(-6.95, 2.52, r"主浪向 $65^\circ$ (短峰 $\pm 15^\circ$)", fontsize=8.5, color="#111827")

    style_ax(ax, grid_axis=None, box=True)
    ax.set_xlabel(r"世界坐标 $X$ (m)")
    ax.set_ylabel(r"世界坐标 $Y$ (m)")
    ax.set_aspect("equal", adjustable="box")
    set_panel_title(
        ax,
        "(a)",
        rf"JONSWAP 方向波场 ($H_s=0.28\ \mathrm{{m}},\ T_p=3.0\ \mathrm{{s}},\ 4\sigma={hs_est:.3f}\ \mathrm{{m}}$)",
    )

    # ---- (b) 顶浪 vs 横浪 6-DOF 方向性摇荡对比 ----
    ax = axes[0, 1]
    style_ax(ax)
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
    ax.axhline(0.0, color=PUB_COLORS["muted"], lw=0.75)
    ax.plot(
        beam_s["t"], beam_s["roll_deg"], color=PUB_COLORS["crimson"], lw=1.95,
        label=rf"横浪 $90^\circ$ 横摇 $\varphi$ (峰 {beam_m['max_roll_deg']:.1f}°)",
    )
    ax.plot(
        head_s["t"], head_s["pitch_deg"], color=PUB_COLORS["navy"], lw=1.90,
        label=rf"顶浪 $180^\circ$ 纵摇 $\theta$ (峰 {head_m['max_pitch_deg']:.1f}°)",
    )
    ax.plot(
        head_s["t"], head_s["roll_deg"], color=PUB_COLORS["muted"], lw=1.35, ls="--",
        label=rf"顶浪 $180^\circ$ 横摇 $\varphi$ (峰 {head_m['max_roll_deg']:.2f}°)",
    )
    ax.set_xlabel("时间 $t$ (s)")
    ax.set_ylabel("摇荡倾角 (°)")
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(-6.5, 9.5)
    ax.legend(loc="upper right", frameon=True)
    set_panel_title(ax, "(b)", r"顶浪与横浪 6-DOF 摇荡方向性响应 ($H_s=0.28\ \mathrm{m},\ T_p=2.8\ \mathrm{s}$)")

    # ---- (c) 满载湿垃圾类自由液面效应（FSE + 晃荡 + 偏载）对比 ----
    ax = axes[1, 0]
    style_ax(ax, twin_right=True)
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
    ax.axhline(0.0, color=PUB_COLORS["muted"], lw=0.75)
    l1 = ax.plot(
        rigid_s["t"], rigid_s["roll_deg"], color=PUB_COLORS["slate"], lw=1.55, ls="--",
        label=rf"固死载荷 ($GM_T={rigid_m['gm_t_eff']:.2f}\ \mathrm{{m}}$, 峰 {rigid_m['max_roll_deg']:.1f}°)",
    )
    l2 = ax.plot(
        wet_s["t"], wet_s["roll_deg"], color=PUB_COLORS["ochre"], lw=2.0,
        label=rf"湿垃圾 FSE+偏载 ($\Delta GM_T=-{wet_m['fse_ratio_pct']:.1f}\%$, 峰 {wet_m['max_roll_deg']:.1f}°)",
    )
    ax.set_xlabel("时间 $t$ (s)")
    ax.set_ylabel(r"横摇角 $\varphi$ (°)")
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(-9.5, 11.8)

    ax2 = ax.twinx()
    style_twin_ax(ax2, PUB_COLORS["teal"])
    l3 = ax2.plot(
        wet_s["t"], wet_s["slosh_y"] * 100.0, color=PUB_COLORS["teal"], lw=1.55, alpha=0.88,
        label=r"横向晃荡位移 $\eta_{s,y}$ (cm)",
    )
    ax2.set_ylabel(r"湿垃圾横向晃荡位移 $\eta_{s,y}$ (cm)")
    ax2.set_ylim(-11.5, 14.5)

    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", frameon=True)
    set_panel_title(ax, "(c)", rf"满载 80 kg 湿垃圾自由液面晃荡耦合 ($\Delta z={wet_m['eq_z_m']*100:+.1f}\ \mathrm{{cm}}$)")

    # ---- (d) 分级海况 12 s 无推力波流耦合漂移轨迹对比 ----
    ax = axes[1, 1]
    style_ax(ax)
    sea_specs = [
        ("calm", r"0 级静水 ($H_s=0$)", PUB_COLORS["slate"], {"wave_dir_deg": 70.0, "current_dir_deg": 70.0}),
        ("mild", r"1 级微浪 ($H_s=0.12\ \mathrm{m},\ U_c=0.10\ \mathrm{m/s}$)", PUB_COLORS["teal"], {"hs_m": 0.12, "tp_s": 2.5, "wave_dir_deg": 70.0, "current_speed_mps": 0.10, "current_dir_deg": 70.0}),
        ("moderate", r"2 级中浪 ($H_s=0.25\ \mathrm{m},\ U_c=0.22\ \mathrm{m/s}$)", PUB_COLORS["ochre"], {"hs_m": 0.25, "tp_s": 3.0, "wave_dir_deg": 70.0, "current_speed_mps": 0.22, "current_dir_deg": 70.0}),
        ("rough", r"3 级大浪 ($H_s=0.40\ \mathrm{m},\ U_c=0.35\ \mathrm{m/s}$)", PUB_COLORS["crimson"], {"hs_m": 0.40, "tp_s": 3.5, "wave_dir_deg": 70.0, "current_speed_mps": 0.35, "current_dir_deg": 70.0}),
    ]
    drift_summary: dict[str, dict[str, float]] = {}
    for sea_name, label, color, ov in sea_specs:
        s_d, m_d = _run_open_loop_wave(sea_name, duration_s=12.0, seed=55, wave_overrides=ov)
        drift_summary[sea_name] = m_d
        ax.plot(
            s_d["x"], s_d["y"], color=color, lw=2.0,
            label=f"{label}: 漂移 {m_d['drift_m']:.2f} m",
        )
        ax.scatter(
            s_d["x"][-1], s_d["y"][-1], color="#FFFFFF", edgecolor=color, s=42, lw=1.6, zorder=6
        )

    ax.scatter(-6.0, 0.0, color=PUB_COLORS["navy"], s=52, marker="s", zorder=7, label=r"初始位置 $(-6.0,\ 0.0)$")
    ax.annotate(
        "",
        xy=(-5.65, 2.45),
        xytext=(-6.25, 0.70),
        arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.36", color=PUB_COLORS["slate"], lw=1.35, ls="--"),
    )
    ax.text(-6.45, 2.65, r"$70^\circ$ 波流方向", fontsize=8.4, color="#374151")
    ax.set_xlabel(r"世界坐标 $X$ (m)")
    ax.set_ylabel(r"世界坐标 $Y$ (m)")
    ax.set_xlim(-6.7, -1.6)
    ax.set_ylim(-0.5, 6.7)
    ax.legend(loc="lower right", frameon=True, fontsize=8.0)
    set_panel_title(ax, "(d)", "分级海况 12 s 无推力波流耦合漂移轨迹")

    fig.subplots_adjust(left=0.055, right=0.955, top=0.945, bottom=0.075, wspace=0.24, hspace=0.31)
    for p in save_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)
    plt.close(fig)

    return {
        "head_sea": head_m,
        "beam_sea": beam_m,
        "full_rigid": rigid_m,
        "full_wet_fse": wet_m,
        "drift_by_sea": drift_summary,
        "hs_est_120s": hs_est,
    }


def run_calm_ppo_stress_test(
    actor_path: Path,
    save_paths: list[Path],
    num_episodes: int = 30,
    cached_stats: dict[str, dict[str, float]] | None = None,
) -> dict[str, dict[str, float]]:
    """加载静水基线 Actor，在四级海况下跑批量压测并绘制顶刊 16:9 诊断图。"""
    apply_pub_style()
    actor, _ = load_standalone_actor(actor_path, device="cpu")
    use_legacy_19d = actor.obs_dim == 19

    conditions = [
        ("calm", "静水基准\n(0 级)", False, PUB_COLORS["teal"]),
        ("mild", "1 级微浪\n+ 湿垃圾 DR", True, PUB_COLORS["steel"]),
        ("moderate", "2 级中浪\n+ 湿垃圾 DR", True, PUB_COLORS["ochre"]),
        ("rough", "3 级大浪\n+ 湿垃圾 DR", True, PUB_COLORS["crimson"]),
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
            succ = crash = timeout = oob = capsize = 0
            final_dists: list[float] = []
            peak_forces: list[float] = []
            peak_tilts: list[float] = []
            try:
                for ep in range(num_episodes):
                    obs, info = env.reset(seed=2000 + ep)
                    terminated = truncated = False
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

    # 2. 同起点 (-6.0, -1.6, +20°) 下的典型靠泊轨迹对比（固定 80° 横斜浪流）
    demo_trajs: dict[str, dict[str, object]] = {}
    fixed_opts_base = {
        "init_pos": (-6.0, -1.6),
        "init_yaw": float(np.deg2rad(20.0)),
        "init_vel_body": np.array([0.15, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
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
            terminated = truncated = False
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

    # 3. 绘制顶刊规范 16:9 (2400×1350, 150 DPI, 纯白底)
    fig = plt.figure(figsize=(16.0, 9.0), dpi=150, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.16, 1.0], height_ratios=[1.0, 1.0], wspace=0.25, hspace=0.35)

    # (a) 左侧大图：工程海图风格跨海况轨迹对比
    ax_traj = fig.add_subplot(gs[:, 0])
    draw_harbor_plan(ax_traj)
    draw_catamaran_hull(
        ax_traj, -6.0, -1.6, float(np.deg2rad(20.0)), color=PUB_COLORS["slate"], alpha=0.26, lw=0.9
    )
    event_cn = {
        "success": "停稳",
        "dock_crash": "撞墙",
        "fender_crash": "撞护舷",
        "timeout": "超时",
        "out_of_bounds": "越界",
        "capsize": "倾覆",
    }
    lstyles = ["-", "--", "-.", ":"]
    for idx, (sea_name, label, _, color) in enumerate(conditions):
        tr = demo_trajs[sea_name]
        ev_str = event_cn.get(str(tr["event"]), str(tr["event"]))
        short_name = label.split("\n")[0]
        ax_traj.plot(
            tr["x"], tr["y"], color=color, ls=lstyles[idx], lw=2.15, zorder=5,
            label=f"{short_name} ({ev_str}, $d={tr['dist_m']:.2f}$ m, $F_{{\\max}}={tr['max_force_n']:.0f}$ N)",
        )
        ax_traj.scatter(
            tr["x"][-1], tr["y"][-1], facecolor="#FFFFFF", edgecolor=color, s=46, lw=1.6, zorder=7
        )

    add_wave_vector_inset(
        ax_traj, -5.85, 1.65, 80.0, r"$80^\circ$ 横斜波浪与海流", length=1.45, color=PUB_COLORS["steel"]
    )
    style_ax(ax_traj, box=True)
    ax_traj.set_xlabel(r"世界坐标 $X$ (m)")
    ax_traj.set_ylabel(r"世界坐标 $Y$ (m)")
    ax_traj.set_xlim(-7.3, 2.75)
    ax_traj.set_ylim(-4.75, 4.75)
    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.legend(loc="lower left", frameon=True, fontsize=8.2)
    set_panel_title(ax_traj, "(a)", "静水基线 PPO 跨海况同起点靠泊轨迹漂偏")

    # (b) 右上：四海况批量统计柱状图（含 Wilson 95% 置信区间）
    ax_bar = fig.add_subplot(gs[0, 1])
    style_ax(ax_bar, grid_axis="y", minor_x=False)
    x_idx = np.arange(len(conditions))
    w = 0.25
    n_ep = int(stats[conditions[0][0]].get("episodes", num_episodes))

    def _rates_and_ci(field: str) -> tuple[list[float], np.ndarray]:
        vals, lo_e, hi_e = [], [], []
        for s, _, _, _ in conditions:
            p = float(stats[s][field])
            k = int(round(p * n_ep))
            _, el, eh = wilson_ci(k, n_ep)
            vals.append(p * 100.0)
            lo_e.append(el * 100.0)
            hi_e.append(eh * 100.0)
        return vals, np.array([lo_e, hi_e])

    sr_v, sr_ci = _rates_and_ci("success_rate")
    cr_v, cr_ci = _rates_and_ci("crash_rate")
    to_v, to_ci = _rates_and_ci("timeout_rate")

    err_kw = dict(ecolor="#374151", elinewidth=0.95, capsize=2.6, capthick=0.85)
    b1 = ax_bar.bar(x_idx - w, sr_v, width=w * 0.92, yerr=sr_ci, error_kw=err_kw, color=PUB_COLORS["teal"], edgecolor="#1F2937", lw=0.5, label="靠泊成功率")
    b2 = ax_bar.bar(x_idx, cr_v, width=w * 0.92, yerr=cr_ci, error_kw=err_kw, color=PUB_COLORS["crimson"], edgecolor="#1F2937", lw=0.5, label="碰撞 / 失控率")
    b3 = ax_bar.bar(x_idx + w, to_v, width=w * 0.92, yerr=to_ci, error_kw=err_kw, color=PUB_COLORS["ochre"], edgecolor="#1F2937", lw=0.5, label="漂偏超时率")

    for bars, ci_arr in ((b1, sr_ci), (b2, cr_ci), (b3, to_ci)):
        for idx_b, rect in enumerate(bars):
            h = rect.get_height()
            if h >= 1.0:
                ax_bar.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    h + ci_arr[1, idx_b] + 2.2,
                    f"{h:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color="#1F2937",
                )

    ax_bar.set_xticks(x_idx)
    ax_bar.set_xticklabels([lbl for _, lbl, _, _ in conditions], fontsize=8.8)
    ax_bar.set_ylim(0, 118)
    ax_bar.set_ylabel("回合比例 (%)")
    ax_bar.legend(loc="upper center", ncol=3, frameon=False, fontsize=8.4)
    set_panel_title(ax_bar, "(b)", rf"静水基线跨海况统计退化 ($N={n_ep}$ / 海况, Wilson 95% CI)")

    # (c) 右下：终端位置误差与峰值接触力退化
    ax_err = fig.add_subplot(gs[1, 1])
    style_ax(ax_err, twin_right=True, minor_x=False)
    dist_vals = [stats[s]["mean_final_dist_m"] for s, _, _, _ in conditions]
    force_vals = [stats[s]["mean_peak_force_n"] for s, _, _, _ in conditions]
    tilt_vals = [stats[s]["mean_peak_tilt_deg"] for s, _, _, _ in conditions]

    ln1 = ax_err.plot(
        x_idx, dist_vals, marker="o", ms=5.8, mfc="#FFFFFF", mew=1.7, lw=2.0,
        color=PUB_COLORS["navy"], label="平均终端距离误差 $d$ (m)",
    )
    ax_err.set_ylabel("平均终端距离误差 $d$ (m)", color=PUB_COLORS["navy"])
    ax_err.tick_params(axis="y", colors=PUB_COLORS["navy"])
    ax_err.set_ylim(0.0, max(dist_vals) * 1.48 + 0.35)

    ax_err2 = ax_err.twinx()
    style_twin_ax(ax_err2, PUB_COLORS["crimson"])
    ln2 = ax_err2.plot(
        x_idx, force_vals, marker="s", ms=5.5, mfc="#FFFFFF", mew=1.6, lw=1.9, ls="--",
        color=PUB_COLORS["crimson"], label=r"平均峰值接触力 $F_{\max}$ (N)",
    )
    ax_err2.set_ylabel(r"平均峰值接触力 $F_{\max}$ (N)")
    ax_err2.set_ylim(0.0, max(max(force_vals) * 1.38, 120.0))

    y1_hi = ax_err.get_ylim()[1]
    y2_hi = ax_err2.get_ylim()[1]
    for i, (d_v, f_v, t_v) in enumerate(zip(dist_vals, force_vals, tilt_vals)):
        d_high = (d_v / y1_hi) >= (f_v / y2_hi)
        ax_err.annotate(
            f"{d_v:.2f} m ({t_v:.1f}°)",
            xy=(i, d_v),
            xytext=(0, 9 if d_high else -13),
            textcoords="offset points",
            ha="center",
            va="bottom" if d_high else "top",
            fontsize=8.0,
            color=PUB_COLORS["navy"],
        )
        ax_err2.annotate(
            f"{f_v:.0f} N",
            xy=(i, f_v),
            xytext=(0, -13 if d_high else 9),
            textcoords="offset points",
            ha="center",
            va="top" if d_high else "bottom",
            fontsize=8.0,
            color=PUB_COLORS["crimson"],
        )

    ax_err.set_xticks(x_idx)
    ax_err.set_xticklabels([lbl for _, lbl, _, _ in conditions], fontsize=8.8)
    ax_err.set_xlim(-0.45, len(conditions) - 0.55)
    lines = ln1 + ln2
    ax_err.legend(lines, [ln.get_label() for ln in lines], loc="upper left", frameon=True, fontsize=8.3)
    set_panel_title(ax_err, "(c)", "终端靠泊精度、最大摇荡倾角与峰值接触力退化")

    fig.subplots_adjust(left=0.055, right=0.935, top=0.940, bottom=0.085)
    for p in save_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)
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

    actor_path = marine_visdock.PROJECT_ROOT / "runs" / "models" / "seed42" / "ppo_calm" / "best_actor.pt"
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
