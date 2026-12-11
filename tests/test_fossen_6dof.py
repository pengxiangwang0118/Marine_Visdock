"""模块一 6-DOF Fossen 浮力、水动力、推进器滞后与护舷接触力物理单元测试。"""

from pathlib import Path
import mujoco
import numpy as np
import pytest
import yaml

import marine_visdock
from marine_visdock.physics import (
    Fossen6DOFHydrodynamics,
    build_otter_params,
    read_berth_contacts,
)
from marine_visdock.physics.params import load_raw_physics_config


XML_PATH = str(marine_visdock.ASSETS_DIR / "usv_berthing.xml")


def _make_sim(randomize: bool = False, seed: int = 42):
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    params = build_otter_params(randomize=randomize, rng=np.random.default_rng(seed))
    hydro = Fossen6DOFHydrodynamics(params)
    hydro.sync_to_mujoco(model)
    return model, data, params, hydro


def test_quiet_water_equilibrium_floats_without_drift() -> None:
    """静水零推力下船体应稳稳浮在 z = 0，5 秒内无下沉、无侧翻、无漂移。"""
    model, data, _, hydro = _make_sim()
    hydro.reset(model, data, pos_xyz=(-6.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0))

    cmd = np.zeros(2)
    for _ in range(500):  # 5.0 s
        st = hydro.step(model, data, cmd)

    assert abs(st.pos_world[0] - (-6.0)) < 1e-4
    assert abs(st.pos_world[1]) < 1e-4
    assert abs(st.pos_world[2]) < 1e-3
    assert st.max_tilt_deg < 0.05


def test_heave_and_roll_free_decay_stability() -> None:
    """从 z=+0.12 m、横摇 +15° 释放，应按 Fossen 静水回复平滑衰减回平衡态。"""
    model, data, _, hydro = _make_sim()
    hydro.reset(
        model,
        data,
        pos_xyz=(-6.0, 0.0, 0.12),
        rpy=(np.deg2rad(15.0), np.deg2rad(-6.0), 0.0),
    )

    cmd = np.zeros(2)
    max_tilt_seen = 0.0
    for _ in range(400):  # 4.0 s
        st = hydro.step(model, data, cmd)
        max_tilt_seen = max(max_tilt_seen, st.max_tilt_deg)

    assert max_tilt_seen < 20.0, f"Unexpected instability: max_tilt={max_tilt_seen}"
    assert abs(st.pos_world[2]) < 0.005
    assert st.max_tilt_deg < 0.5


def test_straight_surge_acceleration_and_coast_down() -> None:
    """双桨满前推直航应达到合理 Otter 航速（2.2~3.1 m/s）且无偏航，停桨后平稳减速。"""
    model, data, params, hydro = _make_sim()
    hydro.reset(model, data, pos_xyz=(-15.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0))

    full_fwd = np.array([params.max_forward_thrust, params.max_forward_thrust])
    for _ in range(600):  # 6.0 s 全速加速
        st_cruise = hydro.step(model, data, full_fwd)

    u_cruise = float(st_cruise.vel_body[0])
    assert 2.1 < u_cruise < 3.15, f"Unrealistic cruise speed: {u_cruise:.3f} m/s"
    assert abs(st_cruise.pos_world[1]) < 0.02, "Straight run should not drift laterally"
    assert abs(st_cruise.euler_rpy[2]) < 0.02, "Straight run should not yaw"
    assert st_cruise.max_tilt_deg < 4.0, f"Excessive pitch trim at full throttle: {st_cruise.max_tilt_deg:.2f} deg"

    # 停桨滑行 6 秒，速度应平稳衰减至不足原航速的 15%
    zero = np.zeros(2)
    for _ in range(600):
        st_coast = hydro.step(model, data, zero)
    assert st_coast.vel_body[0] < 0.15 * u_cruise


def test_differential_thrust_turning_direction_and_lag() -> None:
    """左桨倒车 + 右桨前进应产生逆时针（左转 r > 0）原地转向，且推力体现一阶滞后。"""
    model, data, _, hydro = _make_sim()
    hydro.reset(model, data, pos_xyz=(-8.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0))

    cmd = np.array([-40.0, 40.0])  # 右推 > 左推 -> 逆时针左转 (r > 0)
    st_first = hydro.step(model, data, cmd)
    # 1 步 (0.01 s) 与时间常数 0.10 s 下，实际推力应远未瞬时跳满
    assert abs(st_first.thrust_actual[1]) < 10.0

    for _ in range(300):  # 3.0 s
        st_turn = hydro.step(model, data, cmd)

    # Fossen otter.py 精确解析稳态转首速率约 0.223 rad/s (~12.8 deg/s)
    assert 0.20 < st_turn.vel_body[5] < 0.26, f"Unexpected CCW yaw rate: {st_turn.vel_body[5]}"
    assert st_turn.euler_rpy[2] > 0.4


def test_steady_lateral_current_drifts_boat_downstream() -> None:
    """在 +Y 方向 0.5 m/s 定常横流下，无推力船体应被平稳推向 +Y 方向。"""
    model, data, _, hydro = _make_sim()
    hydro.reset(model, data, pos_xyz=(-8.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0))

    current = np.array([0.0, 0.5, 0.0])
    for _ in range(400):  # 4.0 s
        st = hydro.step(model, data, np.zeros(2), current_vel_world=current)

    assert st.pos_world[1] > 1.0
    assert 0.35 < st.vel_body[1] < 0.55


def test_gentle_fender_contact_reads_clean_normal_force() -> None:
    """从无碰撞开阔水域低速斜向轻触左侧橡胶护舷，应读出安全范围内的弹性力且不穿混凝土。"""
    model, data, params, hydro = _make_sim()
    # 起点位于泊位偏左但不接触护舷（先断言初始 ncon == 0）
    hydro.reset(model, data, pos_xyz=(-0.65, 0.22, 0.0), rpy=(0.0, 0.0, np.deg2rad(12.0)))
    assert data.ncon == 0, f"Initial test pose must be contact-free, got ncon={data.ncon}"

    peak_fender_f = 0.0
    peak_dock_f = 0.0
    max_tilt = 0.0
    cmd = np.array([5.0, 9.5])  # 轻柔靠泊推力（进近航速约 0.16 m/s）
    for _ in range(450):  # 4.5 s
        st = hydro.step(model, data, cmd)
        con = read_berth_contacts(model, data)
        peak_fender_f = max(peak_fender_f, con.fender_normal_force)
        peak_dock_f = max(peak_dock_f, con.dock_normal_force)
        max_tilt = max(max_tilt, st.max_tilt_deg)

    assert peak_fender_f > 5.0, f"Expected positive fender touch force, got {peak_fender_f}"
    assert peak_fender_f < params.safe_contact_force_n, (
        f"Gentle touch exceeded safe limit ({params.safe_contact_force_n} N): {peak_fender_f:.1f} N"
    )
    assert peak_dock_f == 0.0, f"Gentle fender touch should not penetrate concrete dock: {peak_dock_f}"
    assert max_tilt < 5.0, f"Boat tilted excessively on gentle fender touch: {max_tilt} deg"


def test_domain_randomization_sampling_and_privileged_vector() -> None:
    """域随机化采样出的质量与阻尼应在配置区间内，且同步到 MuJoCo 不报错。"""
    model, data, params, hydro = _make_sim(randomize=True, seed=123)
    assert 55.0 <= params.total_mass <= 83.0
    assert 0.75 <= params.linear_damping_scale <= 1.40
    priv = params.privileged_vector()
    assert priv.shape == (8,)
    assert np.all(np.isfinite(priv))
    hydro.reset(model, data, pos_xyz=(-6.0, 0.0, params.equilibrium_z))
    st = hydro.step(model, data, np.array([30.0, 30.0]))
    assert np.all(np.isfinite(st.vel_body))


def test_payload_draft_sink_and_added_mass_scaling() -> None:
    """满载 25 kg 垃圾相比空载 0 kg 应真实吃水下沉、重心抬高、横荡附加质量增大。"""
    p_empty = build_otter_params(randomize=False, overrides={"payload_mass": 0.0})
    p_full = build_otter_params(randomize=False, overrides={"payload_mass": 25.0})

    assert p_full.draft > p_empty.draft + 0.05
    assert p_full.equilibrium_z < p_empty.equilibrium_z - 0.05
    assert p_full.cg_z > p_empty.cg_z
    assert p_full.added_mass_trans[1] > 1.35 * p_empty.added_mass_trans[1]

    # 验证满载船在水面自由静置后会稳定下沉停在自身平衡水线 equilibrium_z
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    hydro = Fossen6DOFHydrodynamics(p_full)
    hydro.sync_to_mujoco(model)
    hydro.reset(model, data, pos_xyz=(-6.0, 0.0, 0.0))
    for _ in range(400):
        st = hydro.step(model, data, np.zeros(2))
    assert abs(st.pos_world[2] - p_full.equilibrium_z) < 0.004


def test_free_surface_effect_sloshing_and_lateral_list() -> None:
    """湿垃圾自由液面应严格折减 GM，横摇时激发晃荡位移，横向偏载应产生稳态静横倾。"""
    p_rigid = build_otter_params(
        randomize=False, overrides={"payload_mass": 20.0, "fse_factor": 0.0}
    )
    p_wet = build_otter_params(
        randomize=False, overrides={"payload_mass": 20.0, "fse_factor": 0.75}
    )
    sm_rigid = p_rigid.stability_metrics
    sm_wet = p_wet.stability_metrics
    assert sm_wet["gm_t_eff"] < sm_rigid["gm_t_eff"] - 0.05
    assert sm_wet["gm_l_eff"] < sm_rigid["gm_l_eff"] - 0.15

    # 横摇释放时晃荡振子应产生明显横向滑移并衰减回零
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    hydro = Fossen6DOFHydrodynamics(p_wet)
    hydro.sync_to_mujoco(model)
    hydro.reset(
        model,
        data,
        pos_xyz=(-6.0, 0.0, p_wet.equilibrium_z),
        rpy=(np.deg2rad(12.0), 0.0, 0.0),
    )
    peak_slosh = 0.0
    for _ in range(400):
        st = hydro.step(model, data, np.zeros(2))
        peak_slosh = max(peak_slosh, abs(float(st.slosh_disp[1])))
    assert peak_slosh > 0.04, f"Expected noticeable cargo slosh displacement, got {peak_slosh}"
    assert abs(float(st.slosh_disp[1])) < 0.01

    # 横向偏载 cg_y = +0.025 m（偏左舷）应在 FLU 系产生稳态左倾（roll < 0）
    p_list = build_otter_params(
        randomize=False, overrides={"payload_mass": 20.0, "cg_y": 0.025, "fse_factor": 0.5}
    )
    hydro.update_params(p_list, model)
    hydro.reset(model, data, pos_xyz=(-6.0, 0.0, p_list.equilibrium_z))
    for _ in range(500):
        st_list = hydro.step(model, data, np.zeros(2))
    roll_deg = float(np.rad2deg(st_list.euler_rpy[0]))
    assert -2.5 < roll_deg < -0.4, f"Expected port static list roll < 0, got {roll_deg:.2f} deg"


def test_munk_moment_acts_during_oblique_motion() -> None:
    """斜航（u > 0, v > 0）下由于横荡附加质量远大于纵荡，Munk 力矩应诱发顺时针右转偏航 (r < 0)。"""
    model, data, _, hydro = _make_sim()
    hydro.reset(
        model,
        data,
        pos_xyz=(-8.0, 0.0, 0.0),
        rpy=(0.0, 0.0, 0.0),
        vel_body_6dof=np.array([1.2, 0.6, 0.0, 0.0, 0.0, 0.0]),
    )
    for _ in range(15):  # 0.15 s 瞬态响应足以清晰显现 Munk 偏转角速度
        st = hydro.step(model, data, np.zeros(2))
    assert st.vel_body[5] < -0.02, f"Expected negative yaw rate from Munk moment, got {st.vel_body[5]}"


def test_quad_damping_decoupled_from_linear_scale() -> None:
    """d_pp/d_qq/d_rr 必须与 linear_damping_scale 无关且严格随 quad_damping_scale 线性缩放。"""
    p_base = build_otter_params(
        randomize=False, overrides={"linear_damping_scale": 1.0, "quad_damping_scale": 1.0}
    )
    p_lin = build_otter_params(
        randomize=False, overrides={"linear_damping_scale": 1.4, "quad_damping_scale": 1.0}
    )
    p_quad = build_otter_params(
        randomize=False, overrides={"linear_damping_scale": 1.4, "quad_damping_scale": 1.35}
    )

    assert np.allclose(p_lin.quad_damping_6dof, p_base.quad_damping_6dof, rtol=1e-12, atol=1e-12)
    assert np.allclose(
        p_quad.quad_damping_6dof, p_base.quad_damping_6dof * 1.35, rtol=1e-12, atol=1e-12
    )


def test_nested_dr_scale_empty_payload_cg_and_overrides(tmp_path: Path) -> None:
    """验证 dr_scale 嵌套区间、dr_scale=0 精确标称值、空载 CG 缩至 20% 以及 overrides 最高优先级。"""
    with pytest.raises(ValueError):
        build_otter_params(randomize=True, dr_scale=-0.05)
    with pytest.raises(ValueError):
        build_otter_params(randomize=True, dr_scale=1.1)

    p_nom = build_otter_params(randomize=False)
    p_zero = build_otter_params(randomize=True, rng=np.random.default_rng(7), dr_scale=0.0)
    assert p_zero.payload_mass == pytest.approx(p_nom.payload_mass)
    assert p_zero.cg_x == pytest.approx(p_nom.cg_x)
    assert p_zero.cg_y == pytest.approx(p_nom.cg_y)
    assert p_zero.fse_factor == pytest.approx(p_nom.fse_factor)
    assert p_zero.slosh_mass_ratio == pytest.approx(p_nom.slosh_mass_ratio)
    assert p_zero.linear_damping_scale == pytest.approx(1.0)
    assert p_zero.quad_damping_scale == pytest.approx(1.0)
    assert p_zero.thruster_gain == pytest.approx(1.0)
    assert p_zero.time_constant == pytest.approx(p_nom.time_constant)

    raw = load_raw_physics_config()
    dr = raw["domain_randomization"]
    tau_nom = float(raw["thrusters"]["time_constant"])
    for alpha in (0.25, 0.55, 0.85):
        rng = np.random.default_rng(100 + int(alpha * 100))
        for _ in range(40):
            p = build_otter_params(randomize=True, rng=rng, dr_scale=alpha)
            assert (10.0 + alpha * (dr["payload_mass_range_kg"][0] - 10.0)) - 1e-9 <= p.payload_mass <= (
                10.0 + alpha * (dr["payload_mass_range_kg"][1] - 10.0)
            ) + 1e-9
            assert abs(p.cg_x) <= alpha * abs(dr["cg_x_shift_range_m"][1]) + 1e-9
            assert abs(p.cg_y) <= alpha * abs(dr["cg_y_shift_range_m"][1]) + 1e-9
            assert (0.35 + alpha * (dr["fse_factor_range"][0] - 0.35)) - 1e-9 <= p.fse_factor <= (
                0.35 + alpha * (dr["fse_factor_range"][1] - 0.35)
            ) + 1e-9
            assert (
                0.45 + alpha * (dr["slosh_mass_ratio_range"][0] - 0.45)
            ) - 1e-9 <= p.slosh_mass_ratio <= (
                0.45 + alpha * (dr["slosh_mass_ratio_range"][1] - 0.45)
            ) + 1e-9
            assert (1.0 + alpha * (dr["linear_damping_scale"][0] - 1.0)) - 1e-9 <= p.linear_damping_scale <= (
                1.0 + alpha * (dr["linear_damping_scale"][1] - 1.0)
            ) + 1e-9
            assert (1.0 + alpha * (dr["quad_damping_scale"][0] - 1.0)) - 1e-9 <= p.quad_damping_scale <= (
                1.0 + alpha * (dr["quad_damping_scale"][1] - 1.0)
            ) + 1e-9
            assert (1.0 + alpha * (dr["thruster_gain_scale"][0] - 1.0)) - 1e-9 <= p.thruster_gain <= (
                1.0 + alpha * (dr["thruster_gain_scale"][1] - 1.0)
            ) + 1e-9
            lo_tau = tau_nom * (1.0 + alpha * (dr["thruster_tau_scale"][0] - 1.0))
            hi_tau = tau_nom * (1.0 + alpha * (dr["thruster_tau_scale"][1] - 1.0))
            assert lo_tau - 1e-9 <= p.time_constant <= hi_tau + 1e-9

    # 验证空载 (payload=0 kg) 时 cg_x/cg_y 缩放至 20% 制造/装配公差区间
    empty_cfg = dict(raw)
    empty_cfg["domain_randomization"] = dict(dr, payload_mass_range_kg=[0.0, 0.0])
    empty_yaml = tmp_path / "empty_payload.yaml"
    empty_yaml.write_text(yaml.safe_dump(empty_cfg), encoding="utf-8")
    rng_empty = np.random.default_rng(314)
    cg_x_vals = []
    cg_y_vals = []
    for _ in range(50):
        pe = build_otter_params(cfg_path=empty_yaml, randomize=True, rng=rng_empty, dr_scale=1.0)
        assert pe.payload_mass == pytest.approx(0.0)
        cg_x_vals.append(abs(pe.cg_x))
        cg_y_vals.append(abs(pe.cg_y))
    assert max(cg_x_vals) <= 0.09 * 0.20 + 1e-9
    assert max(cg_y_vals) <= 0.035 * 0.20 + 1e-9
    assert max(cg_x_vals) > 0.008

    # 验证 overrides 在随机化与 dr_scale 之后仍保持最高优先级
    ovr = {
        "payload_mass": 35.0,
        "cg_x": 0.10,
        "cg_y": 0.042,
        "fse_factor": 0.90,
        "slosh_mass_ratio": 0.70,
        "linear_damping_scale": 1.55,
        "quad_damping_scale": 1.55,
        "thruster_gain": 0.72,
        "time_constant": 0.18,
    }
    p_ovr = build_otter_params(
        randomize=True, rng=np.random.default_rng(7), dr_scale=0.25, overrides=ovr
    )
    for k, v in ovr.items():
        assert getattr(p_ovr, k) == pytest.approx(v)
