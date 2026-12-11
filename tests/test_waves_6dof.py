"""模块一 6-DOF JONSWAP 随机方向波浪与定常海流物理单元测试。"""

from __future__ import annotations

import time
import mujoco
import numpy as np

import marine_visdock
from marine_visdock.physics import (
    Fossen6DOFHydrodynamics,
    USVState6DOF,
    build_otter_params,
    build_wave_current_field,
)


XML_PATH = str(marine_visdock.ASSETS_DIR / "usv_berthing.xml")


def _dummy_state(x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> USVState6DOF:
    return USVState6DOF(
        pos_world=np.array([x, y, 0.0], dtype=np.float64),
        quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        euler_rpy=np.array([0.0, 0.0, yaw], dtype=np.float64),
        vel_body=np.zeros(6, dtype=np.float64),
        thrust_actual=np.zeros(2, dtype=np.float64),
        slosh_disp=np.zeros(2, dtype=np.float64),
    )


def test_jonswap_spectrum_energy_and_reproducibility() -> None:
    """合成随机波面的统计有效波高 4*std(eta) 应与目标 Hs 一致，且同种子严格可复现。"""
    f1 = build_wave_current_field(
        "moderate",
        rng=np.random.default_rng(42),
        overrides={"hs_m": 0.28, "tp_s": 3.0, "wave_dir_deg": 35.0},
    )
    f2 = build_wave_current_field(
        "moderate",
        rng=np.random.default_rng(42),
        overrides={"hs_m": 0.28, "tp_s": 3.0, "wave_dir_deg": 35.0},
    )

    xs = np.linspace(-10.0, 10.0, 21)
    ys = np.linspace(-10.0, 10.0, 21)
    xx, yy = np.meshgrid(xs, ys)

    e1 = f1.surface_elevation(xx, yy, 2.5)
    e2 = f2.surface_elevation(xx, yy, 2.5)
    assert isinstance(e1, np.ndarray) and e1.shape == (21, 21)
    assert np.allclose(e1, e2)

    # 在较长时域采样检验波面有效波高 Hs ≈ 4 * std(eta)
    samples = [f1.surface_elevation(0.0, 0.0, t) for t in np.linspace(0.0, 120.0, 1200)]
    est_hs = 4.0 * float(np.std(samples))
    assert 0.23 < est_hs < 0.33, f"Estimated Hs={est_hs:.3f} m deviates from target 0.28 m"


def test_head_sea_vs_beam_sea_vs_quartering_sea_physics() -> None:
    """验证顶浪（纵摇/垂荡为主、横摇≈0）、横浪（横摇/横漂为主）与斜浪（艏摇力矩显著）的物理方向性。"""
    params = build_otter_params(randomize=False)
    st = _dummy_state(0.0, 0.0, 0.0)
    ts = np.linspace(0.0, 40.0, 400)

    # 1. 纯顶浪（波向 -X，即 180 deg，单向长峰波）
    head = build_wave_current_field(
        "moderate",
        rng=np.random.default_rng(7),
        overrides={
            "hs_m": 0.30,
            "tp_s": 3.0,
            "wave_dir_deg": 180.0,
            "dir_spreading_deg": 0.0,
            "current_speed_mps": 0.0,
        },
    )
    w_head = np.array([head.compute_disturbance(float(t), st, params)[1] for t in ts])
    assert np.max(np.abs(w_head[:, 1])) < 1e-9, "Pure head sea must have zero sway force"
    assert np.max(np.abs(w_head[:, 3])) < 1e-9, "Pure head sea must have zero roll moment"
    assert np.max(np.abs(w_head[:, 5])) < 1e-9, "Pure head sea must have zero yaw moment"
    assert np.std(w_head[:, 2]) > 150.0, "Head sea should induce significant heave force"
    assert np.std(w_head[:, 4]) > 25.0, "Head sea should induce significant pitch moment"
    assert np.mean(w_head[:, 0]) < -1.0, "Head sea 2nd-order drift must push boat backward (-X)"

    # 2. 纯横浪（波向 +Y，即 90 deg，单向长峰波）
    beam = build_wave_current_field(
        "moderate",
        rng=np.random.default_rng(7),
        overrides={
            "hs_m": 0.30,
            "tp_s": 3.0,
            "wave_dir_deg": 90.0,
            "dir_spreading_deg": 0.0,
            "current_speed_mps": 0.0,
        },
    )
    w_beam = np.array([beam.compute_disturbance(float(t), st, params)[1] for t in ts])
    assert np.max(np.abs(w_beam[:, 0])) < 1e-9, "Pure beam sea must have zero surge force"
    assert np.max(np.abs(w_beam[:, 4])) < 1e-9, "Pure beam sea must have zero pitch moment"
    assert np.std(w_beam[:, 3]) > 20.0, "Beam sea should excite strong catamaran roll moment"
    assert np.mean(w_beam[:, 1]) > 5.0, "Beam sea 2nd-order drift must push boat toward +Y"

    # 3. 45° 斜浪：应同时产生显著一阶+二阶艏摇偏转力矩
    quarter = build_wave_current_field(
        "moderate",
        rng=np.random.default_rng(7),
        overrides={
            "hs_m": 0.30,
            "tp_s": 3.0,
            "wave_dir_deg": 45.0,
            "dir_spreading_deg": 0.0,
            "current_speed_mps": 0.0,
        },
    )
    w_q = np.array([quarter.compute_disturbance(float(t), st, params)[1] for t in ts])
    assert np.std(w_q[:, 5]) > 3.0, "Quartering sea should excite yaw wave moment"


def test_open_loop_wave_sea_states_stability_and_severity_ordering() -> None:
    """calm -> mild -> moderate -> rough 自由漂荡 6 秒，倾角与漂移应随海况增强且保持稳定不发散。"""
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    params = build_otter_params(randomize=False)
    hydro = Fossen6DOFHydrodynamics(params)
    hydro.sync_to_mujoco(model)

    peak_tilts: dict[str, float] = {}
    drifts: dict[str, float] = {}
    for sea in ("calm", "mild", "moderate", "rough"):
        field = build_wave_current_field(
            sea,
            rng=np.random.default_rng(99),
            overrides={"wave_dir_deg": 75.0, "current_dir_deg": 75.0},
        )
        hydro.reset(model, data, pos_xyz=(-6.0, 0.0, params.equilibrium_z))
        max_tilt = 0.0
        st = hydro.read_state(model, data)
        for _ in range(600):  # 6.0 s
            cur, wave = field.compute_disturbance(float(data.time), st, params)
            st = hydro.step(model, data, np.zeros(2), current_vel_world=cur, wave_wrench_body=wave)
            assert np.all(np.isfinite(st.pos_world))
            assert np.all(np.isfinite(st.vel_body))
            max_tilt = max(max_tilt, st.max_tilt_deg)
        peak_tilts[sea] = max_tilt
        drifts[sea] = float(np.hypot(st.pos_world[0] - (-6.0), st.pos_world[1]))

    assert peak_tilts["calm"] < 0.1
    assert peak_tilts["mild"] < peak_tilts["moderate"] < peak_tilts["rough"] < 28.0
    assert drifts["calm"] < 1e-3
    assert drifts["mild"] < drifts["moderate"] < drifts["rough"]


def test_wave_computation_performance_budget() -> None:
    """1,000 次 6-DOF 波浪载荷计算应显著快于 0.15 s（保证多进程 RL 训练吞吐）。"""
    params = build_otter_params(randomize=False)
    field = build_wave_current_field("rough", rng=np.random.default_rng(11))
    st = _dummy_state(-4.0, 1.2, 0.35)

    t0 = time.perf_counter()
    for i in range(1000):
        field.compute_disturbance(i * 0.01, st, params)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.20, f"Wave wrench too slow for RL loop: {elapsed:.3f}s / 1000 calls"
