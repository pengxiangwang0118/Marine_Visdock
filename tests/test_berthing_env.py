"""6-DOF 无人船自主靠泊 Gymnasium 环境单元测试与官方接口规范核验。"""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from marine_visdock.envs import (
    MULTISCALE_HISTORY_LAGS,
    PRIVILEGED_OBS_DIM,
    PRIVILEGED_OBS_V2_DIM,
    SINGLE_OBS_DIM,
    USVBerthingEnv,
)


def test_gymnasium_official_check_env() -> None:
    """通过 Gymnasium 官方 check_env 合规性检查（观测/动作类型、形状、边界、reset/step 规范）。"""
    env = USVBerthingEnv(curriculum_stage="calm_easy")
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_deterministic_reset_and_history_stacking() -> None:
    """验证同种子 reset 确定性、17 维常规观测、滑窗拼接、旧版 19 维兼容与 12 维特权通道。"""
    env1 = USVBerthingEnv(curriculum_stage="calm_std", history_len=4)
    env2 = USVBerthingEnv(curriculum_stage="calm_std", history_len=4)
    env_legacy = USVBerthingEnv(curriculum_stage="calm_std", include_ideal_thrust_obs=True)
    try:
        obs1, info1 = env1.reset(seed=42)
        obs2, info2 = env2.reset(seed=42)
        assert SINGLE_OBS_DIM == 17
        assert PRIVILEGED_OBS_DIM == 12
        assert obs1.shape == (SINGLE_OBS_DIM * 4,)
        assert np.allclose(obs1, obs2)
        assert info1["privileged_obs"].shape == (PRIVILEGED_OBS_DIM,)
        assert np.all(np.isfinite(info1["privileged_obs"]))
        # 静水海况下 [7:10] 海况统计特征严格为 0
        assert np.allclose(info1["privileged_obs"][7:10], 0.0)
        assert info1["fender_force_n"] == 0.0
        assert info1["dock_force_n"] == 0.0

        obs_leg, _ = env_legacy.reset(seed=42)
        assert obs_leg.shape == (19,)
    finally:
        env1.close()
        env2.close()
        env_legacy.close()


def test_sensor_noise_and_wave_curriculum_stages() -> None:
    """验证传感器噪声注入与 wave_mild/wave_moderate/wave_rough 波浪课程阶段正常运行。"""
    env_clean = USVBerthingEnv(curriculum_stage="wave_moderate", sensor_noise=False)
    env_noisy = USVBerthingEnv(curriculum_stage="wave_moderate", sensor_noise=True)
    try:
        obs_c, info_c = env_clean.reset(seed=77)
        obs_n, info_n = env_noisy.reset(seed=77)
        assert info_c["sea_state"] == "moderate"
        assert info_c["hs_m"] >= 0.18
        assert info_c["current_speed_mps"] >= 0.12
        # 开启传感器噪声后常规观测不同，但仍在合法范围内
        assert not np.allclose(obs_c, obs_n)
        assert np.all(np.isfinite(obs_n))
        # 推进若干步确认特权通道真实记录定常海流[5:7]、海况强度与主浪向[7:10]及推进器滞后推力[10:12]
        for _ in range(10):
            _, _, term, trunc, info_step = env_noisy.step(np.array([0.5, 0.5], dtype=np.float32))
            if term or trunc:
                break
        priv = info_step["privileged_obs"]
        assert priv.shape == (12,)
        assert np.linalg.norm(priv[5:7]) > 0.05  # 定常海流速度非零
        assert priv[7] > 0.3  # Hs / 0.5 海况有义波高非零
        assert abs(np.hypot(priv[8], priv[9]) - 1.0) < 1e-5  # 主浪向 cos/sin 单位圆
        assert priv[10] > 0.1 and priv[11] > 0.1  # 真实推进器滞后推力非零
    finally:
        env_clean.close()
        env_noisy.close()

    for stage in ("wave_mild", "wave_moderate", "wave_rough"):
        env = USVBerthingEnv(curriculum_stage=stage, domain_randomization=True, sensor_noise=True)
        try:
            obs, info = env.reset(seed=15)
            assert np.all(np.isfinite(obs))
            assert info["hs_m"] > 0.0
        finally:
            env.close()


def test_spawn_clearance_across_all_curriculum_stages() -> None:
    """在三个课程阶段下各随机采样 30 次初始姿态，确保零出生碰撞与有限观测值。"""
    for stage in ("calm_easy", "calm_std", "calm_hard"):
        env = USVBerthingEnv(curriculum_stage=stage)
        try:
            for i in range(30):
                obs, info = env.reset(seed=100 + i)
                assert np.all(np.isfinite(obs))
                assert info["fender_force_n"] == 0.0
                assert info["dock_force_n"] == 0.0
                assert info["dist_m"] > 2.5
        finally:
            env.close()


def test_success_hold_termination_and_big_bonus() -> None:
    """将船静止放置在泊位中心，零推力保持 2.0 s（40 步）应稳定触发 success 并拿到大额奖励。"""
    env = USVBerthingEnv(curriculum_stage="calm_easy")
    try:
        _, info = env.reset(
            seed=0,
            options={"init_pos": (0.05, -0.04, 0.0), "init_yaw": 0.02, "init_vel_body": np.zeros(6)},
        )
        assert info["dist_m"] < 0.10

        total_r = 0.0
        terminated = False
        for step in range(50):
            _, r, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
            total_r += r
            assert not truncated
            if terminated:
                assert step + 1 == env.hold_steps_required
                break

        assert terminated
        assert info["event"] == "success"
        assert info["is_success"] is True
        assert total_r > 20.0
    finally:
        env.close()


def test_full_speed_crash_terminates_with_heavy_penalty() -> None:
    """全速正向撞向泊位末端护舷或混凝土墙，必须触发撞击终止并给予严厉负奖励。"""
    env = USVBerthingEnv(curriculum_stage="calm_easy")
    try:
        env.reset(
            seed=1,
            options={"init_pos": (-3.0, 0.0, 0.0), "init_yaw": 0.0, "init_vel_body": np.zeros(6)},
        )
        terminated = False
        last_r = 0.0
        last_event = ""
        for _ in range(120):
            _, last_r, terminated, truncated, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
            last_event = info["event"]
            if terminated or truncated:
                break

        assert terminated
        assert last_event in ("dock_crash", "fender_crash")
        assert last_r < -8.0
    finally:
        env.close()


def test_domain_randomization_updates_mass_and_privileged_vector() -> None:
    """开启域随机化后，连续多回合的船体总重与特权向量应随空载~满载真实变化。"""
    env = USVBerthingEnv(curriculum_stage="calm_std", domain_randomization=True)
    try:
        masses = []
        privs = []
        for s in range(10):
            _, info = env.reset(seed=500 + s)
            masses.append(info["total_mass_kg"])
            privs.append(info["privileged_obs"][:5].copy())
        assert max(masses) - min(masses) > 5.0
        assert min(masses) >= 55.0 - 1e-6
        assert max(masses) <= 83.0 + 1e-6
        assert not np.allclose(privs[0], privs[1])
    finally:
        env.close()


def test_camping_outside_berth_has_negative_return() -> None:
    """防原地蹭分检验：停在泊位口外 (-2.0, 0) 朝向对正却不进坞，累积回报必须严格为负。"""
    env = USVBerthingEnv(curriculum_stage="calm_easy")
    try:
        env.reset(
            seed=2,
            options={"init_pos": (-2.0, 0.0, 0.0), "init_yaw": 0.0, "init_vel_body": np.zeros(6)},
        )
        total_r = 0.0
        for _ in range(100):
            _, r, terminated, truncated, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
            total_r += r
            assert not terminated and not truncated
        assert total_r < -0.5, f"Camping outside berth must lose reward, got {total_r:.2f}"
    finally:
        env.close()


def test_render_rgb_array_returns_valid_frame() -> None:
    """验证环境自带 rgb_array 渲染输出非空白、尺寸精确。"""
    env = USVBerthingEnv(curriculum_stage="calm_easy", render_mode="rgb_array", render_width=320, render_height=180)
    try:
        env.reset(seed=7)
        frame = env.render()
        assert frame is not None
        assert frame.shape == (180, 320, 3)
        assert frame.dtype == np.uint8
        assert frame.std() > 10.0
    finally:
        env.close()


def test_rng_stream_decoupling_and_dr_scale_api() -> None:
    """验证 4 路 RNG 彻底解耦（DR 开/关产生相同波浪与初始位姿）以及默认 dr_scale=1.0 与 set_dr_scale。"""
    env_nodr = USVBerthingEnv(
        curriculum_stage="wave_mixed", domain_randomization=False, sensor_noise=False
    )
    env_dr = USVBerthingEnv(
        curriculum_stage="wave_mixed", domain_randomization=True, sensor_noise=False
    )
    try:
        assert env_nodr.dr_scale == pytest.approx(1.0)
        assert env_dr.dr_scale == pytest.approx(1.0)

        for s in (11, 22, 33, 44):
            _, info_n = env_nodr.reset(seed=s)
            _, info_d = env_dr.reset(seed=s)

            # 即使 DR 状态不同，初始位姿、qvel 初速度与海况/波浪谱必须完全一致
            st_n = env_nodr._last_state
            st_d = env_dr._last_state
            assert st_n is not None and st_d is not None
            assert np.allclose(st_n.pos_world[:2], st_d.pos_world[:2], atol=1e-12)
            assert st_n.euler_rpy[2] == pytest.approx(st_d.euler_rpy[2], abs=1e-12)
            assert np.allclose(env_nodr.data.qvel, env_dr.data.qvel, atol=1e-12)
            assert info_n["sea_state"] == info_d["sea_state"]
            assert info_n["hs_m"] == pytest.approx(info_d["hs_m"], abs=1e-12)
            assert info_n["tp_s"] == pytest.approx(info_d["tp_s"], abs=1e-12)
            assert info_n["wave_dir_deg"] == pytest.approx(info_d["wave_dir_deg"], abs=1e-12)
            assert info_n["current_speed_mps"] == pytest.approx(
                info_d["current_speed_mps"], abs=1e-12
            )
            if env_nodr.wave_field is not None and env_dr.wave_field is not None:
                assert np.allclose(
                    env_nodr.wave_field.omegas, env_dr.wave_field.omegas, atol=1e-12
                )
                assert np.allclose(
                    env_nodr.wave_field.amplitudes, env_dr.wave_field.amplitudes, atol=1e-12
                )
                assert np.allclose(
                    env_nodr.wave_field.dirs, env_dr.wave_field.dirs, atol=1e-12
                )
                assert np.allclose(
                    env_nodr.wave_field.phases, env_dr.wave_field.phases, atol=1e-12
                )

        # 验证 sensor_noise=True vs False 同种子下不干扰物理/波浪/位姿，仅影响观测
        env_noisy = USVBerthingEnv(
            curriculum_stage="wave_mixed", domain_randomization=True, sensor_noise=True
        )
        try:
            obs_clean, info_clean = env_dr.reset(seed=77)
            obs_noisy, info_noisy = env_noisy.reset(seed=77)
            assert info_clean["total_mass_kg"] == pytest.approx(info_noisy["total_mass_kg"], abs=1e-12)
            assert info_clean["hs_m"] == pytest.approx(info_noisy["hs_m"], abs=1e-12)
            assert np.allclose(env_dr.data.qpos[:2], env_noisy.data.qpos[:2], atol=1e-12)
            assert not np.allclose(obs_clean, obs_noisy)
        finally:
            env_noisy.close()

        # 验证 set_dr_scale 与各课程阶段默认 dr_scale == 1.0（严禁按阶段隐式缩水）
        for stage in ("wave_mild", "wave_moderate", "wave_rough"):
            env_st = USVBerthingEnv(curriculum_stage=stage, domain_randomization=True)
            try:
                assert env_st.dr_scale == pytest.approx(1.0)
                _, inf_st = env_st.reset(seed=5)
                assert inf_st["dr_scale"] == pytest.approx(1.0)
            finally:
                env_st.close()

        env_dr.set_dr_scale(0.0)
        _, inf_zero = env_dr.reset(seed=99)
        assert inf_zero["dr_scale"] == pytest.approx(0.0)
        assert inf_zero["total_mass_kg"] == pytest.approx(65.0)
        assert env_dr.params.linear_damping_scale == pytest.approx(1.0)

        with pytest.raises(ValueError):
            env_dr.set_dr_scale(1.2)
    finally:
        env_nodr.close()
        env_dr.close()


def test_doorway_camping_045m_has_negative_return() -> None:
    """防泊位门口养老检验：停在成功圈外 0.45 m（pos_tol=0.40 m 外）不能靠 precision_bonus 抵消耗时。"""
    env = USVBerthingEnv(curriculum_stage="calm_easy")
    try:
        assert env._precision_radius_m == pytest.approx(0.40)
        env.reset(
            seed=3,
            options={"init_pos": (-0.45, 0.0, 0.0), "init_yaw": 0.0, "init_vel_body": np.zeros(6)},
        )
        total_r = 0.0
        for _ in range(100):
            _, r, terminated, truncated, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
            total_r += r
            assert not terminated and not truncated
        # 每步至少扣 time_penalty(-0.012) + dist_cost(-0.0054) ≈ -0.0174，100 步必显著低于 -1.2
        assert total_r < -1.2, f"Doorway camping at 0.45m must strictly lose reward, got {total_r:.3f}"
    finally:
        env.close()


def test_multiscale_history_lags_timing_and_validation() -> None:
    """验证多尺度非均匀 8 帧 [0,1,2,5,10,20,40,70] 输出精确 136D、时间对齐且非法配置报错。"""
    with pytest.raises(ValueError):
        USVBerthingEnv(history_lags=(1, 2, 3))
    with pytest.raises(ValueError):
        USVBerthingEnv(history_lags=(0, 2, 2))
    with pytest.raises(ValueError):
        USVBerthingEnv(history_len=4, history_lags=MULTISCALE_HISTORY_LAGS)

    env = USVBerthingEnv(
        curriculum_stage="calm_easy",
        history_lags=MULTISCALE_HISTORY_LAGS,
        domain_randomization=False,
        sensor_noise=False,
    )
    try:
        assert env.history_len == 8
        assert env.history_lags == MULTISCALE_HISTORY_LAGS
        assert env.observation_space.shape == (SINGLE_OBS_DIM * 8,)

        obs0, _ = env.reset(
            seed=12,
            options={"init_pos": (-5.0, 0.0, 0.0), "init_yaw": 0.0, "init_vel_body": np.zeros(6)},
        )
        # Reset 时全部 8 个槽位应为同一初始单帧
        frames0 = obs0.reshape(8, SINGLE_OBS_DIM)
        for k in range(1, 8):
            assert np.allclose(frames0[k], frames0[0])

        # 推进 75 步，逐帧记录当前单帧，核对每个 lag 槽位严格对应历史 t - lag 帧
        recorded = [frames0[-1].copy()]
        for t in range(1, 76):
            act = np.array([0.15 * np.sin(0.1 * t), 0.12 * np.cos(0.1 * t)], dtype=np.float32)
            obs_t, _, term, trunc, _ = env.step(act)
            assert not term and not trunc
            f_t = obs_t.reshape(8, SINGLE_OBS_DIM)
            recorded.append(f_t[-1].copy())
            if t >= 70:
                for slot_idx, lag in enumerate(reversed(MULTISCALE_HISTORY_LAGS)):
                    assert np.allclose(f_t[slot_idx], recorded[t - lag], atol=1e-6)
    finally:
        env.close()


def test_v6_p0_reward_invariants_fender_cap_and_centering() -> None:
    """验证 P0 奖励规范：红线一字不动、单步护舷扣分封顶 >= -1.0、居中停稳显著优于贴墙、坞口无阻挡罚分。"""
    env = USVBerthingEnv(curriculum_stage="calm_easy", domain_randomization=False, sensor_noise=False)
    try:
        # 1. 不可触碰红线严格不变
        assert env.pos_tol_m == pytest.approx(0.40)
        assert np.rad2deg(env.yaw_tol_rad) == pytest.approx(12.0)
        assert env.speed_tol_mps == pytest.approx(0.25)
        assert env.yaw_rate_tol_radps == pytest.approx(0.22)
        assert env.hold_duration_s == pytest.approx(1.5)
        assert env.dock_crash_force_n == pytest.approx(25.0)
        assert env.fender_safe_force_n == pytest.approx(180.0)
        assert env.fender_crash_force_n == pytest.approx(400.0)
        assert env.max_tilt_deg == pytest.approx(35.0)

        # 2. wave_mixed 配比已调为 rough 50%
        probs = env.env_cfg["curriculum_stages"]["wave_mixed"]["sea_state_probs"]
        assert probs == {"calm": 0.05, "mild": 0.10, "moderate": 0.35, "rough": 0.50}

        # 3. 居中停稳 (y=0.00) vs 贴边停稳 (y=0.38) 的 30 步回报差显著拉大 (>= 3.0 分)
        def _hold_return(y0: float) -> float:
            env.reset(
                seed=0,
                options={"init_pos": (0.0, y0, 0.0), "init_yaw": 0.0, "init_vel_body": np.zeros(6)},
            )
            ret = 0.0
            for _ in range(env.hold_steps_required):
                _, r, term, trunc, inf = env.step(np.zeros(2, dtype=np.float32))
                ret += r
                if term or trunc:
                    assert inf["event"] == "success"
                    break
            return ret

        ret_center = _hold_return(0.00)
        ret_edge = _hold_return(0.38)
        assert ret_center - ret_edge >= 3.0, (
            f"Centering spread too small: center={ret_center:.2f}, edge={ret_edge:.2f}"
        )
        assert ret_edge > 20.0

        # 4. 单步护舷扣分封顶：撞毁当步总扣分不应因巨额无封顶线性惩罚炸穿（fender_crash_penalty=-10, cap=-1）
        env.reset(
            seed=1,
            options={"init_pos": (-2.5, 0.0, 0.0), "init_yaw": 0.0, "init_vel_body": np.zeros(6)},
        )
        min_step_r = 0.0
        for _ in range(120):
            _, r, term, trunc, _ = env.step(np.array([1.0, 1.0], dtype=np.float32))
            min_step_r = min(min_step_r, r)
            if term or trunc:
                break
        assert min_step_r >= -12.0, f"Single-step fender penalty uncapped: {min_step_r:.2f}"
    finally:
        env.close()


def test_privileged_obs_v2_body_frame_continuity_and_completeness() -> None:
    """阶段 2 核验：35D v2 特权底牌无噪真实状态、完整 9D DR 零中心化、船体系旋转正确、静水->微浪连续无跳变。"""
    with pytest.raises(ValueError):
        USVBerthingEnv(privileged_obs_mode="v99")

    env_calm = USVBerthingEnv(
        curriculum_stage="calm_easy",
        domain_randomization=False,
        sensor_noise=True,
        privileged_obs_mode="v2",
    )
    env_wave = USVBerthingEnv(
        curriculum_stage="wave_moderate",
        domain_randomization=True,
        sensor_noise=True,
        privileged_obs_mode="v2",
    )
    try:
        assert PRIVILEGED_OBS_V2_DIM == 35
        assert env_calm.privileged_obs_dim == 35
        assert env_calm.privileged_static_slice == (18, 27)
        assert len(env_calm.aux_target_indices) == 6

        obs_c, info_c = env_calm.reset(
            seed=10,
            options={"init_pos": (-3.0, 0.5, 0.0), "init_yaw": 0.0, "init_vel_body": np.zeros(6)},
        )
        p_c = info_c["privileged_obs"]
        assert p_c.shape == (35,)
        assert np.all(np.isfinite(p_c))
        # 标称船体（无 DR）9D 静态参数 [18:27] 与静水海况 [27:33] 严格为 0
        assert np.allclose(p_c[18:27], 0.0, atol=1e-6)
        assert np.allclose(p_c[27:33], 0.0, atol=1e-6)
        # 常规观测有传感器噪声，而 v2 [0:15] 精确反映真实位姿 x=-3.0, y=0.5
        assert p_c[0] == pytest.approx(-0.30, abs=1e-5)
        assert p_c[1] == pytest.approx(0.05, abs=1e-5)
        assert not np.allclose(obs_c[:15], p_c[:15])

        # 验证船体系旋转：世界向东 (+X) 强海流 0.5 m/s 与东向波浪 (beta=0)，船头朝北 (yaw=+pi/2) 时
        # 在船体 FLU 系下应投影到右舷 (-Y_body)，即 v_cx_b=0, v_cy_b=-1.0，浪向 cos(0-pi/2)=0, sin(0-pi/2)=-1
        _, info_rot = env_wave.reset(
            seed=20,
            options={
                "init_pos": (-4.0, 0.0, 0.0),
                "init_yaw": float(np.pi / 2.0),
                "init_vel_body": np.zeros(6),
                "wave_overrides": {
                    "hs_m": 0.25,
                    "tp_s": 3.0,
                    "wave_dir_deg": 0.0,
                    "current_speed_mps": 0.50,
                    "current_dir_deg": 0.0,
                },
            },
        )
        p_rot = info_rot["privileged_obs"]
        assert p_rot[27] == pytest.approx(0.0, abs=1e-5)
        assert p_rot[28] == pytest.approx(-1.0, abs=1e-5)
        assert p_rot[29] == pytest.approx(0.5, abs=1e-5)  # Hs / 0.5
        assert p_rot[30] == pytest.approx(0.0, abs=1e-5)
        assert p_rot[31] == pytest.approx(-0.5, abs=1e-5)  # Hs/0.5 * sin(-pi/2)
        assert p_rot[32] == pytest.approx(0.0, abs=1e-5)  # Tp=3.0 -> 0

        # 验证静水->极微浪连续性（Hs=0.005 m 时浪向幅值加权接近 0，无 ±1.0 跳变）
        _, info_tiny = env_wave.reset(
            seed=21,
            options={
                "wave_overrides": {
                    "hs_m": 0.005,
                    "tp_s": 4.5,
                    "wave_dir_deg": 135.0,
                    "current_speed_mps": 0.0,
                    "current_dir_deg": 0.0,
                },
            },
        )
        assert np.max(np.abs(info_tiny["privileged_obs"][27:33])) <= 0.02

        # 验证 hold_steps / step_count 任务进度更新与 DR 参数非零覆盖
        _, info_hold0 = env_calm.reset(
            seed=30,
            options={"init_pos": (0.0, 0.0, 0.0), "init_yaw": 0.0, "init_vel_body": np.zeros(6)},
        )
        assert info_hold0["privileged_obs"][15] == pytest.approx(0.0)
        assert info_hold0["privileged_obs"][16] == pytest.approx(0.0)
        _, _, _, _, info_hold1 = env_calm.step(np.zeros(2, dtype=np.float32))
        assert info_hold1["privileged_obs"][15] == pytest.approx(1.0 / env_calm.hold_steps_required)
        assert info_hold1["privileged_obs"][16] == pytest.approx(1.0 / env_calm.max_episode_steps)
        assert np.any(np.abs(p_rot[18:27]) > 1e-3)
    finally:
        env_calm.close()
        env_wave.close()
