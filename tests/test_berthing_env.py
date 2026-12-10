"""6-DOF 无人船自主靠泊 Gymnasium 环境单元测试与官方接口规范核验。"""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from marine_visdock.envs import PRIVILEGED_OBS_DIM, SINGLE_OBS_DIM, USVBerthingEnv


def test_gymnasium_official_check_env() -> None:
    """通过 Gymnasium 官方 check_env 合规性检查（观测/动作类型、形状、边界、reset/step 规范）。"""
    env = USVBerthingEnv(curriculum_stage="calm_easy")
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_deterministic_reset_and_history_stacking() -> None:
    """验证同种子 reset 确定性、19 维单帧观测、滑窗拼接与 15 维特权通道完备性。"""
    env1 = USVBerthingEnv(curriculum_stage="calm_std", history_len=4)
    env2 = USVBerthingEnv(curriculum_stage="calm_std", history_len=4)
    try:
        obs1, info1 = env1.reset(seed=42)
        obs2, info2 = env2.reset(seed=42)
        assert obs1.shape == (SINGLE_OBS_DIM * 4,)
        assert np.allclose(obs1, obs2)
        assert info1["privileged_obs"].shape == (PRIVILEGED_OBS_DIM,)
        assert np.all(np.isfinite(info1["privileged_obs"]))
        # 初始出生在开阔水域，不允许出生即碰撞
        assert info1["fender_force_n"] == 0.0
        assert info1["dock_force_n"] == 0.0
    finally:
        env1.close()
        env2.close()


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
        assert max(masses) <= 80.0 + 1e-6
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
