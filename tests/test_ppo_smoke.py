"""CleanRL 风格 PPO 对称/非对称架构与部署态纯 Actor 权重解耦冒烟测试。"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from marine_visdock.algos import PPOConfig, load_standalone_actor, train_ppo
from marine_visdock.envs import USVBerthingEnv


def test_ppo_symmetric_and_asymmetric_smoke(tmp_path: Path) -> None:
    """验证对称基线与非对称特权模式均可跑通梯度更新，且导出的纯 Actor 可脱离 Critic 独立推理。"""
    for use_priv in (False, True):
        save_dir = tmp_path / ("priv" if use_priv else "sym")
        cfg = PPOConfig(
            exp_name="smoke_priv" if use_priv else "smoke_sym",
            seed=123,
            device="cpu",
            total_timesteps=256,
            num_envs=2,
            num_steps=64,
            num_minibatches=4,
            update_epochs=2,
            hidden_dims=(64, 64),
            use_privileged_critic=use_priv,
            curriculum_stages=("calm_easy",),
            save_dir=str(save_dir),
        )

        def _factory(rank: int, stage: str) -> USVBerthingEnv:
            del rank
            return USVBerthingEnv(
                curriculum_stage=stage,
                history_len=8 if use_priv else 1,
                domain_randomization=use_priv,
                sensor_noise=use_priv,
                max_episode_steps=40,
            )

        summary = train_ppo(_factory, cfg, use_async_vec=False, verbose=False)
        assert summary["total_steps"] == 256
        assert "explained_var" in summary["history"][-1]
        actor_path = Path(summary["best_actor_path"])
        assert actor_path.exists()

        # 独立加载部署态 Actor，确认仅输入常规观测（17D 或 17*8=136D）即可脱离 Critic 独立推理
        actor, _ = load_standalone_actor(actor_path, device="cpu")
        expected_h = 8 if use_priv else 1
        assert actor.obs_dim == 17 * expected_h
        env = USVBerthingEnv(curriculum_stage="wave_mixed", history_len=expected_h)
        try:
            obs, _ = env.reset(seed=9)
            act = actor.act_deterministic(obs, device="cpu")
            assert act.shape == (2,)
            assert np.all(np.isfinite(act))
            assert np.all(act >= -1.0) and np.all(act <= 1.0)
        finally:
            env.close()

    # 验证从完整权重续训（用于跨阶段课程迁移）
    resume_dir = tmp_path / "sym_resume"
    cfg_res = PPOConfig(
        exp_name="smoke_resume",
        seed=456,
        device="cpu",
        total_timesteps=128,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=1,
        hidden_dims=(64, 64),
        curriculum_stages=("calm_std",),
        resume_from=str(tmp_path / "sym" / "last_full.pt"),
        save_dir=str(resume_dir),
    )

    def _factory_res(rank: int, stage: str) -> USVBerthingEnv:
        del rank
        return USVBerthingEnv(curriculum_stage=stage, max_episode_steps=40)

    res_summary = train_ppo(_factory_res, cfg_res, use_async_vec=False, verbose=False)
    assert res_summary["total_steps"] == 128
    assert Path(res_summary["best_actor_path"]).exists()
