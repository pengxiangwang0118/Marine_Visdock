"""CleanRL 风格 PPO 对称/非对称架构与部署态纯 Actor 权重解耦冒烟测试。"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from marine_visdock import PROJECT_ROOT
from marine_visdock.algos import (
    ACTOR_ONLY_FORMAT,
    ORACLE_TEACHER_FORMAT,
    PPOConfig,
    load_standalone_actor,
    train_ppo,
)
from marine_visdock.envs import MULTISCALE_HISTORY_LAGS, USVBerthingEnv
from marine_visdock.eval import (
    MethodSpec,
    ScenarioSpec,
    resolve_actor_obs_config,
    run_module4_benchmark,
)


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


def test_ppo_staged_dr_and_fixed_val_smoke(tmp_path: Path) -> None:
    """验证 stage_dr_scales 同步晋级与 val_interval_updates > 0 固定验证集挑选 best_actor.pt。"""
    with pytest.raises(ValueError):
        PPOConfig(curriculum_stages=("calm_easy", "calm_std"), stage_dr_scales=(0.25,))
    with pytest.raises(ValueError):
        PPOConfig(curriculum_stages=("calm_easy",), stage_dr_scales=(1.5,))

    save_dir = tmp_path / "staged_val"
    cfg = PPOConfig(
        exp_name="smoke_staged_val",
        seed=77,
        device="cpu",
        total_timesteps=256,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=1,
        hidden_dims=(64, 64),
        use_privileged_critic=True,
        curriculum_stages=("calm_easy", "calm_std"),
        stage_dr_scales=(0.25, 1.0),
        promote_success_rate=0.0,
        promote_min_episodes=1,
        val_interval_updates=1,
        val_sea_state_counts=(("calm", 2),),
        val_seed_base=90000,
        save_dir=str(save_dir),
    )

    def _factory(rank: int, stage: str) -> USVBerthingEnv:
        del rank
        return USVBerthingEnv(
            curriculum_stage=stage,
            history_len=4,
            domain_randomization=True,
            sensor_noise=True,
            max_episode_steps=30,
        )

    summary = train_ppo(_factory, cfg, use_async_vec=False, verbose=False)
    assert summary["total_steps"] == 256
    assert summary["final_stage"] == "calm_std"
    assert summary["history"][0]["dr_scale"] == pytest.approx(0.25)
    assert summary["history"][-1]["dr_scale"] == pytest.approx(1.0)
    assert len(summary["val_history"]) == 2
    assert summary["val_history"][0]["val_episodes"] == 2

    actor_path = Path(summary["best_actor_path"])
    assert actor_path.exists()
    actor, meta = load_standalone_actor(actor_path, device="cpu")
    assert actor.obs_dim == 17 * 4
    assert meta.get("selection") == "fixed_val"
    assert meta.get("val_episodes") == 2


def test_ppo_val_defaults_and_min_progress_gate(tmp_path: Path) -> None:
    """验证默认固定验证集扩容至 56 局，以及 val_min_progress 防止前半程半成品锁死 best_actor.pt。"""
    default_cfg = PPOConfig()
    assert sum(c for _, c in default_cfg.val_sea_state_counts) == 56
    assert default_cfg.val_min_progress == pytest.approx(0.50)

    with pytest.raises(ValueError):
        PPOConfig(val_min_progress=-0.1)
    with pytest.raises(ValueError):
        PPOConfig(val_min_progress=1.2)

    save_dir = tmp_path / "val_gate"
    cfg = PPOConfig(
        exp_name="smoke_val_gate",
        seed=88,
        device="cpu",
        total_timesteps=256,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=1,
        hidden_dims=(64, 64),
        curriculum_stages=("calm_easy",),
        val_interval_updates=1,
        val_sea_state_counts=(("calm", 2),),
        val_min_progress=0.75,
        save_dir=str(save_dir),
    )

    def _factory(rank: int, stage: str) -> USVBerthingEnv:
        del rank
        return USVBerthingEnv(curriculum_stage=stage, max_episode_steps=25)

    summary = train_ppo(_factory, cfg, use_async_vec=False, verbose=False)
    vh = summary["val_history"]
    assert len(vh) == 2
    assert vh[0]["eligible_for_best"] is False
    assert vh[0]["is_best"] is False
    assert vh[1]["eligible_for_best"] is True
    assert vh[1]["is_best"] is True

    _, meta = load_standalone_actor(Path(summary["best_actor_path"]), device="cpu")
    assert meta["global_step"] == 256
    assert meta["val_min_progress"] == pytest.approx(0.75)


def test_legacy_v3_v5_calm_checkpoints_backward_compat() -> None:
    """Gate 0 核心校验：历史 calm_ppo / v3 / v5 权重在 load_standalone_actor 与 benchmark 下 100% 兼容。"""
    candidates = [
        ("calm_ppo", "runs/models/seed42/ppo_calm/best_actor.pt", 19, [0], True),
        ("v3_sym", "runs/archive/v2_v3_aligned_270w/v3_270w_sym_h8_dr/best_actor.pt", 136, list(range(8)), False),
        ("v5_priv12", "runs/archive/v5_clean_priv_and_dr/v5_fixdr_B_priv12_h8_dr_s42/last_actor.pt", 136, list(range(8)), False),
    ]
    methods: list[MethodSpec] = []
    for key, rel, exp_dim, exp_lags, exp_ideal in candidates:
        p = PROJECT_ROOT / rel
        if not p.is_file():
            continue
        info = resolve_actor_obs_config(p)
        assert info["format"] == ACTOR_ONLY_FORMAT
        assert info["obs_dim"] == exp_dim
        assert info["history_lags"] == exp_lags
        assert info["include_ideal_thrust_obs"] is exp_ideal
        assert info["activation"] == "tanh"
        assert info["use_layer_norm"] is False
        assert info["use_obs_norm"] is False
        assert info["zero_privileged_verified"] is True

        actor, _ = load_standalone_actor(p, device="cpu")
        dummy = np.zeros(exp_dim, dtype=np.float32)
        act = actor.act_deterministic(dummy, device="cpu")
        assert act.shape == (2,) and np.all(np.isfinite(act))
        methods.append(MethodSpec(key=key, label=key, short=key, kind="rl", actor_path=rel))

    assert len(methods) >= 2, "Expected at least 2 historical checkpoints for compatibility verification."
    mini_scen = (
        ScenarioSpec(
            key="calm_compat",
            label="compat",
            short="compat",
            stage="calm_easy",
            sea_state="calm",
            domain_rand=True,
            sensor_noise=True,
            is_ood=False,
            seed_offset=41000,
        ),
    )
    report = run_module4_benchmark(
        methods=methods, scenarios=mini_scen, n_episodes=1, max_workers=1, verbose=False
    )
    for m in methods:
        assert report["decoupled_checks"][m.key]["zero_privileged_verified"] is True
        ep = report["metrics"][m.key]["calm_compat"]["episodes"][0]
        assert np.isfinite(ep["return"]) and np.isfinite(ep["final_dist_m"])


def test_v6_p0_sym_priv12_oracle_and_decoupling_gates(tmp_path: Path) -> None:
    """Gate 0 核心校验：P0_sym / P0_priv12 / P0_oracle 三路闭环、ObsNorm+LayerNorm+SiLU、阶段感知衰减与零特权门禁。"""
    modes = [
        ("p0_sym", False, False),
        ("p0_priv12", True, False),
        ("p0_oracle", True, True),
    ]
    saved_actors: dict[str, Path] = {}

    for name, use_priv, is_oracle in modes:
        save_dir = tmp_path / name
        cfg = PPOConfig(
            exp_name=name,
            seed=42,
            device="cpu",
            total_timesteps=384,
            num_envs=2,
            num_steps=64,
            num_minibatches=4,
            update_epochs=2,
            learning_rate=3e-4,
            min_learning_rate=3e-5,
            lr_decay_after_final_stage=True,
            critic_lr_ratio=1.0,
            gamma=0.995,
            use_huber_vloss=True,
            normalize_returns=True,
            ent_coef=0.001,
            ent_coef_end=0.0,
            target_kl=0.025,
            action_mean_bound_coef=0.01,
            hidden_dims=(64, 64),
            critic_hidden_dims=(128, 64, 32),
            activation="silu",
            use_layer_norm=True,
            use_obs_norm=True,
            use_privileged_critic=use_priv,
            oracle_actor=is_oracle,
            curriculum_stages=("calm_easy", "wave_mixed"),
            stage_dr_scales=(0.25, 1.0),
            promote_success_rate=0.0,
            promote_min_episodes=1,
            val_interval_updates=2,
            val_sea_state_counts=(("calm", 1), ("rough", 1)),
            val_min_progress=0.50,
            save_dir=str(save_dir),
        )

        def _factory(rank: int, stage: str) -> USVBerthingEnv:
            del rank
            return USVBerthingEnv(
                curriculum_stage=stage,
                history_lags=MULTISCALE_HISTORY_LAGS,
                domain_randomization=True,
                sensor_noise=True,
                max_episode_steps=20,
            )

        summary = train_ppo(_factory, cfg, use_async_vec=False, verbose=False)
        assert summary["total_steps"] == 384
        hist = summary["history"]
        assert len(hist) == 3
        # 第 1 轮处于前置阶段 calm_easy，LR 与 ent_coef 应保持恒定；进入最终阶段后开始线性衰减
        assert hist[0]["actor_lr"] == pytest.approx(3e-4)
        assert hist[0]["critic_lr"] == pytest.approx(3e-4)
        assert hist[0]["ent_coef"] == pytest.approx(0.001)
        assert hist[-1]["actor_lr"] == pytest.approx(3e-5)
        assert hist[-1]["ent_coef"] == pytest.approx(0.0)
        assert np.isfinite(hist[-1]["v_loss"]) and np.isfinite(hist[-1]["value_mae_raw"])

        last_actor = save_dir / "last_actor.pt"
        last_full = save_dir / "last_full.pt"
        assert last_actor.is_file() and last_full.is_file()
        saved_actors[name] = last_actor

        # 完整训练权重必须被部署态解耦校验拒绝
        with pytest.raises(RuntimeError):
            resolve_actor_obs_config(last_full)

        if not is_oracle:
            info = resolve_actor_obs_config(last_actor)
            assert info["format"] == ACTOR_ONLY_FORMAT
            assert info["obs_dim"] == 136
            assert info["history_lags"] == list(MULTISCALE_HISTORY_LAGS)
            assert info["activation"] == "silu"
            assert info["use_layer_norm"] is True
            assert info["use_obs_norm"] is True
            assert info["zero_privileged_verified"] is True

            actor, _ = load_standalone_actor(last_actor, device="cpu")
            assert int(actor.obs_count.item()) > 0
            assert torch.all(torch.isfinite(actor.obs_mean))
            assert torch.all(torch.isfinite(actor.obs_var))
            # 确认部署推理路径与 forward 完全一致
            x = np.linspace(-0.5, 0.5, 136, dtype=np.float32)
            a_det = actor.act_deterministic(x, device="cpu")
            with torch.no_grad():
                a_fwd = torch.clamp(actor(torch.from_numpy(x).unsqueeze(0)), -1.0, 1.0)[0].numpy()
            assert np.allclose(a_det, a_fwd, atol=1e-6)
        else:
            # Oracle 权重必须被默认部署入口拒绝，仅 allow_oracle=True 可加载评测
            with pytest.raises(RuntimeError):
                resolve_actor_obs_config(last_actor)
            with pytest.raises(ValueError):
                load_standalone_actor(last_actor, device="cpu")
            info_or = resolve_actor_obs_config(last_actor, allow_oracle=True)
            assert info_or["format"] == ORACLE_TEACHER_FORMAT
            assert info_or["obs_dim"] == 148
            assert info_or["oracle_priv_dim"] == 12
            assert info_or["zero_privileged_verified"] is False
            assert info_or["is_oracle_teacher"] is True

    # 端到端验证 benchmark 引擎可直接评测新 P0_priv12（零特权）与内部 P0_oracle（显式 allow_oracle=True）
    bench_methods = (
        MethodSpec(key="p0_priv12", label="P0_priv12", short="P0_priv12", kind="rl", actor_path=str(saved_actors["p0_priv12"])),
        MethodSpec(key="p0_oracle", label="P0_oracle", short="P0_oracle", kind="rl", actor_path=str(saved_actors["p0_oracle"]), allow_oracle=True),
    )
    bench_scens = (
        ScenarioSpec(
            key="rough_mini",
            label="rough",
            short="rough",
            stage="wave_rough",
            sea_state="rough",
            domain_rand=True,
            sensor_noise=True,
            is_ood=False,
            seed_offset=44000,
        ),
    )
    rep = run_module4_benchmark(
        methods=bench_methods, scenarios=bench_scens, n_episodes=1, max_workers=1, verbose=False
    )
    assert rep["decoupled_checks"]["p0_priv12"]["zero_privileged_verified"] is True
    assert rep["decoupled_checks"]["p0_oracle"]["zero_privileged_verified"] is False
    assert rep["total_episodes"] == 2


class _AsyncSmokeFactory:
    """顶层可序列化环境工厂，确保 Windows AsyncVectorEnv spawn 路径也被单测覆盖。"""

    def __init__(self, privileged_obs_mode: str = "v1", aux_target_mode: str = "default") -> None:
        self.privileged_obs_mode = privileged_obs_mode
        self.aux_target_mode = aux_target_mode

    def __call__(self, rank: int, stage: str) -> USVBerthingEnv:
        del rank
        return USVBerthingEnv(
            curriculum_stage=stage,
            history_len=4,
            domain_randomization=True,
            sensor_noise=True,
            max_episode_steps=20,
            privileged_obs_mode=self.privileged_obs_mode,
            aux_target_mode=self.aux_target_mode,
        )


def test_ppo_stage1_priv_gate_and_static_reg_smoke(tmp_path: Path) -> None:
    """阶段 1 门控与静态底牌防背学号正则校验：前置阶段 gate=0，目标阶段线性放大到 1，导出仍严格零特权。"""
    with pytest.raises(ValueError):
        PPOConfig(curriculum_stages=("calm_easy", "wave_mild"), priv_warmup_stage="wave_moderate")
    with pytest.raises(ValueError):
        PPOConfig(priv_warmup_updates=-1)
    with pytest.raises(ValueError):
        PPOConfig(priv_static_noise_std=-0.1)
    with pytest.raises(ValueError):
        PPOConfig(priv_static_dropout=1.0)

    save_dir = tmp_path / "stage1_gate"
    cfg = PPOConfig(
        exp_name="smoke_stage1_gate",
        seed=55,
        device="cpu",
        total_timesteps=512,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=2,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 64),
        use_privileged_critic=True,
        priv_warmup_stage="wave_moderate",
        priv_warmup_updates=2,
        priv_static_noise_std=0.05,
        priv_static_dropout=0.15,
        curriculum_stages=("calm_easy", "wave_mild", "wave_moderate"),
        stage_dr_scales=(0.5, 0.75, 1.0),
        promote_success_rate=0.0,
        promote_min_episodes=1,
        save_dir=str(save_dir),
    )

    summary = train_ppo(_AsyncSmokeFactory(), cfg, use_async_vec=True, verbose=False)
    hist = summary["history"]
    assert len(hist) == 4
    # U1(calm_easy)=0.0, U2(wave_mild)=0.0, U3(wave_moderate)=0.5, U4(wave_moderate)=1.0
    assert hist[0]["stage"] == "calm_easy" and hist[0]["priv_gate"] == pytest.approx(0.0)
    assert hist[1]["stage"] == "wave_mild" and hist[1]["priv_gate"] == pytest.approx(0.0)
    assert hist[2]["stage"] == "wave_moderate" and hist[2]["priv_gate"] == pytest.approx(0.5)
    assert hist[3]["stage"] == "wave_moderate" and hist[3]["priv_gate"] == pytest.approx(1.0)

    info = resolve_actor_obs_config(save_dir / "last_actor.pt")
    assert info["format"] == ACTOR_ONLY_FORMAT
    assert info["zero_privileged_verified"] is True
    assert info["obs_dim"] == 17 * 4


def test_ppo_stage2_priv_v2_dual_critic_and_oracle_smoke(tmp_path: Path) -> None:
    """阶段 2 核验：35D v2 底牌 + 双路融合 Critic + AsyncVectorEnv 门控闭环 + v2 Oracle 上界探针。"""
    with pytest.raises(ValueError):
        PPOConfig(critic_arch="dual", use_privileged_critic=False)
    with pytest.raises(ValueError):
        PPOConfig(critic_arch="bad_arch", use_privileged_critic=True)

    # 1. Dual-Branch Critic + v2 (35D) + staged priv_gate via real AsyncVectorEnv
    dual_dir = tmp_path / "stage2_dual"
    cfg_dual = PPOConfig(
        exp_name="smoke_stage2_dual",
        seed=61,
        device="cpu",
        total_timesteps=512,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=2,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 64),
        critic_arch="dual",
        use_privileged_critic=True,
        priv_warmup_stage="wave_moderate",
        priv_warmup_updates=2,
        curriculum_stages=("calm_easy", "wave_mild", "wave_moderate"),
        stage_dr_scales=(0.5, 0.75, 1.0),
        promote_success_rate=0.0,
        promote_min_episodes=1,
        save_dir=str(dual_dir),
    )
    sum_dual = train_ppo(_AsyncSmokeFactory("v2"), cfg_dual, use_async_vec=True, verbose=False)
    hist = sum_dual["history"]
    assert hist[0]["priv_gate"] == pytest.approx(0.0)
    assert hist[2]["priv_gate"] == pytest.approx(0.5)
    assert hist[3]["priv_gate"] == pytest.approx(1.0)
    assert all(np.isfinite(h["v_loss"]) for h in hist)

    full_ckpt = torch.load(dual_dir / "last_full.pt", map_location="cpu", weights_only=False)
    assert full_ckpt["privileged_dim"] == 35
    assert full_ckpt["critic_arch"] == "dual"
    assert any(k.startswith("critic.priv_encoder.") for k in full_ckpt["model_state_dict"])

    info_dual = resolve_actor_obs_config(dual_dir / "last_actor.pt")
    assert info_dual["format"] == ACTOR_ONLY_FORMAT
    assert info_dual["zero_privileged_verified"] is True
    assert info_dual["obs_dim"] == 17 * 4
    assert info_dual["privileged_obs_mode"] == "v2"

    # 2. v2 Oracle probe (17*4 + 35 = 103D) + benchmark end-to-end compatibility
    oracle_dir = tmp_path / "stage2_oracle_v2"
    cfg_or = PPOConfig(
        exp_name="smoke_stage2_oracle_v2",
        seed=62,
        device="cpu",
        total_timesteps=256,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=1,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 64),
        use_privileged_critic=True,
        oracle_actor=True,
        curriculum_stages=("wave_moderate",),
        save_dir=str(oracle_dir),
    )
    train_ppo(_AsyncSmokeFactory("v2"), cfg_or, use_async_vec=False, verbose=False)
    or_path = oracle_dir / "last_actor.pt"
    with pytest.raises(RuntimeError):
        resolve_actor_obs_config(or_path, allow_oracle=False)
    info_or = resolve_actor_obs_config(or_path, allow_oracle=True)
    assert info_or["format"] == ORACLE_TEACHER_FORMAT
    assert info_or["oracle_priv_dim"] == 35
    assert info_or["obs_dim"] == 17 * 4 + 35
    assert info_or["privileged_obs_mode"] == "v2"

    rep = run_module4_benchmark(
        methods=(
            MethodSpec(
                key="or_v2",
                label="or_v2",
                short="or_v2",
                kind="rl",
                actor_path=str(or_path),
                allow_oracle=True,
            ),
        ),
        scenarios=(
            ScenarioSpec(
                key="mod_mini",
                label="mod",
                short="mod",
                stage="wave_moderate",
                sea_state="moderate",
                domain_rand=True,
                sensor_noise=True,
                is_ood=False,
                seed_offset=46000,
            ),
        ),
        n_episodes=1,
        max_workers=1,
        verbose=False,
    )
    assert rep["total_episodes"] == 1
    assert np.isfinite(rep["metrics"]["or_v2"]["mod_mini"]["episodes"][0]["return"])


def test_ppo_stage3_aux_estimator_and_zero_priv_export_smoke(tmp_path: Path) -> None:
    """阶段 3 核验：训练期 Actor 辅助物理估计头分阶段热身/发力 + 部署权重严格剥离零特权。"""
    with pytest.raises(ValueError):
        PPOConfig(aux_est_coef=0.1, use_privileged_critic=False)
    with pytest.raises(ValueError):
        PPOConfig(aux_est_coef=0.1, use_privileged_critic=True, oracle_actor=True)
    with pytest.raises(ValueError):
        PPOConfig(
            aux_est_coef=0.1,
            use_privileged_critic=True,
            aux_est_warmup_stage="nonexistent_stage",
            curriculum_stages=("calm_easy", "wave_mild"),
        )

    aux_dir = tmp_path / "stage3_aux"
    cfg_aux = PPOConfig(
        exp_name="smoke_stage3_aux",
        seed=71,
        device="cpu",
        total_timesteps=512,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=2,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 64),
        critic_arch="dual",
        use_privileged_critic=True,
        priv_warmup_stage="wave_moderate",
        priv_warmup_updates=2,
        aux_est_coef=0.10,
        aux_est_warmup_stage="wave_mild",
        aux_est_warmup_scale=0.25,
        curriculum_stages=("calm_easy", "wave_mild", "wave_moderate"),
        stage_dr_scales=(0.5, 0.75, 1.0),
        promote_success_rate=0.0,
        promote_min_episodes=1,
        save_dir=str(aux_dir),
    )
    sum_aux = train_ppo(_AsyncSmokeFactory("v2"), cfg_aux, use_async_vec=True, verbose=False)
    hist = sum_aux["history"]
    assert len(hist) == 4
    # 静水 0.0 -> 微浪 0.25 -> 中浪 1.0
    assert hist[0]["stage"] == "calm_easy"
    assert hist[0]["aux_scale"] == pytest.approx(0.0)
    assert hist[1]["stage"] == "wave_mild"
    assert hist[1]["aux_scale"] == pytest.approx(0.25)
    assert hist[2]["stage"] == "wave_moderate"
    assert hist[2]["aux_scale"] == pytest.approx(1.0)
    assert all(np.isfinite(h["aux_loss"]) and np.isfinite(h["aux_mae"]) for h in hist)
    expected_names = {"cur_x_b", "cur_y_b", "mass_off", "lin_damp", "thrust_gain", "wave_hs"}
    assert set(hist[-1]["aux_mae_by_dim"].keys()) == expected_names
    assert all(np.isfinite(v) for v in hist[-1]["aux_mae_by_dim"].values())

    # 完整训练权重应包含 aux_head.*；部署权重必须 100% 剥离 aux_head / priv / critic
    full_ckpt = torch.load(aux_dir / "last_full.pt", map_location="cpu", weights_only=False)
    assert full_ckpt["aux_out_dim"] == 6
    assert any(k.startswith("aux_head.") for k in full_ckpt["model_state_dict"])

    for ckpt_name in ("last_actor.pt", "best_actor.pt"):
        actor_path = aux_dir / ckpt_name
        raw_ckpt = torch.load(actor_path, map_location="cpu", weights_only=False)
        sd_keys = list(raw_ckpt["actor_state_dict"].keys())
        assert all("aux" not in k.lower() and "priv" not in k.lower() and "critic" not in k.lower() for k in sd_keys)
        info = resolve_actor_obs_config(actor_path, allow_oracle=False)
        assert info["format"] == ACTOR_ONLY_FORMAT
        assert info["zero_privileged_verified"] is True
        assert info["obs_dim"] == 17 * 4

    # 加载部署态独立 Actor 与训练态 actor_state_dict 数值完全一致
    standalone, _ = load_standalone_actor(aux_dir / "last_actor.pt", device="cpu", allow_oracle=False)
    sample_obs = np.zeros(17 * 4, dtype=np.float32)
    act = standalone.act_deterministic(sample_obs, device="cpu")
    assert act.shape == (2,)
    assert np.all(np.isfinite(act))
    assert np.all(np.abs(act) <= 1.0)

    # 验证 aux_head 的构建不扰动 actor/critic 初始权重及外部 PyTorch RNG 流（保证控制变量严格对齐）
    from marine_visdock.algos.ppo import ActorCritic

    torch.manual_seed(1234)
    ac_no_aux = ActorCritic(68, 2, 35, (64, 64), critic_hidden_dims=(128, 64), critic_arch="dual", aux_out_dim=0)
    r_no_aux = torch.randn(4)
    torch.manual_seed(1234)
    ac_with_aux = ActorCritic(68, 2, 35, (64, 64), critic_hidden_dims=(128, 64), critic_arch="dual", aux_out_dim=6)
    r_with_aux = torch.randn(4)
    for k, v in ac_no_aux.actor.state_dict().items():
        assert torch.equal(v, ac_with_aux.actor.state_dict()[k])
    for k, v in ac_no_aux.critic.state_dict().items():
        assert torch.equal(v, ac_with_aux.critic.state_dict()[k])
    assert torch.equal(r_no_aux, r_with_aux)


def test_ppo_stage3_aux_sync_priv_gate_smoke(tmp_path: Path) -> None:
    """阶段 3 路线 B 核验：aux_sync_priv_gate=True 参数校验及 aux_scale 与 Critic priv_gate 精确同步平滑爬坡。"""
    with pytest.raises(ValueError):
        PPOConfig(
            use_privileged_critic=True,
            priv_warmup_stage="calm_std",
            aux_est_coef=0.0,
            aux_sync_priv_gate=True,
        )
    with pytest.raises(ValueError):
        PPOConfig(
            use_privileged_critic=True,
            priv_warmup_stage="",
            aux_est_coef=0.03,
            aux_sync_priv_gate=True,
        )

    sync_dir = tmp_path / "stage3_aux_sync"
    cfg_sync = PPOConfig(
        exp_name="smoke_stage3_aux_sync",
        seed=73,
        device="cpu",
        total_timesteps=512,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=2,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 64),
        critic_arch="dual",
        use_privileged_critic=True,
        priv_warmup_stage="wave_moderate",
        priv_warmup_updates=2,
        aux_est_coef=0.03,
        aux_sync_priv_gate=True,
        curriculum_stages=("calm_easy", "wave_mild", "wave_moderate"),
        stage_dr_scales=(0.5, 0.75, 1.0),
        promote_success_rate=0.0,
        promote_min_episodes=1,
        save_dir=str(sync_dir),
    )
    sum_sync = train_ppo(_AsyncSmokeFactory("v2"), cfg_sync, use_async_vec=True, verbose=False)
    hist = sum_sync["history"]
    assert len(hist) == 4
    # 静水 0.0 -> 微浪 0.0 -> 中浪第 1 轮 0.5 -> 中浪第 2 轮 1.0，全程与 priv_gate 精确相等
    expected = [
        ("calm_easy", 0.0),
        ("wave_mild", 0.0),
        ("wave_moderate", 0.5),
        ("wave_moderate", 1.0),
    ]
    for row, (exp_stage, exp_gate) in zip(hist, expected):
        assert row["stage"] == exp_stage
        assert row["priv_gate"] == pytest.approx(exp_gate)
        assert row["aux_scale"] == pytest.approx(exp_gate)

    for ckpt_name in ("last_actor.pt", "best_actor.pt"):
        info = resolve_actor_obs_config(sync_dir / ckpt_name, allow_oracle=False)
        assert info["format"] == ACTOR_ONLY_FORMAT
        assert info["zero_privileged_verified"] is True


def test_ppo_stage4_residual_critic_parity_and_pure6_smoke(tmp_path: Path) -> None:
    """阶段 4 核验（优化 1+2）：ResidualCritic 在 gate=0 时与对称基线逐比特等价 + pure6 净化物理目标端到端训练。"""
    from marine_visdock.algos.ppo import ActorCritic

    with pytest.raises(ValueError):
        PPOConfig(critic_arch="residual", use_privileged_critic=False)
    with pytest.raises(ValueError):
        USVBerthingEnv(curriculum_stage="calm_easy", privileged_obs_mode="v1", aux_target_mode="pure6")

    env_p6 = USVBerthingEnv(curriculum_stage="wave_moderate", privileged_obs_mode="v2", aux_target_mode="pure6")
    try:
        assert env_p6.aux_target_indices == (27, 28, 18, 25, 33, 34)
        assert env_p6.aux_target_names == (
            "cur_x_b",
            "cur_y_b",
            "mass_off",
            "thrust_gain",
            "true_thrust_l",
            "true_thrust_r",
        )
    finally:
        env_p6.close()

    # 1. 验证同种子下 ResidualCritic 主路与对称 Critic 逐比特一致且不污染全局 RNG
    torch.manual_seed(2026)
    ac_sym = ActorCritic(
        obs_dim=68,
        act_dim=2,
        privileged_dim=0,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 64),
    )
    r_sym = torch.randn(4)

    torch.manual_seed(2026)
    ac_res = ActorCritic(
        obs_dim=68,
        act_dim=2,
        privileged_dim=35,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 64),
        critic_arch="residual",
    )
    r_res = torch.randn(4)

    assert torch.equal(r_sym, r_res)
    for k, v in ac_sym.actor.state_dict().items():
        assert torch.equal(v, ac_res.actor.state_dict()[k])
    for k, v in ac_sym.critic.state_dict().items():
        assert torch.equal(v, ac_res.critic.obs_critic.state_dict()[k])

    # priv_gate == 0 时前向与主路梯度逐比特等价，残差分支零梯度
    obs_t = torch.randn(8, 68)
    priv_t = torch.randn(8, 35)
    ac_res.set_priv_gate(0.0)
    v_sym = ac_sym.get_value(obs_t)
    v_res0 = ac_res.get_value(obs_t, priv_t)
    assert torch.equal(v_sym, v_res0)
    (v_sym.sum()).backward()
    (v_res0.sum()).backward()
    for p_s, p_r in zip(ac_sym.critic.parameters(), ac_res.critic.obs_critic.parameters()):
        assert p_s.grad is not None and p_r.grad is not None
        assert torch.equal(p_s.grad, p_r.grad)
    assert all(p.grad is None for p in ac_res.critic.priv_encoder.parameters())
    assert all(p.grad is None for p in ac_res.critic.res_head.parameters())

    # priv_gate > 0 时初值零扰动且末层立刻收到非零梯度
    ac_res.zero_grad()
    ac_res.set_priv_gate(0.5)
    v_res_half = ac_res.get_value(obs_t, priv_t)
    assert torch.allclose(v_sym.detach(), v_res_half, atol=1e-6)
    (v_res_half.sum()).backward()
    assert ac_res.critic.res_head[-1].weight.grad is not None
    assert float(ac_res.critic.res_head[-1].weight.grad.abs().sum().item()) > 0.0

    # 2. 端到端 AsyncVectorEnv 训练：ResidualCritic + pure6 + 隐式同步门控
    res_dir = tmp_path / "stage4_res_pure6"
    cfg_res = PPOConfig(
        exp_name="smoke_stage4_res_pure6",
        seed=81,
        device="cpu",
        total_timesteps=512,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=2,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 64),
        critic_arch="residual",
        use_privileged_critic=True,
        priv_warmup_stage="wave_moderate",
        priv_warmup_updates=2,
        aux_est_coef=0.05,
        aux_mode="implicit",
        aux_sync_priv_gate=True,
        curriculum_stages=("calm_easy", "wave_mild", "wave_moderate"),
        stage_dr_scales=(0.5, 0.75, 1.0),
        promote_success_rate=0.0,
        promote_min_episodes=1,
        save_dir=str(res_dir),
    )
    sum_res = train_ppo(_AsyncSmokeFactory("v2", "pure6"), cfg_res, use_async_vec=True, verbose=False)
    hist = sum_res["history"]
    assert len(hist) == 4
    expected_pure6 = {"cur_x_b", "cur_y_b", "mass_off", "thrust_gain", "true_thrust_l", "true_thrust_r"}
    assert set(hist[-1]["aux_mae_by_dim"].keys()) == expected_pure6
    assert hist[0]["priv_gate"] == pytest.approx(0.0)
    assert hist[0]["aux_scale"] == pytest.approx(0.0)
    assert hist[2]["priv_gate"] == pytest.approx(0.5)
    assert hist[2]["aux_scale"] == pytest.approx(0.5)

    for ckpt_name in ("last_actor.pt", "best_actor.pt"):
        info = resolve_actor_obs_config(res_dir / ckpt_name, allow_oracle=False)
        assert info["format"] == ACTOR_ONLY_FORMAT
        assert info["zero_privileged_verified"] is True
        assert info["explicit_est_dim"] == 0


def test_ppo_stage4_explicit_obs_estimator_and_zero_priv_deploy_smoke(tmp_path: Path) -> None:
    """阶段 4 核验（优化 1+2+3）：显式纯常规观测物理估计器梯度解耦、零特权导出与官方评测兼容。"""
    from marine_visdock.algos.ppo import ActorCritic

    with pytest.raises(ValueError):
        PPOConfig(use_privileged_critic=True, aux_mode="explicit", aux_est_coef=0.0)
    with pytest.raises(ValueError):
        PPOConfig(
            use_privileged_critic=True,
            priv_warmup_stage="calm_std",
            aux_mode="explicit",
            aux_est_coef=1.0,
            aux_sync_priv_gate=True,
        )
    with pytest.raises(ValueError):
        PPOConfig(
            use_privileged_critic=True,
            aux_mode="explicit",
            aux_est_coef=1.0,
            aux_est_warmup_stage="calm_std",
        )
    with pytest.raises(ValueError):
        PPOConfig(use_privileged_critic=True, oracle_actor=True, aux_mode="explicit", aux_est_coef=1.0)

    # 1. 验证 stop_grad 梯度严格隔离 & mean_net 估计器输入列零初始化
    ac_exp = ActorCritic(
        obs_dim=68,
        act_dim=2,
        privileged_dim=35,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 64),
        critic_arch="residual",
        aux_out_dim=6,
        aux_mode="explicit",
    )
    assert ac_exp.aux_head is None
    assert ac_exp.actor.obs_estimator is not None
    assert torch.all(ac_exp.actor.mean_net[0].weight[:, 68:] == 0.0)

    obs_t = torch.randn(6, 68)
    priv_t = torch.randn(6, 35)
    mean_t, _, _, _, est_t = ac_exp.get_distribution_value_and_aux(obs_t, priv_t)
    assert est_t is not None and est_t.shape == (6, 6)

    # 策略 loss 反向传播不得流向 obs_estimator
    mean_t.sum().backward()
    assert all(p.grad is None for p in ac_exp.actor.obs_estimator.parameters())
    assert ac_exp.actor.mean_net[0].weight.grad is not None

    # 估计器 loss 反向传播不得流向 mean_net
    ac_exp.zero_grad()
    _, _, _, _, est_t2 = ac_exp.get_distribution_value_and_aux(obs_t, priv_t)
    assert est_t2 is not None
    est_t2.pow(2).mean().backward()
    assert all(p.grad is None for p in ac_exp.actor.mean_net.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in ac_exp.actor.obs_estimator.parameters())

    # 2. 端到端 AsyncVectorEnv 训练 + 部署权重校验 + 官方评测管线兼容
    exp_dir = tmp_path / "stage4_explicit_est"
    cfg_exp = PPOConfig(
        exp_name="smoke_stage4_explicit_est",
        seed=83,
        device="cpu",
        total_timesteps=512,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=2,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 64),
        critic_arch="residual",
        use_privileged_critic=True,
        priv_warmup_stage="wave_moderate",
        priv_warmup_updates=2,
        aux_est_coef=1.0,
        aux_mode="explicit",
        est_lr_ratio=0.5,
        curriculum_stages=("calm_easy", "wave_mild", "wave_moderate"),
        stage_dr_scales=(0.5, 0.75, 1.0),
        promote_success_rate=0.0,
        promote_min_episodes=1,
        save_dir=str(exp_dir),
    )
    sum_exp = train_ppo(_AsyncSmokeFactory("v2", "pure6"), cfg_exp, use_async_vec=True, verbose=False)
    hist = sum_exp["history"]
    assert len(hist) == 4
    expected_pure6 = {"cur_x_b", "cur_y_b", "mass_off", "thrust_gain", "true_thrust_l", "true_thrust_r"}
    assert set(hist[-1]["aux_mae_by_dim"].keys()) == expected_pure6
    assert all(np.isfinite(h["aux_loss"]) and np.isfinite(h["aux_mae"]) for h in hist)

    for ckpt_name in ("last_actor.pt", "best_actor.pt"):
        actor_path = exp_dir / ckpt_name
        raw = torch.load(actor_path, map_location="cpu", weights_only=False)
        sd_keys = list(raw["actor_state_dict"].keys())
        assert any(k.startswith("obs_estimator.") for k in sd_keys)
        assert all("aux" not in k.lower() and "priv" not in k.lower() and "critic" not in k.lower() for k in sd_keys)
        info = resolve_actor_obs_config(actor_path, allow_oracle=False)
        assert info["format"] == ACTOR_ONLY_FORMAT
        assert info["zero_privileged_verified"] is True
        assert info["explicit_est_dim"] == 6
        assert info["obs_dim"] == 68
        assert info["regular_obs_dim"] == 68

        loaded, _ = load_standalone_actor(actor_path, device="cpu", allow_oracle=False)
        act = loaded.act_deterministic(np.zeros(68, dtype=np.float32), device="cpu")
        assert act.shape == (2,) and np.all(np.isfinite(act)) and np.all(np.abs(act) <= 1.0)

    # 3. 篡改保护测试：若伪造 obs_estimator 输入维数包含特权维，必须被 resolve_actor_obs_config 拦截
    tampered_path = tmp_path / "tampered_est_actor.pt"
    raw_last = torch.load(exp_dir / "last_actor.pt", map_location="cpu", weights_only=False)
    raw_last["actor_state_dict"]["obs_estimator.0.weight"] = torch.zeros(128, 68 + 35)
    torch.save(raw_last, tampered_path)
    with pytest.raises(RuntimeError, match="Decoupling violation"):
        resolve_actor_obs_config(tampered_path, allow_oracle=False)

    # 4. 官方评测管线端到端兼容校验（allow_oracle=False）
    mini_scens = (
        ScenarioSpec(
            key="mod_mini",
            label="中浪验证",
            short="mod",
            stage="wave_moderate",
            sea_state="moderate",
            domain_rand=True,
            sensor_noise=True,
            is_ood=False,
            seed_offset=85000,
        ),
    )
    rep = run_module4_benchmark(
        methods=(
            MethodSpec(
                key="exp_est",
                label="显式估计器",
                short="exp",
                kind="rl",
                actor_path=str(exp_dir / "last_actor.pt"),
                allow_oracle=False,
            ),
        ),
        scenarios=mini_scens,
        n_episodes=1,
        max_workers=1,
        verbose=False,
    )
    assert rep["decoupled_checks"]["exp_est"]["zero_privileged_verified"] is True
    assert rep["decoupled_checks"]["exp_est"]["explicit_est_dim"] == 6
    assert np.isfinite(rep["metrics"]["exp_est"]["mod_mini"]["episodes"][0]["return"])


def test_ppo_stage4_pure9_and_aux_cosine_decay_smoke(tmp_path: Path) -> None:
    """验证 pure9 9维目标（pure6 + 去噪速度 u,v,r）与 implicit 辅助余弦退火调度。"""
    # 1. 非法配置快速失败校验
    with pytest.raises(ValueError, match="aux_decay_end_scale"):
        PPOConfig(aux_decay_end_scale=-0.1)
    with pytest.raises(ValueError, match="aux_decay_end_scale"):
        PPOConfig(
            use_privileged_critic=True,
            aux_mode="explicit",
            aux_est_coef=1.0,
            aux_decay_end_scale=0.15,
        )

    # 2. pure9 + 同步门控 + 末期余弦退火端到端训练与零特权导出验证
    run_dir = tmp_path / "stage4_pure9_decay"
    cfg = PPOConfig(
        exp_name="smoke_stage4_pure9_decay",
        seed=89,
        device="cpu",
        total_timesteps=768,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=2,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 64),
        critic_arch="residual",
        use_privileged_critic=True,
        priv_warmup_stage="wave_moderate",
        priv_warmup_updates=1,
        aux_est_coef=0.05,
        aux_mode="implicit",
        aux_sync_priv_gate=True,
        aux_decay_end_scale=0.15,
        lr_decay_after_final_stage=True,
        curriculum_stages=("calm_easy", "wave_moderate"),
        stage_dr_scales=(0.5, 1.0),
        promote_success_rate=0.0,
        promote_min_episodes=1,
        save_dir=str(run_dir),
    )
    summary = train_ppo(_AsyncSmokeFactory("v2", "pure9"), cfg, use_async_vec=True, verbose=False)
    hist = summary["history"]
    assert len(hist) == 6
    expected_pure9 = {
        "cur_x_b", "cur_y_b", "mass_off", "thrust_gain",
        "true_thrust_l", "true_thrust_r", "true_u", "true_v", "true_r",
    }
    assert set(hist[-1]["aux_mae_by_dim"].keys()) == expected_pure9
    # 静水首轮门控为 0；进最终阶段后先达 1.0，随后余弦单调衰减，末轮收敛至 0.15
    assert hist[0]["aux_scale"] == pytest.approx(0.0, abs=1e-9)
    final_stage_scales = [h["aux_scale"] for h in hist if h["stage"] == "wave_moderate"]
    assert len(final_stage_scales) >= 2
    assert final_stage_scales[0] == pytest.approx(1.0, abs=1e-6)
    assert final_stage_scales[-1] == pytest.approx(0.15, abs=1e-6)
    assert all(a >= b - 1e-9 for a, b in zip(final_stage_scales, final_stage_scales[1:]))

    info = resolve_actor_obs_config(run_dir / "last_actor.pt", allow_oracle=False)
    assert info["format"] == ACTOR_ONLY_FORMAT
    assert info["zero_privileged_verified"] is True
    assert info["explicit_est_dim"] == 0


def test_ppo_pre_final_min_std_floor_and_release_smoke(tmp_path: Path) -> None:
    """验证 pre_final_min_std 前置阶段托底、参数本体同步钳位、进入最终阶段平滑解除及零特权导出。"""
    with pytest.raises(ValueError, match="pre_final_min_std"):
        PPOConfig(pre_final_min_std=-0.1)
    with pytest.raises(ValueError, match="pre_final_min_std"):
        PPOConfig(pre_final_min_std=1.5)

    # 故意以极小 init_log_std=-2.0 (std≈0.135) 起步，验证前置阶段立即被托起到 0.25，进最终阶段立即解除下界
    run_dir = tmp_path / "pre_final_std_floor"
    cfg = PPOConfig(
        exp_name="smoke_pre_final_min_std",
        seed=91,
        device="cpu",
        total_timesteps=512,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=2,
        hidden_dims=(64, 64),
        critic_hidden_dims=(128, 64),
        critic_arch="residual",
        use_privileged_critic=True,
        init_log_std=-2.0,
        pre_final_min_std=0.25,
        curriculum_stages=("calm_easy", "wave_mixed"),
        stage_dr_scales=(0.5, 1.0),
        promote_success_rate=0.0,
        promote_min_episodes=1,
        save_dir=str(run_dir),
    )
    summary = train_ppo(_AsyncSmokeFactory("v2", "pure6"), cfg, use_async_vec=False, verbose=False)
    hist = summary["history"]
    assert len(hist) == 4
    # 第 1 轮在 calm_easy：托底必须立刻把有效标准差与参数本体抬到 >= 0.25
    assert hist[0]["stage"] == "calm_easy"
    assert hist[0]["min_action_std"] == pytest.approx(0.25, abs=1e-5)
    assert hist[0]["action_std"] >= 0.25 - 1e-5
    # 晋级到最终阶段 wave_mixed 后：托底立刻解除回默认 exp(-2.5)，且首轮不会断崖跌回 0.135
    final_rows = [h for h in hist if h["stage"] == "wave_mixed"]
    assert len(final_rows) >= 2
    assert final_rows[0]["min_action_std"] == pytest.approx(float(np.exp(-2.5)), abs=1e-5)
    assert final_rows[0]["action_std"] > 0.20

    # 核对模型参数本体与导出零特权合规
    full_ckpt = torch.load(run_dir / "last_full.pt", map_location="cpu", weights_only=False)
    assert full_ckpt["meta"]["pre_final_min_std"] == pytest.approx(0.25)
    info = resolve_actor_obs_config(run_dir / "last_actor.pt", allow_oracle=False)
    assert info["format"] == ACTOR_ONLY_FORMAT
    assert info["zero_privileged_verified"] is True
