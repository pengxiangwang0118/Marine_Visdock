"""Opt-in reward shaping (R1-R4, R6, and R5 finite-horizon timeout) and skip-val-ineligible unit & parity tests."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from marine_visdock.algos import PPOConfig, load_standalone_actor, train_ppo
from marine_visdock.envs import USVBerthingEnv
from marine_visdock.envs.berthing_env import parse_reward_overrides


def test_parse_reward_overrides_defaults_and_rejections() -> None:
    assert parse_reward_overrides() is None
    assert parse_reward_overrides(profiles=[], params=[]) is None
    assert parse_reward_overrides(params=["r1.k=1.0"]) is None  # r1.enabled still False

    cfg_r1 = parse_reward_overrides(profiles=["R1"], params=["r1.k=1.1", "r1.d_far=4.4"])
    assert cfg_r1 is not None
    assert cfg_r1["r1.enabled"] is True
    assert cfg_r1["r2.enabled"] is False
    assert cfg_r1["r1.k"] == pytest.approx(1.1)
    assert cfg_r1["r1.d_far"] == pytest.approx(4.4)

    # Strict allowlist: reject unknown, physics, safety, success, and non-finite keys
    for bad_key in ("pos_tol_m=0.8", "fender_safe_force_n=300", "dock_crash_force_n=100", "foo.bar=1.0"):
        with pytest.raises(ValueError):
            parse_reward_overrides(profiles=["R1"], params=[bad_key])
    with pytest.raises(ValueError):
        parse_reward_overrides(profiles=["R99"])
    with pytest.raises(ValueError):
        parse_reward_overrides(profiles=["R1"], params=["r1.k=nan"])
    with pytest.raises(ValueError):
        parse_reward_overrides(profiles=["R1"], params=["r1.d_far=2.0"])  # <= d_near


def test_default_off_exact_bit_for_bit_parity() -> None:
    e_base = USVBerthingEnv(curriculum_stage="wave_moderate", history_len=8, domain_randomization=True, sensor_noise=True)
    e_none = USVBerthingEnv(
        curriculum_stage="wave_moderate",
        history_len=8,
        domain_randomization=True,
        sensor_noise=True,
        reward_overrides=None,
    )
    o1, _ = e_base.reset(seed=777)
    o2, _ = e_none.reset(seed=777)
    assert np.array_equal(o1, o2)
    rng = np.random.default_rng(123)
    for _ in range(30):
        act = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        o1, r1, t1, tr1, i1 = e_base.step(act)
        o2, r2, t2, tr2, i2 = e_none.step(act)
        assert np.array_equal(o1, o2)
        assert r1 == r2
        assert t1 == t2 and tr1 == tr2
        assert i1["event"] == i2["event"]
        assert i1["r1_potential_next"] == 0.0
        if t1 or tr1:
            break
    e_base.close()
    e_none.close()


def test_r1_stage_scope_stationary_and_telescoping_pbrs() -> None:
    r1_cfg = parse_reward_overrides(profiles=["R1"])
    assert r1_cfg is not None

    # Inactive in wave_moderate / wave_mixed -> exact match to baseline
    e_base = USVBerthingEnv(curriculum_stage="wave_moderate")
    e_r1 = USVBerthingEnv(curriculum_stage="wave_moderate", reward_overrides=r1_cfg)
    e_base.reset(seed=42)
    e_r1.reset(seed=42)
    act = np.array([0.4, 0.4], dtype=np.float32)
    _, rb, _, _, _ = e_base.step(act)
    _, rr, _, _, info_r = e_r1.step(act)
    assert rb == rr
    assert info_r["r1_potential_next"] == 0.0
    e_base.close()
    e_r1.close()

    # Active in calm_easy: verify inward motion gets positive delta, stationary is <= 0, and PBRS telescoping holds
    e_base = USVBerthingEnv(curriculum_stage="calm_easy")
    e_r1 = USVBerthingEnv(curriculum_stage="calm_easy", reward_overrides=r1_cfg)
    opts = {"init_pos": (-3.5, 0.0), "init_yaw": 0.0, "init_vel_body": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)}
    e_base.reset(seed=10, options=opts)
    e_r1.reset(seed=10, options=opts)
    phi0 = e_r1._prev_r1_pot
    assert phi0 > 0.0

    # Stationary zero-thrust step: delta_r1 <= 0 (no loitering bonus)
    _, rb0, _, _, _ = e_base.step(np.zeros(2, dtype=np.float32))
    _, rr0, _, _, _ = e_r1.step(np.zeros(2, dtype=np.float32))
    assert (rr0 - rb0) <= 1e-6

    # Drive forward into berth and verify discounted shaping sum equals gamma^T * Phi(s_T) - Phi(s_0)
    e_base.reset(seed=11, options=opts)
    e_r1.reset(seed=11, options=opts)
    phi0 = e_r1._prev_r1_pot
    gamma = float(r1_cfg["r1.gamma"])
    disc_sum = 0.0
    t = 0
    last_phi = phi0
    for t in range(1, 200):
        act = np.array([0.8, 0.8], dtype=np.float32)
        _, rb, tb, trb, _ = e_base.step(act)
        _, rr, tr, trr, ir = e_r1.step(act)
        assert tb == tr and trb == trr
        disc_sum += (gamma ** (t - 1)) * (rr - rb)
        last_phi = float(ir["r1_potential_next"])
        if tr or trr:
            if tr:
                assert last_phi == 0.0
            break
    expected = (gamma**t) * last_phi - phi0
    assert disc_sum == pytest.approx(expected, abs=1e-6)
    e_base.close()
    e_r1.close()


def test_r2_directional_braking_and_inner_identity() -> None:
    r2_cfg = parse_reward_overrides(profiles=["R2"])
    assert r2_cfg is not None

    # Inside d <= 0.40 m -> exact match to baseline (w_r2 == 0)
    e_base = USVBerthingEnv(curriculum_stage="calm_easy")
    e_r2 = USVBerthingEnv(curriculum_stage="calm_easy", reward_overrides=r2_cfg)
    inner_opts = {"init_pos": (-0.20, 0.0), "init_yaw": 0.0, "init_vel_body": (0.15, 0.0, 0.0, 0.0, 0.0, 0.0)}
    e_base.reset(seed=1, options=inner_opts)
    e_r2.reset(seed=1, options=inner_opts)
    _, rb, _, _, _ = e_base.step(np.zeros(2, dtype=np.float32))
    _, rr, _, _, _ = e_r2.step(np.zeros(2, dtype=np.float32))
    assert rr == pytest.approx(rb, abs=1e-12)

    # At d = 1.5 m: fast closing (u=+0.95) gets penalized MORE than reversing away (u=-0.95) relative to baseline
    fast_in = {"init_pos": (-1.50, 0.0), "init_yaw": 0.0, "init_vel_body": (0.95, 0.0, 0.0, 0.0, 0.0, 0.0)}
    fast_out = {"init_pos": (-1.50, 0.0), "init_yaw": 0.0, "init_vel_body": (-0.95, 0.0, 0.0, 0.0, 0.0, 0.0)}
    e_base.reset(seed=2, options=fast_in)
    e_r2.reset(seed=2, options=fast_in)
    _, rb_in, _, _, _ = e_base.step(np.zeros(2, dtype=np.float32))
    _, rr_in, _, _, _ = e_r2.step(np.zeros(2, dtype=np.float32))
    diff_in = rr_in - rb_in

    e_base.reset(seed=2, options=fast_out)
    e_r2.reset(seed=2, options=fast_out)
    _, rb_out, _, _, _ = e_base.step(np.zeros(2, dtype=np.float32))
    _, rr_out, _, _, _ = e_r2.step(np.zeros(2, dtype=np.float32))
    diff_out = rr_out - rb_out

    assert diff_in < 0.0  # Closing faster than v_ref incurs extra braking penalty
    assert diff_out > 0.0  # Retreating/braking away has reduced isotropic speed penalty (eta=0.35)
    e_base.close()
    e_r2.close()


def test_r3_pre_entrance_lateral_yaw_clearance() -> None:
    r3_cfg = parse_reward_overrides(profiles=["R3"])
    assert r3_cfg is not None
    e_base = USVBerthingEnv(curriculum_stage="calm_easy")
    e_r3 = USVBerthingEnv(curriculum_stage="calm_easy", reward_overrides=r3_cfg)

    # Centered & straight at x=-2.2 -> zero penalty (|y|+rho_y = 0.54 <= 0.94)
    centered = {"init_pos": (-2.2, 0.0), "init_yaw": 0.0, "init_vel_body": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)}
    e_base.reset(seed=3, options=centered)
    e_r3.reset(seed=3, options=centered)
    _, rb0, _, _, _ = e_base.step(np.zeros(2, dtype=np.float32))
    _, rr0, _, _, _ = e_r3.step(np.zeros(2, dtype=np.float32))
    assert rr0 == pytest.approx(rb0, abs=1e-12)

    # Off-center + skewed yaw at x=-2.2, y=0.75, yaw=30deg -> strict negative penalty <= -0.035
    skewed = {"init_pos": (-2.2, 0.75), "init_yaw": float(np.deg2rad(30.0)), "init_vel_body": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)}
    e_base.reset(seed=4, options=skewed)
    e_r3.reset(seed=4, options=skewed)
    _, rb1, _, _, _ = e_base.step(np.zeros(2, dtype=np.float32))
    _, rr1, _, _, _ = e_r3.step(np.zeros(2, dtype=np.float32))
    assert -0.0351 <= (rr1 - rb1) < -0.01

    # Far outside x=-4.5 -> zero penalty
    far_out = {"init_pos": (-4.5, 1.5), "init_yaw": float(np.deg2rad(45.0)), "init_vel_body": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)}
    e_base.reset(seed=5, options=far_out)
    e_r3.reset(seed=5, options=far_out)
    _, rb2, _, _, _ = e_base.step(np.zeros(2, dtype=np.float32))
    _, rr2, _, _, _ = e_r3.step(np.zeros(2, dtype=np.float32))
    assert rr2 == pytest.approx(rb2, abs=1e-12)
    e_base.close()
    e_r3.close()


def test_r4_episode_peak_fender_credit_bounded_and_reset() -> None:
    r4_cfg = parse_reward_overrides(profiles=["R4"], params=["r4.k=1.0"])
    assert r4_cfg is not None
    e_base = USVBerthingEnv(curriculum_stage="calm_easy")
    e_r4 = USVBerthingEnv(curriculum_stage="calm_easy", reward_overrides=r4_cfg)

    # Push laterally into side fender to trigger >180 N contact and verify total extra penalty in [-1.0, 0.0]
    opts = {"init_pos": (0.0, 0.45), "init_yaw": float(np.deg2rad(35.0)), "init_vel_body": (0.6, 0.2, 0.0, 0.0, 0.0, 0.0)}
    e_base.reset(seed=9, options=opts)
    e_r4.reset(seed=9, options=opts)
    total_extra = 0.0
    max_f = 0.0
    for _ in range(40):
        act = np.array([0.8, -0.2], dtype=np.float32)
        _, rb, tb, trb, _ = e_base.step(act)
        _, rr, tr, trr, ir = e_r4.step(act)
        extra = rr - rb
        assert extra <= 1e-12
        total_extra += extra
        max_f = max(max_f, float(ir["fender_force_n"]))
        if tr or trr:
            break
    assert -1.0 - 1e-6 <= total_extra <= 0.0
    if max_f > 180.0:
        assert total_extra < -0.24

    # Reset clears peak tracker cleanly
    e_r4.reset(seed=9, options={"init_pos": (-3.0, 0.0), "init_yaw": 0.0})
    assert e_r4._r4_peak_risk == 0.0
    e_base.close()
    e_r4.close()


def test_r6_outer_berth_stall_penalty_scope_and_gates() -> None:
    r6_cfg = parse_reward_overrides(profiles=["R6"])
    assert r6_cfg is not None
    assert r6_cfg["r6.enabled"] is True
    assert r6_cfg["r6.include_mild"] is False

    # Invalid R6 bounds must be rejected
    with pytest.raises(ValueError):
        parse_reward_overrides(profiles=["R6"], params=["r6.d_start=0.5"])
    with pytest.raises(ValueError):
        parse_reward_overrides(profiles=["R6"], params=["r6.k=0.5"])

    # Default R6 is strictly inactive in wave_mild / wave_moderate / wave_mixed (bit-for-bit identical)
    for st in ("wave_mild", "wave_moderate", "wave_mixed"):
        eb = USVBerthingEnv(curriculum_stage=st)
        er = USVBerthingEnv(curriculum_stage=st, reward_overrides=r6_cfg)
        opts = {"init_pos": (-3.5, 1.5), "init_yaw": 0.0, "init_vel_body": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)}
        eb.reset(seed=1, options=opts)
        er.reset(seed=1, options=opts)
        _, rb, _, _, _ = eb.step(np.zeros(2, dtype=np.float32))
        _, rr, _, _, _ = er.step(np.zeros(2, dtype=np.float32))
        assert rr == rb
        eb.close()
        er.close()

    # In calm_easy: parked outside at (-3.5, +1.5) gets full -r6.k penalty (-0.045)
    eb = USVBerthingEnv(curriculum_stage="calm_easy")
    er = USVBerthingEnv(curriculum_stage="calm_easy", reward_overrides=r6_cfg)
    parked = {"init_pos": (-3.5, 1.5), "init_yaw": 0.0, "init_vel_body": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)}
    eb.reset(seed=2, options=parked)
    er.reset(seed=2, options=parked)
    _, rb_park, _, _, _ = eb.step(np.zeros(2, dtype=np.float32))
    _, rr_park, _, _, _ = er.step(np.zeros(2, dtype=np.float32))
    assert (rr_park - rb_park) == pytest.approx(-float(r6_cfg["r6.k"]), abs=1e-6)

    # In calm_easy: briskly approaching from (-3.5, 0.0) at u=0.50 m/s pays ZERO R6 penalty
    moving = {"init_pos": (-3.5, 0.0), "init_yaw": 0.0, "init_vel_body": (0.50, 0.0, 0.0, 0.0, 0.0, 0.0)}
    eb.reset(seed=3, options=moving)
    er.reset(seed=3, options=moving)
    _, rb_mov, _, _, _ = eb.step(np.array([0.4, 0.4], dtype=np.float32))
    _, rr_mov, _, _, _ = er.step(np.array([0.4, 0.4], dtype=np.float32))
    assert rr_mov == pytest.approx(rb_mov, abs=1e-12)

    # In calm_easy: inside d <= 1.6 m braking at speed=0 pays ZERO R6 penalty
    inside = {"init_pos": (-1.2, 0.0), "init_yaw": 0.0, "init_vel_body": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)}
    eb.reset(seed=4, options=inside)
    er.reset(seed=4, options=inside)
    _, rb_in, _, _, _ = eb.step(np.zeros(2, dtype=np.float32))
    _, rr_in, _, _, _ = er.step(np.zeros(2, dtype=np.float32))
    assert rr_in == pytest.approx(rb_in, abs=1e-12)
    eb.close()
    er.close()

    # Optional r6.include_mild=true activates in wave_mild while staying off in wave_moderate
    r6_mild = parse_reward_overrides(profiles=["R6"], params=["r6.include_mild=true"])
    assert r6_mild is not None
    eb_m = USVBerthingEnv(curriculum_stage="wave_mild")
    er_m = USVBerthingEnv(curriculum_stage="wave_mild", reward_overrides=r6_mild)
    eb_m.reset(seed=5, options=parked)
    er_m.reset(seed=5, options=parked)
    _, rb_m, _, _, _ = eb_m.step(np.zeros(2, dtype=np.float32))
    _, rr_m, _, _, _ = er_m.step(np.zeros(2, dtype=np.float32))
    assert (rr_m - rb_m) < -0.02
    eb_m.close()
    er_m.close()


def test_skip_val_ineligible_exact_weight_parity_and_r5_finite_smoke(tmp_path: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_ppo as train_cli  # type: ignore

    r1_cfg = parse_reward_overrides(profiles=["R1"])
    factory_r1 = train_cli.BerthingEnvFactory(
        history_len=4,
        domain_rand=False,
        sensor_noise=False,
        privileged_obs_mode="v2",
        reward_overrides=r1_cfg,
    )
    # Must be picklable for Windows AsyncVectorEnv spawn
    assert pickle.loads(pickle.dumps(factory_r1)).reward_overrides == r1_cfg

    factory_val = train_cli.BerthingEnvFactory(
        history_len=4,
        domain_rand=False,
        sensor_noise=False,
        privileged_obs_mode="v2",
        reward_overrides=None,
    )

    # 1. Exact bit-for-bit weight parity: skip_val_ineligible=False vs True
    common = dict(
        seed=123,
        device="cpu",
        total_timesteps=512,  # 4 updates x 2 envs x 64 steps
        num_envs=2,
        num_steps=64,
        num_minibatches=2,
        update_epochs=2,
        use_privileged_critic=True,
        critic_arch="residual",
        curriculum_stages=("calm_easy", "wave_mixed"),
        promote_min_episodes=999,  # stays in calm_easy so Upd 2 is ineligible warmup
        val_interval_updates=2,
        val_min_progress=0.50,
        val_sea_state_counts=(("calm", 1),),
        log_interval_updates=10,
        pre_final_min_std=0.25,
        timeout_credit_mode="finite",
    )
    s_full = train_ppo(
        factory_r1,
        PPOConfig(exp_name="parity_full", save_dir=str(tmp_path / "full"), skip_val_ineligible=False, **common),
        use_async_vec=False,
        verbose=False,
        val_env_factory=factory_val,
    )
    s_skip = train_ppo(
        factory_r1,
        PPOConfig(exp_name="parity_skip", save_dir=str(tmp_path / "skip"), skip_val_ineligible=True, **common),
        use_async_vec=False,
        verbose=False,
        val_env_factory=factory_val,
    )
    assert len(s_full["val_history"]) == 2
    assert len(s_skip["val_history"]) == 1  # skipped ineligible Upd 2, kept final Upd 4
    assert s_skip["val_history"][-1]["update"] == 4
    assert s_skip["val_history"][-1]["val_mean_return"] == pytest.approx(
        s_full["val_history"][-1]["val_mean_return"], abs=1e-7
    )
    a_full, m_full = load_standalone_actor(tmp_path / "full" / "last_actor.pt", device="cpu")
    a_skip, _ = load_standalone_actor(tmp_path / "skip" / "last_actor.pt", device="cpu")
    assert m_full.get("oracle_actor", False) is False
    for (k1, v1), (k2, v2) in zip(a_full.state_dict().items(), a_skip.state_dict().items()):
        assert k1 == k2
        assert torch.equal(v1, v2), f"Mismatch in {k1}"


def test_r1_r5_true_timeout_and_dryrun_validation(tmp_path: Path) -> None:
    """Verify real episode timeout path with R1+R5 finite credit and runner dry-run rejection of bad params."""
    r1_cfg = parse_reward_overrides(profiles=["R1"], params=["r1.gamma=0.99"])
    assert r1_cfg is not None

    def short_timeout_factory(rank: int, stage: str) -> USVBerthingEnv:
        del rank
        return USVBerthingEnv(
            curriculum_stage=stage,
            history_len=2,
            max_episode_steps=10,
            reward_overrides=r1_cfg,
        )

    summary = train_ppo(
        short_timeout_factory,
        PPOConfig(
            exp_name="r1_r5_true_timeout",
            seed=7,
            device="cpu",
            total_timesteps=128,  # 2 updates x 2 envs x 32 steps -> multiple real 10-step timeouts
            num_envs=2,
            num_steps=32,
            num_minibatches=2,
            update_epochs=2,
            gamma=0.99,
            use_privileged_critic=False,
            curriculum_stages=("calm_easy",),
            val_interval_updates=0,
            timeout_credit_mode="finite",
            save_dir=str(tmp_path / "r1_r5_timeout"),
        ),
        use_async_vec=False,
        verbose=False,
    )
    assert summary["total_episodes"] >= 10
    assert np.isfinite(summary["final_mean_return"])

    # Verify run_multiseed_parallel dry-run validator rejects redline / invalid reward params
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "retrain_kit"))
    import run_multiseed_parallel as runner  # type: ignore

    bad_cmd = runner._build_cmd(
        python_exe=sys.executable,
        run_id="bad_test",
        save_dir=tmp_path / "bad",
        seed=42,
        method_flags=runner.METHOD_REGISTRY["ap_ppo_wo_aux"][1],
        total_timesteps=1228800,
        num_envs=12,
        device="cpu",
        extra_args=["--reward-profile", "R4", "--reward-param", "pos_tol_m=0.8"],
    )
    with pytest.raises(ValueError, match="Disallowed or unknown reward override key"):
        runner._validate_cmds_with_parser(
            [{"cmd": bad_cmd, "seed": 42, "total_timesteps": 1228800}]
        )
