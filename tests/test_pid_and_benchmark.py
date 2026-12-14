"""模块四单元测试：传统 ILOS+PID 基线控制器与多海况/OOD 评测引擎核验。"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from marine_visdock.algos import ClassicLOSPIDController
from marine_visdock.envs import USVBerthingEnv
from marine_visdock.eval import (
    ABLATION_COMPARISON_KEYS,
    DEFAULT_MODULE4_METHODS,
    MAIN_COMPARISON_KEYS,
    OOD_DEGRADED_PLANT_OVERRIDES,
    MethodSpec,
    ScenarioSpec,
    export_benchmark_outputs,
    run_module4_benchmark,
)
from marine_visdock.physics import build_otter_params


def test_classic_los_pid_action_bounds_and_stacked_obs() -> None:
    """ClassicLOSPIDController 应兼容单帧 17D 与历史堆叠 136D 观测，且动作严格有界。"""
    ctrl = ClassicLOSPIDController()
    env = USVBerthingEnv(
        curriculum_stage="calm_easy",
        sea_state="calm",
        history_len=8,
        domain_randomization=False,
        sensor_noise=True,
    )
    obs, _ = env.reset(seed=101)
    assert obs.shape == (136,)
    for _ in range(15):
        act = ctrl.act(obs)
        assert act.shape == (2,)
        assert np.all(np.isfinite(act))
        assert np.all(act >= -1.0) and np.all(act <= 1.0)
        obs, _, term, trunc, _ = env.step(act)
        if term or trunc:
            break
    env.close()


def test_classic_los_pid_docks_cleanly_on_calm_water() -> None:
    """验证经典 ILOS+PID 并非稻草人基线：静水含传感器噪声下可高成功率安全靠泊。"""
    ctrl = ClassicLOSPIDController()
    env = USVBerthingEnv(
        curriculum_stage="wave_moderate",
        sea_state="calm",
        history_len=1,
        domain_randomization=False,
        sensor_noise=True,
    )
    succ = 0
    for i in range(6):
        obs, info = env.reset(seed=6100 + i)
        ctrl.reset()
        done = False
        while not done:
            act = ctrl.act(obs)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        if info["event"] == "success":
            succ += 1
    env.close()
    assert succ >= 5, f"Expected >= 5/6 calm berthing successes for ClassicLOSPID, got {succ}/6"


def test_ood_degraded_plant_physics_validity() -> None:
    """验证模块四 OOD 极限退化船配置物理合法：排水量、推力折减与静水稳性 GM_T 均正向有效。"""
    params = build_otter_params(randomize=False, overrides=OOD_DEGRADED_PLANT_OVERRIDES)
    assert np.isclose(params.total_mass, 90.0)
    assert np.isclose(params.thruster_gain, 0.72)
    assert np.isclose(params.time_constant, 0.18)
    stab = params.stability_metrics
    assert stab["gm_t_eff"] > 0.15, f"Unrealistic or unstable GM_T under OOD overload: {stab}"
    assert stab["gm_l_eff"] > 0.50


def test_benchmark_mini_pipeline_and_exports(tmp_path: Path) -> None:
    """端到端冒烟测试 benchmark 并行管线与 JSON/CSV/Markdown 导出契约。"""
    methods = (
        MethodSpec(key="classic_pid", label="传统 ILOS+PID", short="PID", kind="pid"),
    )
    scenarios = (
        ScenarioSpec(
            key="calm_mini",
            label="静水冒烟",
            short="静水",
            stage="calm_easy",
            sea_state="calm",
            domain_rand=False,
            sensor_noise=True,
            is_ood=False,
            seed_offset=70000,
        ),
        ScenarioSpec(
            key="ood_mini",
            label="OOD冒烟",
            short="OOD",
            stage="wave_moderate",
            sea_state="moderate",
            domain_rand=False,
            sensor_noise=True,
            is_ood=True,
            seed_offset=71000,
            physics_overrides=dict(OOD_DEGRADED_PLANT_OVERRIDES),
        ),
    )
    report = run_module4_benchmark(
        methods=methods,
        scenarios=scenarios,
        n_episodes=2,
        max_workers=1,
        verbose=False,
    )
    assert report["total_episodes"] == 4
    assert "classic_pid" in report["metrics"]
    assert "calm_mini" in report["metrics"]["classic_pid"]
    assert "ood_mini" in report["metrics"]["classic_pid"]
    assert "overall" in report["aggregates"]["classic_pid"]

    # 校验修复后的 KPI 契约：safe_contact 必须隐含 success，Wilson 上下界合法，聚合含 mean_all_dur_s 与成功子集指标
    for sk in ("calm_mini", "ood_mini"):
        sc_m = report["metrics"]["classic_pid"][sk]
        for ep in sc_m["episodes"]:
            assert (not ep["safe_contact"]) or ep["success"], "safe_contact must require success"
        assert 0.0 <= sc_m["sr_ci_lower"] <= sc_m["success_rate"] <= sc_m["sr_ci_upper"] <= 1.0
        assert np.isclose(sc_m["sr_ci_lower"], max(0.0, sc_m["success_rate"] - sc_m["sr_ci_low"]))
        assert np.isclose(sc_m["sr_ci_upper"], min(1.0, sc_m["success_rate"] + sc_m["sr_ci_high"]))
        assert sc_m["safe_contact_rate"] <= sc_m["success_rate"] + 1e-12
        assert sc_m["safe_contact_rate"] <= sc_m["no_heavy_contact_rate"] + 1e-12

    overall = report["aggregates"]["classic_pid"]["overall"]
    for key in ("mean_all_dur_s", "mean_succ_energy", "mean_succ_smoothness", "mean_succ_peak_force_n", "sr_ci_lower", "sr_ci_upper"):
        assert key in overall, f"Missing aggregate key: {key}"

    paths = export_benchmark_outputs(report, tmp_path)
    assert paths["json"].exists()
    assert paths["csv"].exists()
    assert paths["markdown"].exists()
    csv_text = paths["csv"].read_text(encoding="utf-8-sig")
    assert "classic_pid" in csv_text
    csv_header = csv_text.splitlines()[0]
    for col in ("group", "sr_ci_lower_pct", "sr_ci_upper_pct", "sr_ci_err_low_pct", "sr_ci_err_high_pct", "mean_succ_energy", "mean_succ_smoothness"):
        assert col in csv_header, f"Missing CSV column: {col}"


def test_paper_terminology_and_group_contract() -> None:
    """校验全套方法命名与主对比/消融 4 方法分组严格遵守 docs/PAPER_STYLE_GUIDE.md。"""
    expected = {
        "ilos_pid": "ILOS-PID",
        "ppo_calm": "PPO (Calm)",
        "ppo_standard": "PPO (Standard)",
        "ap_ppo": "AP-PPO",
        "ap_ppo_wo_aux": "AP-PPO (w/o Aux)",
        "ap_ppo_wo_hist": "AP-PPO (w/o Hist.)",
        "ap_ppo_wo_dr": "AP-PPO (w/o DR)",
    }
    by_key = {m.key: m for m in DEFAULT_MODULE4_METHODS}
    assert set(by_key.keys()) == set(expected.keys())
    for k, lbl in expected.items():
        assert by_key[k].label == lbl
        assert by_key[k].short == lbl

    assert MAIN_COMPARISON_KEYS == ("ilos_pid", "ppo_calm", "ppo_standard", "ap_ppo")
    assert ABLATION_COMPARISON_KEYS == ("ap_ppo", "ap_ppo_wo_aux", "ap_ppo_wo_hist", "ap_ppo_wo_dr")

    forbidden = ("冠军", "静水", "对称", "无辅助", "去滑窗", "去域随机", "pure6", "D6", "s42", "28D")
    for m in DEFAULT_MODULE4_METHODS:
        for bad in forbidden:
            assert bad not in m.label and bad not in m.short, f"Forbidden term '{bad}' found in {m}"
