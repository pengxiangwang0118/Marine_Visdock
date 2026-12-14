"""多海况与超分布 (OOD) 自主靠泊蒙特卡洛基准评测导出入口。"""

from marine_visdock.eval.benchmark import (
    ABLATION_COMPARISON_KEYS,
    DEFAULT_MODULE4_METHODS,
    DEFAULT_MODULE4_SCENARIOS,
    MAIN_COMPARISON_KEYS,
    OOD_DEGRADED_PLANT_OVERRIDES,
    MethodSpec,
    ScenarioSpec,
    export_benchmark_outputs,
    record_paired_trajectory,
    resolve_actor_obs_config,
    run_module4_benchmark,
)

__all__ = [
    "ABLATION_COMPARISON_KEYS",
    "DEFAULT_MODULE4_METHODS",
    "DEFAULT_MODULE4_SCENARIOS",
    "MAIN_COMPARISON_KEYS",
    "OOD_DEGRADED_PLANT_OVERRIDES",
    "MethodSpec",
    "ScenarioSpec",
    "export_benchmark_outputs",
    "record_paired_trajectory",
    "resolve_actor_obs_config",
    "run_module4_benchmark",
]
