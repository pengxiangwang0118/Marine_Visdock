"""模块四统一多海况与 OOD 基准评测导出入口。"""

from marine_visdock.eval.benchmark import (
    DEFAULT_MODULE4_METHODS,
    DEFAULT_MODULE4_SCENARIOS,
    OOD_DEGRADED_PLANT_OVERRIDES,
    MethodSpec,
    ScenarioSpec,
    export_benchmark_outputs,
    record_paired_trajectory,
    resolve_actor_obs_config,
    run_module4_benchmark,
)

__all__ = [
    "DEFAULT_MODULE4_METHODS",
    "DEFAULT_MODULE4_SCENARIOS",
    "OOD_DEGRADED_PLANT_OVERRIDES",
    "MethodSpec",
    "ScenarioSpec",
    "export_benchmark_outputs",
    "record_paired_trajectory",
    "resolve_actor_obs_config",
    "run_module4_benchmark",
]
