"""多海况与超分布 (OOD) 自主靠泊蒙特卡洛成对基准评测引擎。

特性：
  1. 严格成对随机种子（Common Random Numbers, CRN）：同一测试场景的同一编号回合下，
     所有对比算法（ILOS-PID、PPO (Calm)、PPO (Standard)、AP-PPO 及其消融变体）
     面对完全一致的初始位姿、随机海浪谱分量、海流、船体参数偏移与传感器噪声种子；
  2. 彻底部署态零特权校验：自动校验每个 RL 模型权重文件仅含 Actor 参数，绝不注入 Critic
     或特权波浪/载重通道；自动兼容历史单帧基线模型；
  3. 完整输出全部 5 项定量 KPI（含 Wilson 95% 置信区间上下界与半宽），按主对比（4 方法）
     与消融实验（4 方法）严格分组导出 JSON、CSV 与论文规范 Markdown 统计汇总表。
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from marine_visdock import PROJECT_ROOT
from marine_visdock.algos import (
    ACTOR_ONLY_FORMAT,
    ORACLE_TEACHER_FORMAT,
    ClassicLOSPIDController,
    load_standalone_actor,
)
from marine_visdock.envs import USVBerthingEnv, validate_history_lags
from marine_visdock.viz import PUB_COLORS, wilson_ci


@dataclass(frozen=True)
class MethodSpec:
    """单个参与基准评测的控制方法规格描述。"""

    key: str
    label: str
    short: str
    kind: str  # "pid" | "rl"
    actor_path: str = ""
    color: str = PUB_COLORS["navy"]
    linestyle: str = "-"
    linewidth: float = 2.0
    allow_oracle: bool = False


@dataclass(frozen=True)
class ScenarioSpec:
    """单个评测海况/工况场景规格描述。"""

    key: str
    label: str
    short: str
    stage: str
    sea_state: str
    domain_rand: bool
    sensor_noise: bool = True
    is_ood: bool = False
    seed_offset: int = 0
    physics_overrides: dict[str, float] | None = None
    wave_overrides: dict[str, float] | None = None


# 主对比实验（严格 4 方法）与消融实验（严格 4 方法）官方分组常量
MAIN_COMPARISON_KEYS: tuple[str, ...] = (
    "ilos_pid",
    "ppo_calm",
    "ppo_standard",
    "ap_ppo",
)

ABLATION_COMPARISON_KEYS: tuple[str, ...] = (
    "ap_ppo",
    "ap_ppo_wo_aux",
    "ap_ppo_wo_hist",
    "ap_ppo_wo_dr",
)

DEFAULT_MODULE4_METHODS: tuple[MethodSpec, ...] = (
    MethodSpec(
        key="ilos_pid",
        label="ILOS-PID",
        short="ILOS-PID",
        kind="pid",
        color=PUB_COLORS["slate"],
        linestyle="-.",
        linewidth=1.9,
    ),
    MethodSpec(
        key="ppo_calm",
        label="PPO (Calm)",
        short="PPO (Calm)",
        kind="rl",
        actor_path="runs/models/seed42/ppo_calm/best_actor.pt",
        color=PUB_COLORS["taupe"],
        linestyle=(0, (3, 1.5, 1, 1.5)),
        linewidth=1.85,
    ),
    MethodSpec(
        key="ppo_standard",
        label="PPO (Standard)",
        short="PPO (Standard)",
        kind="rl",
        actor_path="runs/models/seed42/ppo_standard/last_actor.pt",
        color=PUB_COLORS["viridian"],
        linestyle="--",
        linewidth=2.0,
    ),
    MethodSpec(
        key="ap_ppo",
        label="AP-PPO",
        short="AP-PPO",
        kind="rl",
        actor_path="runs/models/seed42/ap_ppo/last_actor.pt",
        color=PUB_COLORS["primary"],
        linestyle="-",
        linewidth=2.45,
    ),
    MethodSpec(
        key="ap_ppo_wo_aux",
        label="AP-PPO (w/o Aux)",
        short="AP-PPO (w/o Aux)",
        kind="rl",
        actor_path="runs/models/seed42/ap_ppo_wo_aux/last_actor.pt",
        color=PUB_COLORS["crimson"],
        linestyle="--",
        linewidth=2.0,
    ),
    MethodSpec(
        key="ap_ppo_wo_hist",
        label="AP-PPO (w/o Hist.)",
        short="AP-PPO (w/o Hist.)",
        kind="rl",
        actor_path="runs/models/seed42/ap_ppo_wo_hist/last_actor.pt",
        color=PUB_COLORS["ochre"],
        linestyle="-.",
        linewidth=1.95,
    ),
    MethodSpec(
        key="ap_ppo_wo_dr",
        label="AP-PPO (w/o DR)",
        short="AP-PPO (w/o DR)",
        kind="rl",
        actor_path="runs/models/seed42/ap_ppo_wo_dr/last_actor.pt",
        color=PUB_COLORS["plum"],
        linestyle=":",
        linewidth=2.1,
    ),
)


OOD_DEGRADED_PLANT_OVERRIDES: dict[str, float] = {
    # 极限超载 + 重度湿垃圾自由液面 + 严重偏载 + 船底重度海生物附着 + 电池衰弱 + 电机滞后劣化（9 项参数均严格超出训练 DR 边界）
    "payload_mass": 35.0,          # 总重 90.0 kg（严格超出训练上限 83.0 kg）
    "cg_x": 0.10,                  # 纵向偏载 +10 cm（严格超出训练上限 9 cm）
    "cg_y": 0.042,                 # 横向偏载 +4.2 cm（严格超出训练上限 3.5 cm）
    "fse_factor": 0.90,            # 极高自由液面活跃系数（超出训练上限 0.88）
    "slosh_mass_ratio": 0.70,      # 高湿垃圾流滑占比（超出训练上限 0.68）
    "linear_damping_scale": 1.55,  # 船底重度污损水阻 +55%（严格超出训练上限 +40%）
    "quad_damping_scale": 1.55,
    "thruster_gain": 0.72,         # 电池亏电/螺旋桨缠绕致推力下降 28%（严格低于训练下限 0.78）
    "time_constant": 0.18,         # 电机老化响应滞后 0.18 s（严格超出训练上限 0.155 s）
}


DEFAULT_MODULE4_SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        key="calm_dr",
        label="0 级静水\n(DR+噪声)",
        short="0级静水",
        stage="wave_moderate",
        sea_state="calm",
        domain_rand=True,
        sensor_noise=True,
        is_ood=False,
        seed_offset=41000,
    ),
    ScenarioSpec(
        key="mild_dr",
        label="1 级微浪\n(DR+噪声)",
        short="1级微浪",
        stage="wave_mild",
        sea_state="mild",
        domain_rand=True,
        sensor_noise=True,
        is_ood=False,
        seed_offset=42000,
    ),
    ScenarioSpec(
        key="moderate_dr",
        label="2 级中浪\n(DR+噪声)",
        short="2级中浪",
        stage="wave_moderate",
        sea_state="moderate",
        domain_rand=True,
        sensor_noise=True,
        is_ood=False,
        seed_offset=43000,
    ),
    ScenarioSpec(
        key="rough_dr",
        label="3 级大浪\n(DR+噪声)",
        short="3级大浪",
        stage="wave_rough",
        sea_state="rough",
        domain_rand=True,
        sensor_noise=True,
        is_ood=False,
        seed_offset=44000,
    ),
    ScenarioSpec(
        key="wet80_moderate",
        label="80 kg 满舱晃荡\n+ 2 级中浪",
        short="80kg满舱",
        stage="wave_moderate",
        sea_state="moderate",
        domain_rand=False,
        sensor_noise=True,
        is_ood=False,
        seed_offset=45000,
        physics_overrides={
            "payload_mass": 25.0,
            "cg_x": 0.06,
            "cg_y": 0.028,
            "fse_factor": 0.80,
            "slosh_mass_ratio": 0.60,
            "linear_damping_scale": 1.18,
            "quad_damping_scale": 1.18,
            "thruster_gain": 0.92,
            "time_constant": 0.13,
        },
    ),
    ScenarioSpec(
        key="extreme_ood",
        label="4 级极端浪流\n(OOD 海况)",
        short="4级OOD浪",
        stage="wave_rough",
        sea_state="extreme_ood",
        domain_rand=True,
        sensor_noise=True,
        is_ood=True,
        seed_offset=46000,
    ),
    ScenarioSpec(
        key="ood_degraded_plant",
        label="90 kg 极限退化船\n+ 2 级中浪 (OOD)",
        short="OOD退化船",
        stage="wave_moderate",
        sea_state="moderate",
        domain_rand=False,
        sensor_noise=True,
        is_ood=True,
        seed_offset=47000,
        physics_overrides=dict(OOD_DEGRADED_PLANT_OVERRIDES),
    ),
)


def resolve_actor_obs_config(
    actor_path: Path, *, allow_oracle: bool = False
) -> dict[str, Any]:
    """检查部署态 Actor 权重文件，验证零特权解耦并推断所需观测配置（17D*H、多尺度 lags 或兼容 19D）。"""
    ckpt = torch.load(actor_path, map_location="cpu", weights_only=False)
    ckpt_fmt = str(ckpt.get("format", "unknown"))
    is_oracle = ckpt_fmt == ORACLE_TEACHER_FORMAT or int(ckpt.get("oracle_priv_dim", 0)) > 0
    if is_oracle:
        if not allow_oracle:
            raise RuntimeError(
                f"Decoupling violation: oracle teacher checkpoint '{actor_path}' cannot be deployed."
            )
    elif ckpt_fmt != ACTOR_ONLY_FORMAT or "actor_state_dict" not in ckpt:
        raise RuntimeError(
            f"Decoupling violation: expected '{ACTOR_ONLY_FORMAT}' with actor_state_dict in {actor_path}, got '{ckpt_fmt}'."
        )

    sd = ckpt.get("actor_state_dict", {})
    has_priv_key = any(
        "critic" in k.lower() or "priv" in k.lower() or "aux" in k.lower() for k in sd.keys()
    )
    if has_priv_key:
        raise RuntimeError(f"Decoupling violation: critic/priv/aux key found in {actor_path}")

    # 若包含部署态显式常规观测物理估计子网，在加载权重前先严格核验其输入维数等于纯常规传感器维数且非 Oracle
    ckpt_est_dim = int(ckpt.get("est_out_dim", 0))
    has_est_keys = any(k.startswith("obs_estimator.") for k in sd.keys())
    if has_est_keys or ckpt_est_dim > 0:
        ckpt_obs_dim = int(ckpt.get("obs_dim", 0))
        ckpt_oracle_dim = int(ckpt.get("oracle_priv_dim", 0))
        if is_oracle or ckpt_oracle_dim > 0 or ckpt_est_dim <= 0 or not has_est_keys:
            raise RuntimeError(
                f"Decoupling violation: invalid obs_estimator configuration in {actor_path}"
            )
        est_w = sd.get("obs_estimator.0.weight")
        mean_w = sd.get("mean_net.0.weight")
        if est_w is None or int(est_w.shape[1]) != ckpt_obs_dim:
            raise RuntimeError(
                f"Decoupling violation: obs_estimator input dim mismatch in {actor_path}"
            )
        if mean_w is None or int(mean_w.shape[1]) != ckpt_obs_dim + ckpt_est_dim:
            raise RuntimeError(
                f"Decoupling violation: mean_net input dim mismatch with obs_estimator in {actor_path}"
            )

    actor, meta = load_standalone_actor(actor_path, device="cpu", allow_oracle=allow_oracle)
    obs_dim = int(actor.obs_dim)
    oracle_priv_dim = int(actor.oracle_priv_dim)
    reg_obs_dim = obs_dim - oracle_priv_dim
    n_params = sum(p.numel() for p in actor.parameters())

    if reg_obs_dim == 19 and not is_oracle:
        history_len = 1
        include_ideal_thrust = True
        single_obs_dim = 19
    elif reg_obs_dim > 0 and reg_obs_dim % 17 == 0:
        history_len = reg_obs_dim // 17
        include_ideal_thrust = False
        single_obs_dim = 17
    else:
        raise ValueError(f"Unsupported actor regular obs_dim={reg_obs_dim} in {actor_path}")

    raw_lags = meta.get("history_lags")
    if raw_lags is not None:
        history_lags = list(validate_history_lags(raw_lags, expected_len=history_len))
    else:
        history_lags = list(range(history_len))

    return {
        "actor_path": str(actor_path.resolve()),
        "format": ckpt_fmt,
        "obs_dim": obs_dim,
        "regular_obs_dim": reg_obs_dim,
        "oracle_priv_dim": oracle_priv_dim,
        "explicit_est_dim": int(actor.est_out_dim),
        "is_oracle_teacher": is_oracle,
        "privileged_obs_mode": str(meta.get("privileged_obs_mode", "v1")),
        "single_obs_dim": single_obs_dim,
        "history_len": int(history_len),
        "history_lags": history_lags,
        "include_ideal_thrust_obs": bool(include_ideal_thrust),
        "activation": actor.activation,
        "use_layer_norm": actor.use_layer_norm,
        "use_obs_norm": actor.use_obs_norm,
        "num_parameters": int(n_params),
        "file_size_kb": round(actor_path.stat().st_size / 1024.0, 1),
        "zero_privileged_verified": not is_oracle,
        "train_stage": str(meta.get("stage", "")),
        "train_step": int(meta.get("global_step", 0)),
        "train_sr": float(meta.get("success_rate", 0.0)),
    }


def _eval_pair_worker(task: tuple[dict[str, Any], dict[str, Any], int]) -> tuple[str, str, dict[str, Any]]:
    """顶层多进程评测 worker：对单个 (method, scenario) 跑完 N 局成对蒙特卡洛测试。"""
    method_d, scen_d, n_episodes = task
    torch.set_num_threads(1)

    kind = str(method_d["kind"])
    allow_oracle = bool(method_d.get("allow_oracle", False))
    is_oracle = False
    priv_obs_mode = "v1"
    if kind == "pid":
        controller: Any = ClassicLOSPIDController()
        history_len = 1
        history_lags: list[int] | None = None
        include_ideal_thrust = False
    else:
        actor_path = Path(method_d["actor_path"])
        if not actor_path.is_absolute():
            actor_path = PROJECT_ROOT / actor_path
        cfg_obs = resolve_actor_obs_config(actor_path, allow_oracle=allow_oracle)
        controller, _ = load_standalone_actor(actor_path, device="cpu", allow_oracle=allow_oracle)
        controller.eval()
        history_len = int(cfg_obs["history_len"])
        history_lags = list(cfg_obs["history_lags"])
        include_ideal_thrust = bool(cfg_obs["include_ideal_thrust_obs"])
        is_oracle = bool(cfg_obs["is_oracle_teacher"])
        priv_obs_mode = str(cfg_obs.get("privileged_obs_mode", "v1"))

    env = USVBerthingEnv(
        curriculum_stage=str(scen_d["stage"]),
        sea_state=str(scen_d["sea_state"]),
        history_len=history_len,
        history_lags=history_lags,
        domain_randomization=bool(scen_d["domain_rand"]),
        sensor_noise=bool(scen_d["sensor_noise"]),
        include_ideal_thrust_obs=include_ideal_thrust,
        privileged_obs_mode=priv_obs_mode,
    )

    options: dict[str, Any] = {}
    if scen_d.get("physics_overrides"):
        options["physics_overrides"] = dict(scen_d["physics_overrides"])
    if scen_d.get("wave_overrides"):
        options["wave_overrides"] = dict(scen_d["wave_overrides"])
    opts_or_none = options if options else None

    seed_base = int(scen_d["seed_offset"])
    episodes: list[dict[str, Any]] = []
    for i in range(n_episodes):
        ep_seed = seed_base + i
        obs, info = env.reset(seed=ep_seed, options=opts_or_none)
        if kind == "pid":
            controller.reset()
        ep_ret = 0.0
        done = False
        while not done:
            ctrl_obs = (
                np.concatenate([obs, np.asarray(info["privileged_obs"], dtype=np.float32)], axis=0)
                if is_oracle
                else obs
            )
            act = controller.act_deterministic(ctrl_obs, device="cpu")
            obs, rew, term, trunc, info = env.step(act)
            ep_ret += float(rew)
            done = bool(term or trunc)

        ev = str(info["event"])
        is_succ = bool(ev == "success")
        peak_f = float(max(info["max_fender_force_ep_n"], info["max_dock_force_ep_n"]))
        hard_dock = bool(info["max_dock_force_ep_n"] >= 25.0 or ev == "dock_crash")
        no_heavy_contact = bool((peak_f <= 180.0) and (not hard_dock))
        # 安全轻触靠泊率严格要求“既成功停稳、又全程峰值力 <= 180 N 且无硬撞码头”，防止超时漂离虚高
        safe_contact = bool(is_succ and no_heavy_contact)
        episodes.append(
            {
                "seed": ep_seed,
                "event": ev,
                "success": is_succ,
                "crash": bool("crash" in ev or ev in ("capsize", "out_of_bounds")),
                "timeout": bool(ev == "timeout"),
                "hard_dock_hit": hard_dock,
                "safe_contact": safe_contact,
                "no_heavy_contact": no_heavy_contact,
                "return": ep_ret,
                "final_dist_m": float(info["dist_m"]),
                "final_yaw_deg": float(info["yaw_err_deg"]),
                "duration_s": float(info["sim_time_s"]),
                "peak_force_n": peak_f,
                "peak_fender_n": float(info["max_fender_force_ep_n"]),
                "peak_dock_n": float(info["max_dock_force_ep_n"]),
                "peak_tilt_deg": float(info["max_tilt_ep_deg"]),
                "energy": float(info["energy_acc"]),
                "smoothness": float(info["smooth_acc"]),
                "hs_m": float(info["hs_m"]),
                "current_mps": float(info["current_speed_mps"]),
                "mass_kg": float(info["total_mass_kg"]),
            }
        )
    env.close()

    n = len(episodes)
    n_succ = sum(1 for e in episodes if e["success"])
    n_crash = sum(1 for e in episodes if e["crash"])
    n_timeout = sum(1 for e in episodes if e["timeout"])
    n_hard = sum(1 for e in episodes if e["hard_dock_hit"])
    n_safe = sum(1 for e in episodes if e["safe_contact"])
    n_no_heavy = sum(1 for e in episodes if e["no_heavy_contact"])
    sr, sr_lo, sr_hi = wilson_ci(n_succ, n)
    cr, cr_lo, cr_hi = wilson_ci(n_crash, n)
    succ_eps = [e for e in episodes if e["success"]]

    summary: dict[str, Any] = {
        "n_episodes": n,
        "success_count": n_succ,
        "crash_count": n_crash,
        "timeout_count": n_timeout,
        "hard_dock_hits": n_hard,
        "safe_contact_count": n_safe,
        "no_heavy_contact_count": n_no_heavy,
        # KPI 1: 可靠性（sr_ci_low/high 为误差棒半宽，sr_ci_lower/upper 为真实 95% Wilson 上下界）
        "success_rate": float(sr),
        "sr_ci_low": float(sr_lo),
        "sr_ci_high": float(sr_hi),
        "sr_ci_lower": float(max(0.0, sr - sr_lo)),
        "sr_ci_upper": float(min(1.0, sr + sr_hi)),
        "crash_rate": float(cr),
        "crash_ci_low": float(cr_lo),
        "crash_ci_high": float(cr_hi),
        "timeout_rate": float(n_timeout / n) if n else 0.0,
        "hard_dock_hit_rate": float(n_hard / n) if n else 0.0,
        "safe_contact_rate": float(n_safe / n) if n else 0.0,
        "no_heavy_contact_rate": float(n_no_heavy / n) if n else 0.0,
        # KPI 2: 终端靠泊精度
        "mean_final_dist_m": float(np.mean([e["final_dist_m"] for e in episodes])),
        "mean_final_yaw_deg": float(np.mean([e["final_yaw_deg"] for e in episodes])),
        "mean_succ_dist_cm": (
            float(np.mean([e["final_dist_m"] for e in succ_eps]) * 100.0) if succ_eps else float("nan")
        ),
        "mean_succ_yaw_deg": (
            float(np.mean([e["final_yaw_deg"] for e in succ_eps])) if succ_eps else float("nan")
        ),
        # KPI 3: 碰撞与横摇安全性
        "mean_peak_force_n": float(np.mean([e["peak_force_n"] for e in episodes])),
        "mean_succ_peak_force_n": (
            float(np.mean([e["peak_force_n"] for e in succ_eps])) if succ_eps else float("nan")
        ),
        "p95_peak_force_n": float(np.percentile([e["peak_force_n"] for e in episodes], 95)),
        "mean_peak_tilt_deg": float(np.mean([e["peak_tilt_deg"] for e in episodes])),
        # KPI 4: 靠泊效率
        "mean_succ_dur_s": (
            float(np.mean([e["duration_s"] for e in succ_eps])) if succ_eps else float("nan")
        ),
        "mean_all_dur_s": float(np.mean([e["duration_s"] for e in episodes])),
        # KPI 5: 推力冲量能耗 int(|T_L|+|T_R|)dt (N*s)、动作平滑度与综合回报（含仅成功子集）
        "mean_energy": float(np.mean([e["energy"] for e in episodes])),
        "mean_succ_energy": (
            float(np.mean([e["energy"] for e in succ_eps])) if succ_eps else float("nan")
        ),
        "mean_smoothness": float(np.mean([e["smoothness"] for e in episodes])),
        "mean_succ_smoothness": (
            float(np.mean([e["smoothness"] for e in succ_eps])) if succ_eps else float("nan")
        ),
        "mean_return": float(np.mean([e["return"] for e in episodes])),
        "episodes": episodes,
    }
    return str(method_d["key"]), str(scen_d["key"]), summary


def run_module4_benchmark(
    methods: tuple[MethodSpec, ...] | list[MethodSpec] = DEFAULT_MODULE4_METHODS,
    scenarios: tuple[ScenarioSpec, ...] | list[ScenarioSpec] = DEFAULT_MODULE4_SCENARIOS,
    n_episodes: int = 50,
    max_workers: int = 8,
    verbose: bool = True,
) -> dict[str, Any]:
    """并行运行全方法 × 全工况成对蒙特卡洛基准评测并返回完整结构化报告。"""
    t0 = time.perf_counter()

    # 1. 逐一校验每个 RL 部署态权重文件的零特权解耦属性
    decoupled_checks: dict[str, Any] = {}
    for m in methods:
        if m.kind == "pid":
            decoupled_checks[m.key] = {
                "kind": "classic_pid",
                "obs_dim": 17,
                "history_len": 1,
                "zero_privileged_verified": True,
            }
        else:
            p = Path(m.actor_path)
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            if not p.exists():
                raise FileNotFoundError(f"Missing actor checkpoint for '{m.key}': {p}")
            decoupled_checks[m.key] = resolve_actor_obs_config(p, allow_oracle=m.allow_oracle)

    # 2. 构造全部 (method, scenario) 并行任务
    tasks = [(asdict(m), asdict(s), int(n_episodes)) for m in methods for s in scenarios]
    metrics: dict[str, dict[str, Any]] = {m.key: {} for m in methods}

    n_workers = max(1, min(int(max_workers), len(tasks)))
    if n_workers == 1:
        for t in tasks:
            mk, sk, res = _eval_pair_worker(t)
            metrics[mk][sk] = res
            if verbose:
                print(
                    f"  [{mk:13s} | {sk:18s}] SR={res['success_rate']*100:5.1f}% "
                    f"crash={res['crash_rate']*100:4.1f}% dist={res['mean_final_dist_m']:.2f}m "
                    f"F={res['mean_peak_force_n']:5.0f}N",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_eval_pair_worker, t) for t in tasks]
            for fut in as_completed(futs):
                mk, sk, res = fut.result()
                metrics[mk][sk] = res
                if verbose:
                    print(
                        f"  [{mk:13s} | {sk:18s}] SR={res['success_rate']*100:5.1f}% "
                        f"crash={res['crash_rate']*100:4.1f}% dist={res['mean_final_dist_m']:.2f}m "
                        f"F={res['mean_peak_force_n']:5.0f}N",
                        flush=True,
                    )

    # 3. 汇总每个方法在“分布内 5 工况”“OOD 2 工况”“全 7 工况”的聚合指标
    id_keys = [s.key for s in scenarios if not s.is_ood]
    ood_keys = [s.key for s in scenarios if s.is_ood]
    all_keys = [s.key for s in scenarios]

    def _agg(m_key: str, s_keys: list[str]) -> dict[str, Any]:
        if not s_keys:
            return {}
        eps_all: list[dict[str, Any]] = []
        for sk in s_keys:
            eps_all.extend(metrics[m_key][sk]["episodes"])
        n_tot = len(eps_all)
        n_succ = sum(1 for e in eps_all if e["success"])
        n_crash = sum(1 for e in eps_all if e["crash"])
        n_safe = sum(1 for e in eps_all if e["safe_contact"])
        n_no_heavy = sum(1 for e in eps_all if e.get("no_heavy_contact", e["safe_contact"]))
        sr, sr_lo, sr_hi = wilson_ci(n_succ, n_tot)
        succ_eps = [e for e in eps_all if e["success"]]
        return {
            "n_episodes": n_tot,
            "success_count": n_succ,
            "success_rate": float(sr),
            "sr_ci_low": float(sr_lo),
            "sr_ci_high": float(sr_hi),
            "sr_ci_lower": float(max(0.0, sr - sr_lo)),
            "sr_ci_upper": float(min(1.0, sr + sr_hi)),
            "crash_rate": float(n_crash / n_tot) if n_tot else 0.0,
            "safe_contact_rate": float(n_safe / n_tot) if n_tot else 0.0,
            "no_heavy_contact_rate": float(n_no_heavy / n_tot) if n_tot else 0.0,
            "mean_final_dist_m": float(np.mean([e["final_dist_m"] for e in eps_all])),
            "mean_final_yaw_deg": float(np.mean([e["final_yaw_deg"] for e in eps_all])),
            "mean_succ_dist_cm": (
                float(np.mean([e["final_dist_m"] for e in succ_eps]) * 100.0) if succ_eps else float("nan")
            ),
            "mean_succ_yaw_deg": (
                float(np.mean([e["final_yaw_deg"] for e in succ_eps])) if succ_eps else float("nan")
            ),
            "mean_peak_force_n": float(np.mean([e["peak_force_n"] for e in eps_all])),
            "mean_succ_peak_force_n": (
                float(np.mean([e["peak_force_n"] for e in succ_eps])) if succ_eps else float("nan")
            ),
            "p95_peak_force_n": float(np.percentile([e["peak_force_n"] for e in eps_all], 95)),
            "mean_succ_dur_s": (
                float(np.mean([e["duration_s"] for e in succ_eps])) if succ_eps else float("nan")
            ),
            "mean_all_dur_s": float(np.mean([e["duration_s"] for e in eps_all])),
            "mean_energy": float(np.mean([e["energy"] for e in eps_all])),
            "mean_succ_energy": (
                float(np.mean([e["energy"] for e in succ_eps])) if succ_eps else float("nan")
            ),
            "mean_smoothness": float(np.mean([e["smoothness"] for e in eps_all])),
            "mean_succ_smoothness": (
                float(np.mean([e["smoothness"] for e in succ_eps])) if succ_eps else float("nan")
            ),
        }

    aggregates: dict[str, Any] = {}
    for m in methods:
        aggregates[m.key] = {
            "in_distribution": _agg(m.key, id_keys),
            "ood": _agg(m.key, ood_keys),
            "overall": _agg(m.key, all_keys),
        }

    elapsed = round(time.perf_counter() - t0, 1)
    return {
        "n_episodes_per_scenario": int(n_episodes),
        "total_episodes": int(len(methods) * len(scenarios) * n_episodes),
        "elapsed_eval_s": elapsed,
        "methods": [asdict(m) for m in methods],
        "scenarios": [asdict(s) for s in scenarios],
        "decoupled_checks": decoupled_checks,
        "metrics": metrics,
        "aggregates": aggregates,
    }


def record_paired_trajectory(
    method: MethodSpec,
    scenario: ScenarioSpec,
    seed: int,
) -> dict[str, Any]:
    """在指定场景与种子下录制单个方法的完整时历轨迹（供论文轨迹与推力时历对比图使用）。"""
    is_oracle = False
    priv_obs_mode = "v1"
    if method.kind == "pid":
        controller: Any = ClassicLOSPIDController()
        history_len = 1
        history_lags: list[int] | None = None
        include_ideal_thrust = False
    else:
        p = Path(method.actor_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        cfg_obs = resolve_actor_obs_config(p, allow_oracle=method.allow_oracle)
        controller, _ = load_standalone_actor(p, device="cpu", allow_oracle=method.allow_oracle)
        controller.eval()
        history_len = int(cfg_obs["history_len"])
        history_lags = list(cfg_obs["history_lags"])
        include_ideal_thrust = bool(cfg_obs["include_ideal_thrust_obs"])
        is_oracle = bool(cfg_obs["is_oracle_teacher"])
        priv_obs_mode = str(cfg_obs.get("privileged_obs_mode", "v1"))

    env = USVBerthingEnv(
        curriculum_stage=scenario.stage,
        sea_state=scenario.sea_state,
        history_len=history_len,
        history_lags=history_lags,
        domain_randomization=scenario.domain_rand,
        sensor_noise=scenario.sensor_noise,
        include_ideal_thrust_obs=include_ideal_thrust,
        privileged_obs_mode=priv_obs_mode,
    )
    options: dict[str, Any] = {}
    if scenario.physics_overrides:
        options["physics_overrides"] = dict(scenario.physics_overrides)
    if scenario.wave_overrides:
        options["wave_overrides"] = dict(scenario.wave_overrides)

    obs, info = env.reset(seed=seed, options=options if options else None)
    if method.kind == "pid":
        controller.reset()

    st0 = env._last_state
    assert st0 is not None
    ts = [0.0]
    xs = [float(st0.pos_world[0])]
    ys = [float(st0.pos_world[1])]
    yaws = [float(st0.euler_rpy[2])]
    rolls_deg = [float(np.rad2deg(st0.euler_rpy[0]))]
    us = [float(st0.vel_body[0])]
    vs = [float(st0.vel_body[1])]
    tl = [float(st0.thrust_actual[0])]
    tr = [float(st0.thrust_actual[1])]
    forces = [float(max(info["fender_force_n"], info["dock_force_n"]))]

    done = False
    while not done:
        ctrl_obs = (
            np.concatenate([obs, np.asarray(info["privileged_obs"], dtype=np.float32)], axis=0)
            if is_oracle
            else obs
        )
        act = controller.act_deterministic(ctrl_obs, device="cpu")
        obs, _, term, trunc, info = env.step(act)
        st = env._last_state
        assert st is not None
        ts.append(float(info["sim_time_s"]))
        xs.append(float(st.pos_world[0]))
        ys.append(float(st.pos_world[1]))
        yaws.append(float(st.euler_rpy[2]))
        rolls_deg.append(float(np.rad2deg(st.euler_rpy[0])))
        us.append(float(st.vel_body[0]))
        vs.append(float(st.vel_body[1]))
        tl.append(float(st.thrust_actual[0]))
        tr.append(float(st.thrust_actual[1]))
        forces.append(float(max(info["fender_force_n"], info["dock_force_n"])))
        done = bool(term or trunc)

    sea_meta = {
        "hs_m": float(info["hs_m"]),
        "tp_s": float(info["tp_s"]),
        "wave_dir_deg": float(info["wave_dir_deg"]),
        "current_speed_mps": float(info["current_speed_mps"]),
        "current_dir_deg": float(info["current_dir_deg"]),
        "total_mass_kg": float(info["total_mass_kg"]),
        "fse_gm_t_ratio": float(info["fse_gm_t_ratio"]),
    }
    env.close()

    return {
        "method": method.key,
        "scenario": scenario.key,
        "seed": int(seed),
        "event": str(info["event"]),
        "success": bool(info["event"] == "success"),
        "final_dist_m": float(info["dist_m"]),
        "final_yaw_deg": float(info["yaw_err_deg"]),
        "peak_force_n": float(max(info["max_fender_force_ep_n"], info["max_dock_force_ep_n"])),
        "duration_s": float(info["sim_time_s"]),
        "energy": float(info["energy_acc"]),
        "smoothness": float(info["smooth_acc"]),
        "sea": sea_meta,
        "t": ts,
        "x": xs,
        "y": ys,
        "yaw": yaws,
        "roll_deg": rolls_deg,
        "u": us,
        "v": vs,
        "t_left": tl,
        "t_right": tr,
        "force_n": forces,
    }


def _fmt_num(val: float, digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{val:.{digits}f}"


def export_benchmark_outputs(report: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """将评测报告导出为 JSON、CSV 与论文友好型 Markdown 统计汇总表。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "module4_benchmark_report.json"
    csv_path = out_dir / "module4_kpi_summary.csv"
    md_path = out_dir / "module4_kpi_tables.md"

    # JSON（NaN 自动转 null 以保证严格合规 JSON）
    def _sanitize(obj: Any) -> Any:
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        return obj

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(_sanitize(report), f, ensure_ascii=False, indent=2)

    # CSV（扁平化全部 5 项 KPI，明确区分 Wilson 95% 置信区间真实上下界与误差棒半宽，便于直接导入 Excel/Origin/LaTeX）
    def _method_group(mk: str) -> str:
        in_main = mk in MAIN_COMPARISON_KEYS
        in_abl = mk in ABLATION_COMPARISON_KEYS
        if in_main and in_abl:
            return "both"
        if in_main:
            return "main"
        if in_abl:
            return "ablation"
        return "custom"

    fieldnames = [
        "scenario",
        "is_ood",
        "group",
        "method",
        "method_label",
        "n_episodes",
        "success_rate_pct",
        "sr_ci_lower_pct",
        "sr_ci_upper_pct",
        "sr_ci_err_low_pct",
        "sr_ci_err_high_pct",
        "crash_rate_pct",
        "timeout_rate_pct",
        "hard_dock_hit_rate_pct",
        "safe_contact_rate_pct",
        "no_heavy_contact_rate_pct",
        "mean_final_dist_m",
        "mean_final_yaw_deg",
        "mean_succ_dist_cm",
        "mean_succ_yaw_deg",
        "mean_peak_force_n",
        "mean_succ_peak_force_n",
        "p95_peak_force_n",
        "mean_peak_tilt_deg",
        "mean_succ_dur_s",
        "mean_energy",
        "mean_succ_energy",
        "mean_smoothness",
        "mean_succ_smoothness",
        "mean_return",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for scen in report["scenarios"]:
            sk = scen["key"]
            for m in report["methods"]:
                mk = m["key"]
                d = report["metrics"][mk][sk]
                sr_ci_lower = d.get("sr_ci_lower", max(0.0, d["success_rate"] - d["sr_ci_low"]))
                sr_ci_upper = d.get("sr_ci_upper", min(1.0, d["success_rate"] + d["sr_ci_high"]))
                no_heavy_rate = d.get("no_heavy_contact_rate", d["safe_contact_rate"])
                succ_pf = d.get("mean_succ_peak_force_n", float("nan"))
                succ_en = d.get("mean_succ_energy", float("nan"))
                succ_sm = d.get("mean_succ_smoothness", float("nan"))
                writer.writerow(
                    {
                        "scenario": sk,
                        "is_ood": bool(scen["is_ood"]),
                        "group": _method_group(mk),
                        "method": mk,
                        "method_label": m["label"],
                        "n_episodes": d["n_episodes"],
                        "success_rate_pct": round(d["success_rate"] * 100.0, 2),
                        "sr_ci_lower_pct": round(sr_ci_lower * 100.0, 2),
                        "sr_ci_upper_pct": round(sr_ci_upper * 100.0, 2),
                        "sr_ci_err_low_pct": round(d["sr_ci_low"] * 100.0, 2),
                        "sr_ci_err_high_pct": round(d["sr_ci_high"] * 100.0, 2),
                        "crash_rate_pct": round(d["crash_rate"] * 100.0, 2),
                        "timeout_rate_pct": round(d["timeout_rate"] * 100.0, 2),
                        "hard_dock_hit_rate_pct": round(d["hard_dock_hit_rate"] * 100.0, 2),
                        "safe_contact_rate_pct": round(d["safe_contact_rate"] * 100.0, 2),
                        "no_heavy_contact_rate_pct": round(no_heavy_rate * 100.0, 2),
                        "mean_final_dist_m": round(d["mean_final_dist_m"], 4),
                        "mean_final_yaw_deg": round(d["mean_final_yaw_deg"], 2),
                        "mean_succ_dist_cm": (
                            "" if np.isnan(d["mean_succ_dist_cm"]) else round(d["mean_succ_dist_cm"], 2)
                        ),
                        "mean_succ_yaw_deg": (
                            "" if np.isnan(d["mean_succ_yaw_deg"]) else round(d["mean_succ_yaw_deg"], 2)
                        ),
                        "mean_peak_force_n": round(d["mean_peak_force_n"], 1),
                        "mean_succ_peak_force_n": (
                            "" if np.isnan(succ_pf) else round(succ_pf, 1)
                        ),
                        "p95_peak_force_n": round(d["p95_peak_force_n"], 1),
                        "mean_peak_tilt_deg": round(d["mean_peak_tilt_deg"], 2),
                        "mean_succ_dur_s": (
                            "" if np.isnan(d["mean_succ_dur_s"]) else round(d["mean_succ_dur_s"], 2)
                        ),
                        "mean_energy": round(d["mean_energy"], 1),
                        "mean_succ_energy": (
                            "" if np.isnan(succ_en) else round(succ_en, 1)
                        ),
                        "mean_smoothness": round(d["mean_smoothness"], 2),
                        "mean_succ_smoothness": (
                            "" if np.isnan(succ_sm) else round(succ_sm, 2)
                        ),
                        "mean_return": round(d["mean_return"], 3),
                    }
                )

    # Markdown 规范汇总表（严格按 4 方法主对比 vs 4 方法消融分组，禁止 7 方法混表）
    method_by_key = {m["key"]: m for m in report["methods"]}
    has_split_groups = all(k in method_by_key for k in MAIN_COMPARISON_KEYS) and all(
        k in method_by_key for k in ABLATION_COMPARISON_KEYS
    )

    def _append_sr_table(title: str, sub_methods: list[dict[str, Any]]) -> None:
        lines.extend(["", f"## {title}", ""])
        scen_headers = " | ".join(s["short"] for s in report["scenarios"])
        lines.append(f"| 控制方法 | {scen_headers} | 分布内均值 | OOD 均值 | 全7工况总均 |")
        lines.append("| :--- | " + " | ".join([":---:"] * (len(report["scenarios"]) + 3)) + " |")
        for m in sub_methods:
            mk = m["key"]
            cells = [
                f"{report['metrics'][mk][s['key']]['success_rate']*100:.1f}"
                for s in report["scenarios"]
            ]
            agg = report["aggregates"][mk]
            id_sr = f"{agg['in_distribution']['success_rate']*100:.1f}" if agg["in_distribution"] else "—"
            ood_sr = f"{agg['ood']['success_rate']*100:.1f}" if agg["ood"] else "—"
            all_sr = f"{agg['overall']['success_rate']*100:.1f}" if agg["overall"] else "—"
            lines.append(f"| {m['label']} | {' | '.join(cells)} | {id_sr} | {ood_sr} | **{all_sr}** |")

    def _append_kpi_table(title: str, sub_methods: list[dict[str, Any]]) -> None:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| 控制方法 | 成功率 SR (%) | 碰撞/失控率 (%) | 安全靠泊率 (%) | 终端位置误差 (m) | 成功航向误差 (°) | 平均峰值接触力 (N) | P95 峰值力 (N) | 平均成功耗时 (s) | 推力冲量 (N·s) | 成功冲量 (N·s) | 动作平滑度 | 成功平滑度 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in sub_methods:
            mk = m["key"]
            a = report["aggregates"][mk]["overall"]
            lines.append(
                f"| {m['label']} | {a['success_rate']*100:.1f} | {a['crash_rate']*100:.1f} | "
                f"{a['safe_contact_rate']*100:.1f} | {a['mean_final_dist_m']:.2f} | "
                f"{_fmt_num(a['mean_succ_yaw_deg'], 1)} | {a['mean_peak_force_n']:.0f} | "
                f"{a['p95_peak_force_n']:.0f} | {_fmt_num(a['mean_succ_dur_s'], 1)} | "
                f"{a['mean_energy']:.0f} | {_fmt_num(a.get('mean_succ_energy', float('nan')), 0)} | "
                f"{a['mean_smoothness']:.1f} | {_fmt_num(a.get('mean_succ_smoothness', float('nan')), 1)} |"
            )

    lines: list[str] = [
        "# 多海况与超分布 (OOD) 自主靠泊成对蒙特卡洛评测汇总表",
        "",
        "- 本文完整方法：`AP-PPO`（融合隐式物理估计的非对称特权近端策略优化算法，Asymmetric Privileged PPO）。",
        f"- 评测协议：每工况成对测试样本量 `N = {report['n_episodes_per_scenario']}` 局（共 `{report['total_episodes']}` 局），全程开启 RTK-GNSS/MEMS-IMU 传感器测量噪声，部署态严格通过零特权解耦核验。",
        "- 指标口径：`安全靠泊率` 严格统计“成功停稳靠泊且全程峰值接触力 ≤ 180 N、无硬撞码头”的回合比例；`推力冲量` 为全回合平均 $\\int(|T_L|+|T_R|)\\,\\mathrm{d}t$（单位 $\\mathrm{N\\cdot s}$），`成功冲量 / 成功平滑度` 为仅成功回合子集均值。",
    ]

    if has_split_groups:
        main_methods = [method_by_key[k] for k in MAIN_COMPARISON_KEYS]
        ablation_methods = [method_by_key[k] for k in ABLATION_COMPARISON_KEYS]
        _append_sr_table("表 1A：主对比实验在不同海况与超分布 (OOD) 工况下的靠泊成功率 (%)", main_methods)
        _append_kpi_table("表 2A：主对比实验全 7 工况综合五项核心 KPI 汇总", main_methods)
        _append_sr_table("表 1B：消融实验在不同海况与超分布 (OOD) 工况下的靠泊成功率 (%)", ablation_methods)
        _append_kpi_table("表 2B：消融实验全 7 工况综合五项核心 KPI 汇总", ablation_methods)
    else:
        _append_sr_table("表 1：各方法在不同海况与超分布 (OOD) 工况下的靠泊成功率 (%)", report["methods"])
        _append_kpi_table("表 2：全 7 工况综合五项核心 KPI 汇总", report["methods"])

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "markdown": md_path}
