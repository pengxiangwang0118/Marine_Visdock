"""基于 MuJoCo 6-DOF 物理仿真引擎的无人船自主靠泊 Gymnasium 标准环境。

核心设计要点：
  1. 严格区分常规船载传感器观测（obs，默认 17 维：GNSS/IMU 位姿速度与上一拍动作指令，
     不含实船难以配备的轴推力计读数，可选注入工程级传感器噪声）与特权真值信息
     （info["privileged_obs"]，12 维纯净特权真值：含 5D 船体载荷与操纵能力偏移、
     2D 定常海流速度、3D 海况宏观强度与主浪向、2D 推进器一阶滞后真实推力，剔除高频
     瞬时波浪/碰撞脉冲与内部晃荡噪声），训练期与部署期信息彻底解耦；
  2. 原生内置 6-DOF 随机方向波浪（JONSWAP 谱一阶高频摇荡 + 二阶慢漂）与定常海流扰动，
     同时保留外部 disturbance_fn 回调扩展接口；
  3. 采用“椭圆中心线势能靠近 + 航向平滑对准 + 三重精停减速 + 连续停稳大额奖励 +
     推进器平滑约束”的多目标稠密奖励机制，杜绝原地刷分与高频抽搐。
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Callable
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import yaml

from marine_visdock import ASSETS_DIR, CONFIGS_DIR
from marine_visdock.physics import (
    ContactSummary,
    Fossen6DOFHydrodynamics,
    Otter6DOFParams,
    USVState6DOF,
    WaveCurrentField,
    build_otter_params,
    build_wave_current_field,
    read_berth_contacts,
)

# 外部环境扰动回调签名: (sim_time_s, state_6dof) -> (current_vel_world_3d, wave_wrench_body_6d)
DisturbanceFn = Callable[[float, USVState6DOF], tuple[np.ndarray, np.ndarray]]

SINGLE_OBS_DIM = 17
LEGACY_THRUST_OBS_DIM = 19
PRIVILEGED_OBS_DIM = 12
PRIVILEGED_OBS_V2_DIM = 35
VALID_PRIVILEGED_OBS_MODES: tuple[str, ...] = ("v1", "v2")
VALID_AUX_TARGET_MODES: tuple[str, ...] = ("default", "pure6", "pure9")
VALID_REWARD_PROFILES: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R6")
MULTISCALE_HISTORY_LAGS: tuple[int, ...] = (0, 1, 2, 5, 10, 20, 40, 70)

_REWARD_SHAPING_DEFAULTS: dict[str, Any] = {
    # R1: Early outer-approach PBRS (only active in calm_easy & wave_mild)
    "r1.enabled": False,
    "r1.k": 0.8,
    "r1.d_far": 4.0,
    "r1.d_near": 2.4,
    "r1.gamma": 0.995,
    # R2: Directional closing-speed braking margin (blended smoothly over d in [0.40, 3.8] m)
    "r2.enabled": False,
    "r2.a_b": 0.10,
    "r2.v_max": 0.62,
    "r2.eta": 0.35,
    "r2.k": 0.14,
    "r2.dv": 0.25,
    "r2.d_in": 0.40,
    "r2.d_in_span": 0.40,
    "r2.d_out": 3.8,
    "r2.d_out_span": 1.0,
    # R3: Pre-entrance lateral & yaw-projected clearance margin (x in [-4.0, -1.30] m)
    "r3.enabled": False,
    "r3.k": 0.035,
    "r3.margin": 0.12,
    "r3.dy": 0.30,
    "r3.x_far": -4.0,
    "r3.x_far_span": 0.90,
    "r3.x_near": -1.30,
    "r3.x_near_span": 0.35,
    # R4: Bounded episode high-water-mark excess fender force credit (F > 180 N)
    "r4.enabled": False,
    "r4.k": 1.0,
    "r4.base_jump": 0.25,
    # R6: Early outer-berth stall/loiter cost (default calm_easy only; breaks V_hover > -10 trap)
    "r6.enabled": False,
    "r6.k": 0.045,
    "r6.d_start": 1.6,
    "r6.d_span": 0.6,
    "r6.v_min": 0.22,
    "r6.v_span": 0.14,
    "r6.include_mild": False,
}


def _smoothstep01(z: float) -> float:
    """C1 smoothstep S(z) = p^2 * (3 - 2p), p = clip(z, 0, 1)."""
    p = min(1.0, max(0.0, float(z)))
    return p * p * (3.0 - 2.0 * p)


def _quadstep01(z: float) -> float:
    """Bounded quadratic ramp Q(z) = clip(z, 0, 1)^2."""
    p = min(1.0, max(0.0, float(z)))
    return p * p


def parse_reward_overrides(
    *,
    profiles: tuple[str, ...] | list[str] | None = None,
    params: tuple[str, ...] | list[str] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """严格白名单解析可选奖励塑形开关（全部默认关闭，严禁触碰物理/成功/安全红线）。"""
    if not profiles and not params and not overrides:
        return None

    cfg: dict[str, Any] = dict(_REWARD_SHAPING_DEFAULTS)

    if profiles:
        for raw_prof in profiles:
            prof = str(raw_prof).strip().upper()
            if prof not in VALID_REWARD_PROFILES:
                raise ValueError(
                    f"Unknown reward profile '{raw_prof}'. Valid: {VALID_REWARD_PROFILES}"
                )
            cfg[f"{prof.lower()}.enabled"] = True

    def _assign_key(key: str, raw_val: Any) -> None:
        k = str(key).strip()
        if k not in _REWARD_SHAPING_DEFAULTS:
            raise ValueError(
                f"Disallowed or unknown reward override key '{k}'. "
                f"Allowed keys: {sorted(_REWARD_SHAPING_DEFAULTS.keys())}"
            )
        default_v = _REWARD_SHAPING_DEFAULTS[k]
        if isinstance(default_v, bool):
            if isinstance(raw_val, bool):
                cfg[k] = raw_val
            elif isinstance(raw_val, str):
                lv = raw_val.strip().lower()
                if lv in ("1", "true", "yes", "on"):
                    cfg[k] = True
                elif lv in ("0", "false", "no", "off"):
                    cfg[k] = False
                else:
                    raise ValueError(f"Invalid boolean value for '{k}': {raw_val!r}")
            else:
                raise ValueError(f"Invalid boolean value for '{k}': {raw_val!r}")
        else:
            if isinstance(raw_val, bool):
                raise ValueError(f"Numeric reward parameter '{k}' cannot be bool.")
            val = float(raw_val)
            if not np.isfinite(val):
                raise ValueError(f"Reward parameter '{k}' must be finite, got {raw_val!r}")
            cfg[k] = val

    if overrides:
        if not isinstance(overrides, dict):
            raise TypeError(f"reward_overrides must be dict or None, got {type(overrides).__name__}")
        for k, v in overrides.items():
            _assign_key(k, v)

    if params:
        for item in params:
            s = str(item).strip()
            if "=" not in s:
                raise ValueError(f"Invalid --reward-param '{item}': expected key=value.")
            k, v = s.split("=", 1)
            _assign_key(k, v.strip())

    # 严格数值范围校验（保证各项有界、非负系数、合法区间）
    if not (0.0 <= cfg["r1.k"] <= 5.0):
        raise ValueError(f"r1.k must be within [0, 5], got {cfg['r1.k']}")
    if cfg["r1.d_near"] < 0.40 or cfg["r1.d_far"] <= cfg["r1.d_near"]:
        raise ValueError(
            f"Require 0.40 <= r1.d_near < r1.d_far, got d_near={cfg['r1.d_near']}, d_far={cfg['r1.d_far']}"
        )
    if not (0.0 < cfg["r1.gamma"] <= 1.0):
        raise ValueError(f"r1.gamma must be within (0, 1], got {cfg['r1.gamma']}")

    if cfg["r2.a_b"] <= 0.0 or cfg["r2.v_max"] < 0.25 or cfg["r2.dv"] <= 0.0:
        raise ValueError("Invalid R2 braking parameters (require a_b>0, v_max>=0.25, dv>0).")
    if not (0.0 <= cfg["r2.eta"] <= 1.0) or not (0.0 <= cfg["r2.k"] <= 2.0):
        raise ValueError("Invalid R2 eta/k bounds (require eta in [0,1], k in [0,2]).")
    if cfg["r2.d_in"] < 0.40 or cfg["r2.d_in_span"] <= 0.0 or cfg["r2.d_out_span"] <= 0.0:
        raise ValueError("Invalid R2 window bounds (require d_in>=0.40, spans>0).")
    if cfg["r2.d_out"] <= cfg["r2.d_in"]:
        raise ValueError("Invalid R2 window bounds (require d_out > d_in).")

    if not (0.0 <= cfg["r3.k"] <= 1.0) or not (0.0 <= cfg["r3.margin"] <= 0.50) or cfg["r3.dy"] <= 0.0:
        raise ValueError("Invalid R3 parameters (require k in [0,1], margin in [0,0.5], dy>0).")
    if cfg["r3.x_far_span"] <= 0.0 or cfg["r3.x_near_span"] <= 0.0 or cfg["r3.x_near"] <= cfg["r3.x_far"]:
        raise ValueError("Invalid R3 x-window parameters (require x_far < x_near, spans > 0).")

    if not (0.0 <= cfg["r4.k"] <= 5.0) or not (0.0 <= cfg["r4.base_jump"] <= 1.0):
        raise ValueError("Invalid R4 parameters (require k in [0,5], base_jump in [0,1]).")

    if not (0.0 <= cfg["r6.k"] <= 0.25):
        raise ValueError(f"r6.k must be within [0, 0.25], got {cfg['r6.k']}")
    if cfg["r6.d_start"] < 1.0 or cfg["r6.d_span"] <= 0.0:
        raise ValueError("Invalid R6 distance window (require d_start>=1.0, d_span>0).")
    if not (0.0 <= cfg["r6.v_min"] <= 1.0) or cfg["r6.v_span"] <= 0.0:
        raise ValueError("Invalid R6 speed gate (require v_min in [0,1], v_span>0).")

    if not any(cfg[f"{p.lower()}.enabled"] for p in VALID_REWARD_PROFILES):
        return None
    return cfg


def validate_history_lags(
    lags: tuple[int, ...] | list[int], expected_len: int | None = None
) -> tuple[int, ...]:
    """校验历史滑窗帧延迟列表：非空、首项为 0、严格递增非负整数，且与 history_len 一致。"""
    vals = tuple(int(v) for v in lags)
    if not vals:
        raise ValueError("history_lags must not be empty.")
    if any(isinstance(v, bool) for v in lags) or vals[0] != 0:
        raise ValueError(f"history_lags must start at 0 with non-negative ints, got {lags}.")
    if any(a >= b for a, b in zip(vals, vals[1:])):
        raise ValueError(f"history_lags must be strictly increasing, got {lags}.")
    if expected_len is not None and len(vals) != int(expected_len):
        raise ValueError(
            f"len(history_lags) ({len(vals)}) must match history_len ({expected_len})."
        )
    return vals


def wrap_angle_rad(angle: float) -> float:
    """将任意角度折叠到 (-pi, pi] 区间。"""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def load_berthing_env_config(cfg_path: Path | None = None) -> dict[str, Any]:
    """加载靠泊训练环境 YAML 配置。"""
    path = cfg_path or (CONFIGS_DIR / "berthing_env.yaml")
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class USVBerthingEnv(gym.Env):
    """6-DOF 双体海漂垃圾清洁船（Otter USV 基准）U 型码头自主靠泊环境。"""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        curriculum_stage: str = "calm_std",
        env_cfg_path: Path | None = None,
        physics_cfg_path: Path | None = None,
        sea_states_cfg_path: Path | None = None,
        xml_path: Path | None = None,
        sea_state: str | None = None,
        domain_randomization: bool | None = None,
        dr_scale: float = 1.0,
        sensor_noise: bool | None = None,
        include_ideal_thrust_obs: bool | None = None,
        privileged_obs_mode: str = "v1",
        aux_target_mode: str = "default",
        history_len: int | None = None,
        history_lags: tuple[int, ...] | list[int] | None = None,
        max_episode_steps: int | None = None,
        disturbance_fn: DisturbanceFn | None = None,
        render_mode: str | None = None,
        render_width: int = 800,
        render_height: int = 450,
        reward_overrides: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        self.env_cfg = load_berthing_env_config(env_cfg_path)
        self.physics_cfg_path = physics_cfg_path or (CONFIGS_DIR / "otter_physics.yaml")
        self.sea_states_cfg_path = sea_states_cfg_path or (CONFIGS_DIR / "sea_states.yaml")
        self.xml_path = xml_path or (ASSETS_DIR / "usv_berthing.xml")

        if curriculum_stage not in self.env_cfg["curriculum_stages"]:
            valid = list(self.env_cfg["curriculum_stages"].keys())
            raise ValueError(f"Unknown curriculum_stage '{curriculum_stage}'. Valid: {valid}")
        self.curriculum_stage = curriculum_stage
        self.sea_state_override = sea_state

        env_sec = self.env_cfg["env"]
        self.max_episode_steps = int(
            max_episode_steps if max_episode_steps is not None else env_sec["max_episode_steps"]
        )
        if history_lags is not None:
            self.history_lags = validate_history_lags(history_lags, expected_len=history_len)
            self.history_len = len(self.history_lags)
        else:
            self.history_len = int(
                history_len if history_len is not None else env_sec["history_len"]
            )
            if self.history_len < 1:
                raise ValueError("history_len must be >= 1.")
            self.history_lags = tuple(range(self.history_len))
        self._history_buf_len = self.history_lags[-1] + 1
        self.domain_randomization = bool(
            domain_randomization
            if domain_randomization is not None
            else env_sec["domain_randomization"]
        )
        dr_scale_f = float(dr_scale)
        if not (0.0 <= dr_scale_f <= 1.0):
            raise ValueError(f"dr_scale must be within [0.0, 1.0], got {dr_scale}.")
        self.dr_scale = dr_scale_f
        self._active_dr_scale = dr_scale_f
        self.sensor_noise = bool(
            sensor_noise
            if sensor_noise is not None
            else env_sec.get("sensor_noise", False)
        )
        self.include_ideal_thrust_obs = bool(
            include_ideal_thrust_obs
            if include_ideal_thrust_obs is not None
            else env_sec.get("include_ideal_thrust_obs", False)
        )
        priv_mode = str(privileged_obs_mode).lower().strip()
        if priv_mode not in VALID_PRIVILEGED_OBS_MODES:
            raise ValueError(
                f"Unknown privileged_obs_mode '{privileged_obs_mode}'. Valid: {VALID_PRIVILEGED_OBS_MODES}"
            )
        self.privileged_obs_mode = priv_mode
        aux_t_mode = str(aux_target_mode).lower().strip()
        if aux_t_mode not in VALID_AUX_TARGET_MODES:
            raise ValueError(
                f"Unknown aux_target_mode '{aux_target_mode}'. Valid: {VALID_AUX_TARGET_MODES}"
            )
        if aux_t_mode != "default" and self.privileged_obs_mode != "v2":
            raise ValueError(
                f"aux_target_mode='{aux_t_mode}' requires privileged_obs_mode='v2', got '{self.privileged_obs_mode}'."
            )
        self.aux_target_mode = aux_t_mode
        self.guide_y_scale = float(env_sec.get("guide_y_scale", 1.6))
        self.disturbance_fn = disturbance_fn

        # 常规船载传感器 1-sigma 噪声配置
        ns = self.env_cfg.get("sensor_noise_std", {})
        self._noise_pos_xy = float(ns.get("pos_xy_m", 0.03))
        self._noise_pos_z = float(ns.get("pos_z_m", 0.03))
        self._noise_rp_rad = float(np.deg2rad(ns.get("roll_pitch_deg", 0.5)))
        self._noise_yaw_rad = float(np.deg2rad(ns.get("yaw_deg", 1.0)))
        self._noise_vel_xy = float(ns.get("vel_xy_mps", 0.03))
        self._noise_vel_z = float(ns.get("vel_z_mps", 0.03))
        self._noise_gyro = float(ns.get("gyro_radps", 0.02))

        self.render_mode = render_mode
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self._renderer: mujoco.Renderer | None = None

        # 目标泊位约定（与 usv_berthing.xml 一致：中心 (0, 0)，船头朝 +X）
        self.target_xy = np.array([0.0, 0.0], dtype=np.float64)
        self.target_yaw = 0.0

        # 缓存成功判据、安全阈值与奖励权重
        sc = self.env_cfg["success_criteria"]
        self.pos_tol_m = float(sc["pos_tol_m"])
        self.yaw_tol_rad = float(np.deg2rad(sc["yaw_tol_deg"]))
        self.speed_tol_mps = float(sc["speed_tol_mps"])
        self.yaw_rate_tol_radps = float(sc["yaw_rate_tol_radps"])
        self.hold_duration_s = float(sc["hold_duration_s"])

        sl = self.env_cfg["safety_limits"]
        self.dock_crash_force_n = float(sl["dock_crash_force_n"])
        self.fender_safe_force_n = float(sl["fender_safe_force_n"])
        self.fender_crash_force_n = float(sl["fender_crash_force_n"])
        self.max_tilt_deg = float(sl["max_tilt_deg"])
        self.bounds_x = (float(sl["bounds_x"][0]), float(sl["bounds_x"][1]))
        self.bounds_y = (float(sl["bounds_y"][0]), float(sl["bounds_y"][1]))
        self.max_radius_m = float(sl["max_radius_m"])

        self.rw = {k: float(v) for k, v in self.env_cfg["reward_weights"].items()}
        self._near_speed_radius_m = float(self.rw.get("near_speed_radius_m", 2.4))
        self._precision_radius_m = float(self.rw.get("precision_radius_m", 0.75))

        # 可选奖励塑形开关（默认全关；严禁修改物理、成功判据与安全阈值）
        self._reward_shaping = parse_reward_overrides(overrides=reward_overrides)
        self.reward_overrides: dict[str, Any] | None = (
            dict(self._reward_shaping) if self._reward_shaping is not None else None
        )
        self._r1_on = bool(self._reward_shaping and self._reward_shaping["r1.enabled"])
        self._r2_on = bool(self._reward_shaping and self._reward_shaping["r2.enabled"])
        self._r3_on = bool(self._reward_shaping and self._reward_shaping["r3.enabled"])
        self._r4_on = bool(self._reward_shaping and self._reward_shaping["r4.enabled"])
        self._r6_on = bool(self._reward_shaping and self._reward_shaping["r6.enabled"])

        # 构建 MuJoCo 模型、数据与 6-DOF Fossen 物理引擎
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.params: Otter6DOFParams = build_otter_params(
            cfg_path=self.physics_cfg_path, randomize=False
        )
        self.hydro = Fossen6DOFHydrodynamics(self.params)
        self.hydro.sync_to_mujoco(self.model)
        self.wave_field: WaveCurrentField | None = None

        self.dt_sim = float(self.model.opt.timestep)
        self.control_substeps = int(self.params.control_substeps)
        self.dt_ctrl = self.dt_sim * self.control_substeps
        self.hold_steps_required = max(1, int(round(self.hold_duration_s / self.dt_ctrl)))

        # Gymnasium 动作与观测空间定义
        # 动作: [左桨推力指令, 右桨推力指令] ∈ [-1, 1]^2，0 精确对应零推力
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        self.single_obs_dim = (
            LEGACY_THRUST_OBS_DIM if self.include_ideal_thrust_obs else SINGLE_OBS_DIM
        )
        if self.privileged_obs_mode == "v2":
            self.privileged_obs_dim = PRIVILEGED_OBS_V2_DIM
            self.privileged_static_slice: tuple[int, int] = (18, 27)
            if self.aux_target_mode == "pure6":
                self.aux_target_indices: tuple[int, ...] = (27, 28, 18, 25, 33, 34)
                self.aux_target_names: tuple[str, ...] = (
                    "cur_x_b",
                    "cur_y_b",
                    "mass_off",
                    "thrust_gain",
                    "true_thrust_l",
                    "true_thrust_r",
                )
            elif self.aux_target_mode == "pure9":
                self.aux_target_indices = (27, 28, 18, 25, 33, 34, 9, 10, 14)
                self.aux_target_names = (
                    "cur_x_b",
                    "cur_y_b",
                    "mass_off",
                    "thrust_gain",
                    "true_thrust_l",
                    "true_thrust_r",
                    "true_u",
                    "true_v",
                    "true_r",
                )
            else:
                self.aux_target_indices = (27, 28, 18, 21, 25, 29)
                self.aux_target_names = (
                    "cur_x_b",
                    "cur_y_b",
                    "mass_off",
                    "lin_damp",
                    "thrust_gain",
                    "wave_hs",
                )
        else:
            self.privileged_obs_dim = PRIVILEGED_OBS_DIM
            self.privileged_static_slice = (0, 5)
            self.aux_target_indices = (5, 6, 0, 3, 4, 7)
            self.aux_target_names = (
                "cur_x_w",
                "cur_y_w",
                "mass_off",
                "lin_damp",
                "thrust_gain",
                "wave_hs",
            )
        obs_dim = self.single_obs_dim * self.history_len
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32
        )

        # 回合运行期状态缓存
        self._step_count = 0
        self._hold_steps = 0
        self._strict_consec_hold_steps = 0
        self._max_strict_consec_hold_steps = 0
        self._r1_active_ep = False
        self._r6_active_ep = False
        self._prev_r1_pot = 0.0
        self._last_r1_pot = 0.0
        self._r4_peak_risk = 0.0
        self._prev_action = np.zeros(2, dtype=np.float64)
        self._prev_dist = 0.0
        self._prev_guide_dist = 0.0
        self._prev_head_pot = 0.0
        self._max_fender_force_ep = 0.0
        self._max_dock_force_ep = 0.0
        self._max_tilt_ep_deg = 0.0
        self._energy_acc = 0.0
        self._smooth_acc = 0.0
        self._last_current = np.zeros(3, dtype=np.float64)
        self._last_wave_wrench = np.zeros(6, dtype=np.float64)
        self._last_contact = ContactSummary(0.0, 0.0, 0.0, 0, 0, ())
        self._last_state: USVState6DOF | None = None
        self._obs_history: deque[np.ndarray] = deque(maxlen=self._history_buf_len)
        self._phys_rng: np.random.Generator | None = None
        self._wave_rng: np.random.Generator | None = None
        self._pose_rng: np.random.Generator | None = None
        self._noise_rng: np.random.Generator | None = None

    def set_dr_scale(self, scale: float) -> None:
        """动态设置域随机化强度系数 scale ∈ [0, 1]（下一个 reset 生效）。"""
        val = float(scale)
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"dr_scale must be within [0.0, 1.0], got {scale}.")
        self.dr_scale = val

    def set_curriculum_stage(self, stage: str) -> None:
        """动态切换课程难度阶段（下一个 reset 生效）。"""
        if stage not in self.env_cfg["curriculum_stages"]:
            valid = list(self.env_cfg["curriculum_stages"].keys())
            raise ValueError(f"Unknown curriculum_stage '{stage}'. Valid: {valid}")
        self.curriculum_stage = stage

    def _resolve_sea_state_name(self, options: dict[str, Any] | None) -> str:
        """确定当前回合使用的海况名称：options > 显式覆写 > 课程阶段概率分布/默认 > calm。"""
        if options and "sea_state" in options and options["sea_state"] is not None:
            return str(options["sea_state"])
        if self.sea_state_override is not None:
            return str(self.sea_state_override)
        stage_cfg = self.env_cfg["curriculum_stages"][self.curriculum_stage]
        if "sea_state_probs" in stage_cfg and stage_cfg["sea_state_probs"]:
            names = list(stage_cfg["sea_state_probs"].keys())
            probs = np.asarray(
                [float(stage_cfg["sea_state_probs"][k]) for k in names], dtype=np.float64
            )
            probs = probs / np.sum(probs)
            rng = self._wave_rng if self._wave_rng is not None else self.np_random
            idx = int(rng.choice(len(names), p=probs))
            return str(names[idx])
        return str(stage_cfg.get("sea_state", "calm"))

    def _action_to_thrust_n(self, action: np.ndarray) -> np.ndarray:
        """分段线性映射：[-1, 0) -> [倒车极限, 0)，[0, 1] -> [0, 正车极限]，确保 0 即零推力。"""
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        fwd = self.params.max_forward_thrust
        rev = abs(self.params.max_reverse_thrust)
        return np.where(a >= 0.0, a * fwd, a * rev)

    def _sample_initial_pose(
        self, options: dict[str, Any] | None
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], np.ndarray]:
        """按当前课程阶段采样初始 6-DOF 位姿与初速度，也支持 options 显式指定测试起止位姿。"""
        stage_cfg = self.env_cfg["curriculum_stages"][self.curriculum_stage]
        rng = self._pose_rng if self._pose_rng is not None else self.np_random

        if options and "init_pos" in options:
            x, y = float(options["init_pos"][0]), float(options["init_pos"][1])
            z = (
                float(options["init_pos"][2])
                if len(options["init_pos"]) > 2
                else self.params.equilibrium_z
            )
        else:
            x = float(rng.uniform(*stage_cfg["x_range"]))
            y = float(rng.uniform(*stage_cfg["y_range"]))
            z = self.params.equilibrium_z

        if options and "init_yaw" in options:
            yaw = float(options["init_yaw"])
        else:
            yaw_deg = float(rng.uniform(*stage_cfg["yaw_range_deg"]))
            yaw = float(np.deg2rad(yaw_deg))

        roll = float(options.get("init_roll", 0.0)) if options else 0.0
        pitch = float(options.get("init_pitch", 0.0)) if options else 0.0

        if options and "init_vel_body" in options:
            vel6 = np.asarray(options["init_vel_body"], dtype=np.float64)
        else:
            u0 = float(rng.uniform(*stage_cfg["init_u_range"]))
            v0 = float(rng.uniform(*stage_cfg["init_v_range"]))
            r0 = float(rng.uniform(*stage_cfg["init_r_range"]))
            vel6 = np.array([u0, v0, 0.0, 0.0, 0.0, r0], dtype=np.float64)

        return (x, y, z), (roll, pitch, yaw), vel6

    def _build_single_obs(self, state: USVState6DOF) -> np.ndarray:
        """构建常规船载传感器观测向量（默认 17 维；旧版兼容模式 19 维），支持注入传感器噪声。"""
        x, y, z = float(state.pos_world[0]), float(state.pos_world[1]), float(state.pos_world[2])
        roll, pitch, yaw = (
            float(state.euler_rpy[0]),
            float(state.euler_rpy[1]),
            float(state.euler_rpy[2]),
        )
        u, v, w, p, q, r = (float(val) for val in state.vel_body)

        if self.sensor_noise:
            rng = self._noise_rng if self._noise_rng is not None else self.np_random
            x += float(rng.normal(0.0, self._noise_pos_xy))
            y += float(rng.normal(0.0, self._noise_pos_xy))
            z += float(rng.normal(0.0, self._noise_pos_z))
            roll += float(rng.normal(0.0, self._noise_rp_rad))
            pitch += float(rng.normal(0.0, self._noise_rp_rad))
            yaw = wrap_angle_rad(yaw + float(rng.normal(0.0, self._noise_yaw_rad)))
            u += float(rng.normal(0.0, self._noise_vel_xy))
            v += float(rng.normal(0.0, self._noise_vel_xy))
            w += float(rng.normal(0.0, self._noise_vel_z))
            p += float(rng.normal(0.0, self._noise_gyro))
            q += float(rng.normal(0.0, self._noise_gyro))
            r += float(rng.normal(0.0, self._noise_gyro))

        yaw_err = wrap_angle_rad(yaw - self.target_yaw)

        # 从船体指向目标泊位的位移向量，投影到（带测量噪声的）船体水平坐标系
        dx_w = self.target_xy[0] - x
        dy_w = self.target_xy[1] - y
        cy, sy = np.cos(yaw), np.sin(yaw)
        dx_b = cy * dx_w + sy * dy_w
        dy_b = -sy * dx_w + cy * dy_w

        feats = [
            x / 10.0,
            y / 10.0,
            dx_b / 10.0,
            dy_b / 10.0,
            np.cos(yaw_err),
            np.sin(yaw_err),
            z / 0.5,
            roll / 0.6,
            pitch / 0.6,
            u / 3.0,
            v / 2.0,
            w / 1.5,
            p / 2.0,
            q / 2.0,
            r / 1.5,
            self._prev_action[0],
            self._prev_action[1],
        ]
        if self.include_ideal_thrust_obs:
            t_left, t_right = state.thrust_actual
            feats.extend([float(t_left) / 120.0, float(t_right) / 120.0])

        obs = np.array(feats, dtype=np.float32)
        return np.clip(obs, -10.0, 10.0)

    def _get_stacked_obs(self) -> np.ndarray:
        """将滑窗队列按从最旧到最新顺序拼接为一维 float32 观测向量（支持多尺度非均匀延迟）。"""
        if self.history_len == 1:
            return self._obs_history[-1].copy()
        frames = [self._obs_history[-1 - lag] for lag in reversed(self.history_lags)]
        return np.concatenate(frames, axis=0).astype(np.float32, copy=False)

    def _build_privileged_obs_v1(self) -> np.ndarray:
        """构建旧版 12 维特权真值向量（默认向后兼容模式）。"""
        nominal_mass = self.params.hull_dry_mass + self.params.nominal_payload
        phys_priv = np.array(
            [
                (self.params.total_mass - nominal_mass) / 15.0,
                self.params.cg_x / 0.10,
                self.params.cg_y / 0.05,
                self.params.linear_damping_scale - 1.0,
                self.params.thruster_gain - 1.0,
            ],
            dtype=np.float32,
        )  # 5D
        cur_priv = np.array(
            [self._last_current[0], self._last_current[1]],
            dtype=np.float32,
        )  # 2D
        if self.wave_field is not None and self.wave_field.sample.hs_m > 1e-6:
            smp = self.wave_field.sample
            sea_priv = np.array(
                [
                    smp.hs_m / 0.5,
                    np.cos(smp.wave_dir_rad),
                    np.sin(smp.wave_dir_rad),
                ],
                dtype=np.float32,
            )  # 3D
        else:
            sea_priv = np.zeros(3, dtype=np.float32)  # 3D
        thrust_priv = np.clip(self.hydro.thrust_actual / 120.0, -2.0, 2.0).astype(
            np.float32
        )  # 2D
        return np.concatenate([phys_priv, cur_priv, sea_priv, thrust_priv], axis=0)

    def _build_privileged_obs_v2(self, state: USVState6DOF) -> np.ndarray:
        """构建重构版 35 维船体坐标系无跳变纯净特权真值（仅训练期给 Critic，绝不混入部署 Actor）：

          - [0:15]  15D 无传感器噪声的真实 6-DOF 状态（与常规观测同尺度对齐）
          - [15:18]  3D 任务与护舷接触进度 [hold_steps/req, step/max_steps, min(fender/crash, 2)]
          - [18:27]  9D 完整域随机化船体/推进参数（标称船居中为 0、DR 范围约 [-1, 1]）：
                        [质量偏移, cg_x, cg_y, 线性水阻, 二次水阻, 活跃 FSE, 晃荡质量比, 推力增益, 电机滞后 tau]
          - [27:33]  6D 船体坐标系海流与波高幅值加权海况（静水全 0、静水->微浪严格连续无跳变）：
                        [v_cx_b/0.5, v_cy_b/0.5, Hs/0.5, (Hs/0.5)*cos(beta_b), (Hs/0.5)*sin(beta_b), (Hs/0.5)*(Tp-3)/1.5]
          - [33:35]  2D 推进器一阶滞后真实平滑推力 [T_L/120, T_R/120]
        """
        x, y, z = float(state.pos_world[0]), float(state.pos_world[1]), float(state.pos_world[2])
        roll, pitch, yaw = (
            float(state.euler_rpy[0]),
            float(state.euler_rpy[1]),
            float(state.euler_rpy[2]),
        )
        u, v, w, p, q, r = (float(val) for val in state.vel_body)
        yaw_err = wrap_angle_rad(yaw - self.target_yaw)
        dx_w = self.target_xy[0] - x
        dy_w = self.target_xy[1] - y
        cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
        dx_b = cy * dx_w + sy * dy_w
        dy_b = -sy * dx_w + cy * dy_w

        true_state = np.array(
            [
                x / 10.0,
                y / 10.0,
                dx_b / 10.0,
                dy_b / 10.0,
                np.cos(yaw_err),
                np.sin(yaw_err),
                z / 0.5,
                roll / 0.6,
                pitch / 0.6,
                u / 3.0,
                v / 2.0,
                w / 1.5,
                p / 2.0,
                q / 2.0,
                r / 1.5,
            ],
            dtype=np.float32,
        )  # 15D

        hold_prog = float(self._hold_steps) / float(max(1, self.hold_steps_required))
        time_prog = float(self._step_count) / float(max(1, self.max_episode_steps))
        fender_norm = min(
            float(self._last_contact.fender_normal_force) / max(self.fender_crash_force_n, 1.0),
            2.0,
        )
        task_contact = np.array([hold_prog, time_prog, fender_norm], dtype=np.float32)  # 3D

        nominal_mass = self.params.hull_dry_mass + self.params.nominal_payload
        tau_scale = self.params.time_constant / max(self.params.nominal_time_constant, 1e-4)
        phys_priv = np.array(
            [
                (self.params.total_mass - nominal_mass) / 15.0,
                self.params.cg_x / 0.10,
                self.params.cg_y / 0.05,
                (self.params.linear_damping_scale - 1.0) / 0.40,
                (self.params.quad_damping_scale - 1.0) / 0.40,
                (self.params.active_fse_factor - 0.35) / 0.55,
                (self.params.slosh_mass_ratio - 0.45) / 0.25,
                (self.params.thruster_gain - 1.0) / 0.25,
                (tau_scale - 1.0) / 0.55,
            ],
            dtype=np.float32,
        )  # 9D

        vc_x_w, vc_y_w = float(self._last_current[0]), float(self._last_current[1])
        vc_x_b = cy * vc_x_w + sy * vc_y_w
        vc_y_b = -sy * vc_x_w + cy * vc_y_w
        if self.wave_field is not None and self.wave_field.sample.hs_m > 1e-6:
            smp = self.wave_field.sample
            hs_norm = float(smp.hs_m) / 0.5
            beta_b = wrap_angle_rad(float(smp.wave_dir_rad) - yaw)
            tp_norm = (float(smp.tp_s) - 3.0) / 1.5
            sea_priv = np.array(
                [
                    vc_x_b / 0.5,
                    vc_y_b / 0.5,
                    hs_norm,
                    hs_norm * float(np.cos(beta_b)),
                    hs_norm * float(np.sin(beta_b)),
                    hs_norm * tp_norm,
                ],
                dtype=np.float32,
            )  # 6D
        else:
            sea_priv = np.array(
                [vc_x_b / 0.5, vc_y_b / 0.5, 0.0, 0.0, 0.0, 0.0],
                dtype=np.float32,
            )  # 6D

        thrust_priv = np.clip(self.hydro.thrust_actual / 120.0, -2.0, 2.0).astype(
            np.float32
        )  # 2D
        out = np.concatenate([true_state, task_contact, phys_priv, sea_priv, thrust_priv], axis=0)
        return np.clip(out, -10.0, 10.0)

    def _build_privileged_obs(self, state: USVState6DOF | None = None) -> np.ndarray:
        """构建纯净特权真值向量（v1=12D 向后兼容，v2=35D 船体系无跳变重构版，仅训练期给 Critic）。"""
        if self.privileged_obs_mode == "v2":
            st = state if state is not None else self._last_state
            if st is None:
                return np.zeros(PRIVILEGED_OBS_V2_DIM, dtype=np.float32)
            return self._build_privileged_obs_v2(st)
        return self._build_privileged_obs_v1()

    def _compute_r1_potential(self, dist_m: float) -> float:
        """R1 外缘折现位置势（仅在 calm_easy/wave_mild 回合激活，d <= d_near 内梯度归零）。"""
        if not self._r1_active_ep or self._reward_shaping is None:
            return 0.0
        k = float(self._reward_shaping["r1.k"])
        if k <= 0.0:
            return 0.0
        d_far = float(self._reward_shaping["r1.d_far"])
        d_near = float(self._reward_shaping["r1.d_near"])
        return k * _smoothstep01((d_far - float(dist_m)) / max(d_far - d_near, 1e-6))

    def _is_within_berth_criteria(self, state: USVState6DOF) -> bool:
        """判断当前单帧是否同时满足精准靠泊的位置、航向与低速停稳判据。"""
        dist = float(np.hypot(state.pos_world[0] - self.target_xy[0], state.pos_world[1] - self.target_xy[1]))
        yaw_err = abs(wrap_angle_rad(state.euler_rpy[2] - self.target_yaw))
        speed_xy = state.speed_horizontal
        yaw_rate = abs(float(state.vel_body[5]))
        return (
            dist <= self.pos_tol_m
            and yaw_err <= self.yaw_tol_rad
            and speed_xy <= self.speed_tol_mps
            and yaw_rate <= self.yaw_rate_tol_radps
        )

    def _build_info(self, state: USVState6DOF, event: str) -> dict[str, Any]:
        dist = float(np.hypot(state.pos_world[0] - self.target_xy[0], state.pos_world[1] - self.target_xy[1]))
        yaw_err_deg = float(np.rad2deg(abs(wrap_angle_rad(state.euler_rpy[2] - self.target_yaw))))
        sea_info = (
            self.wave_field.sample.to_dict()
            if self.wave_field is not None
            else {
                "sea_state": "custom" if self.disturbance_fn is not None else "calm",
                "hs_m": 0.0,
                "tp_s": 0.0,
                "wave_dir_deg": 0.0,
                "current_speed_mps": float(np.linalg.norm(self._last_current[:2])),
                "current_dir_deg": 0.0,
            }
        )
        return {
            "event": event,
            "is_success": event == "success",
            "step": self._step_count,
            "sim_time_s": float(self.data.time),
            "dist_m": dist,
            "yaw_err_deg": yaw_err_deg,
            "speed_mps": state.speed_horizontal,
            "yaw_rate_radps": abs(float(state.vel_body[5])),
            "max_tilt_deg": state.max_tilt_deg,
            "max_tilt_ep_deg": float(self._max_tilt_ep_deg),
            "hold_steps": self._hold_steps,
            "hold_progress": float(self._hold_steps / self.hold_steps_required),
            "strict_consec_hold_steps": self._strict_consec_hold_steps,
            "max_strict_consec_hold_steps": self._max_strict_consec_hold_steps,
            "r1_potential_next": float(self._last_r1_pot),
            "fender_force_n": float(self._last_contact.fender_normal_force),
            "dock_force_n": float(self._last_contact.dock_normal_force),
            "max_fender_force_ep_n": float(self._max_fender_force_ep),
            "max_dock_force_ep_n": float(self._max_dock_force_ep),
            "energy_acc": float(self._energy_acc),
            "smooth_acc": float(self._smooth_acc),
            "total_mass_kg": float(self.params.total_mass),
            "slosh_disp_y_m": float(state.slosh_disp[1]),
            "fse_gm_t_ratio": float(self.params.stability_metrics["fse_gm_t_ratio"]),
            "dr_scale": float(self._active_dr_scale),
            **sea_info,
            "privileged_obs": self._build_privileged_obs(state),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        if seed is not None or self._phys_rng is None:
            base_int = int(self.np_random.integers(0, 2**63 - 1))
            ss = np.random.SeedSequence(base_int).spawn(4)
            self._phys_rng = np.random.default_rng(ss[0])
            self._wave_rng = np.random.default_rng(ss[1])
            self._pose_rng = np.random.default_rng(ss[2])
            self._noise_rng = np.random.default_rng(ss[3])

        if options and "curriculum_stage" in options:
            self.set_curriculum_stage(str(options["curriculum_stage"]))

        # 1. 每回合刷新 6-DOF 物理参数（空载~满载垃圾、偏载、类自由液面折减与阻尼波动）
        use_dr = (
            bool(options["domain_randomization"])
            if (options and "domain_randomization" in options)
            else self.domain_randomization
        )
        eff_dr_scale = (
            float(options["dr_scale"])
            if (options and "dr_scale" in options and options["dr_scale"] is not None)
            else self.dr_scale
        )
        if not (0.0 <= eff_dr_scale <= 1.0):
            raise ValueError(f"dr_scale must be within [0.0, 1.0], got {eff_dr_scale}.")
        self._active_dr_scale = eff_dr_scale
        phys_overrides = options.get("physics_overrides") if options else None
        self.params = build_otter_params(
            cfg_path=self.physics_cfg_path,
            randomize=use_dr,
            rng=self._phys_rng,
            overrides=phys_overrides,
            dr_scale=eff_dr_scale,
        )
        self.hydro.update_params(self.params, self.model)

        # 2. 若未指定外部 disturbance_fn，则按当前海况配置重新采样波浪谱与定常海流
        if self.disturbance_fn is None:
            sea_name = self._resolve_sea_state_name(options)
            wave_overrides = options.get("wave_overrides") if options else None
            self.wave_field = build_wave_current_field(
                sea_state=sea_name,
                cfg_path=self.sea_states_cfg_path,
                rng=self._wave_rng,
                overrides=wave_overrides,
                gravity=self.params.gravity,
            )
        else:
            self.wave_field = None

        pos_xyz, rpy, vel6 = self._sample_initial_pose(options)
        state = self.hydro.reset(
            self.model, self.data, pos_xyz=pos_xyz, rpy=rpy, vel_body_6dof=vel6
        )

        self._step_count = 0
        self._hold_steps = 0
        self._strict_consec_hold_steps = 0
        self._max_strict_consec_hold_steps = 0
        self._prev_action[:] = 0.0
        dx0 = float(state.pos_world[0] - self.target_xy[0])
        dy0 = float(state.pos_world[1] - self.target_xy[1])
        self._prev_dist = float(np.hypot(dx0, dy0))
        self._prev_guide_dist = float(np.hypot(dx0, self.guide_y_scale * dy0))
        init_yaw_err = wrap_angle_rad(state.euler_rpy[2] - self.target_yaw)
        self._prev_head_pot = float(np.exp(-self._prev_dist / 3.0) * np.cos(init_yaw_err))
        self._r1_active_ep = bool(self._r1_on and self.curriculum_stage in ("calm_easy", "wave_mild"))
        r6_stages = (
            ("calm_easy", "wave_mild")
            if (self._reward_shaping is not None and self._reward_shaping["r6.include_mild"])
            else ("calm_easy",)
        )
        self._r6_active_ep = bool(self._r6_on and self.curriculum_stage in r6_stages)
        self._prev_r1_pot = self._compute_r1_potential(self._prev_dist)
        self._last_r1_pot = self._prev_r1_pot
        self._r4_peak_risk = 0.0
        self._max_fender_force_ep = 0.0
        self._max_dock_force_ep = 0.0
        self._max_tilt_ep_deg = state.max_tilt_deg
        self._energy_acc = 0.0
        self._smooth_acc = 0.0
        self._last_current[:] = 0.0
        self._last_wave_wrench[:] = 0.0
        if self.wave_field is not None:
            cur_w, wave_b = self.wave_field.compute_disturbance(0.0, state, self.params)
            self._last_current = cur_w
            self._last_wave_wrench = wave_b
        elif self.disturbance_fn is not None:
            cur_w, wave_b = self.disturbance_fn(0.0, state)
            self._last_current = np.asarray(cur_w, dtype=np.float64)
            self._last_wave_wrench = np.asarray(wave_b, dtype=np.float64)
        self._last_contact = read_berth_contacts(self.model, self.data)
        self._last_state = state

        single_obs = self._build_single_obs(state)
        self._obs_history.clear()
        for _ in range(self._history_buf_len):
            self._obs_history.append(single_obs.copy())

        return self._get_stacked_obs(), self._build_info(state, event="reset")

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        cmd_thrust = self._action_to_thrust_n(act)

        # 在单个控制周期（5 个 0.01 s 物理步）内持续步进，并记录峰值碰撞力与倾角
        peak_fender_force = 0.0
        peak_dock_force = 0.0
        peak_contact = ContactSummary(0.0, 0.0, 0.0, 0, 0, ())
        state = self._last_state

        for _ in range(self.control_substeps):
            if self.disturbance_fn is not None and state is not None:
                cur_w, wave_b = self.disturbance_fn(float(self.data.time), state)
                self._last_current = np.asarray(cur_w, dtype=np.float64)
                self._last_wave_wrench = np.asarray(wave_b, dtype=np.float64)
            elif self.wave_field is not None and state is not None:
                cur_w, wave_b = self.wave_field.compute_disturbance(
                    float(self.data.time), state, self.params
                )
                self._last_current = cur_w
                self._last_wave_wrench = wave_b
            else:
                self._last_current[:] = 0.0
                self._last_wave_wrench[:] = 0.0

            state = self.hydro.step(
                self.model,
                self.data,
                cmd_thrust=cmd_thrust,
                current_vel_world=self._last_current,
                wave_wrench_body=self._last_wave_wrench,
            )
            self._max_tilt_ep_deg = max(self._max_tilt_ep_deg, state.max_tilt_deg)
            c = read_berth_contacts(self.model, self.data)
            if c.fender_normal_force > peak_fender_force:
                peak_fender_force = c.fender_normal_force
            if c.dock_normal_force > peak_dock_force:
                peak_dock_force = c.dock_normal_force
            if (c.fender_normal_force + c.dock_normal_force) >= (
                peak_contact.fender_normal_force + peak_contact.dock_normal_force
            ):
                peak_contact = c

        assert state is not None
        self._last_state = state
        self._last_contact = ContactSummary(
            fender_normal_force=peak_fender_force,
            dock_normal_force=peak_dock_force,
            max_normal_force=max(peak_contact.max_normal_force, peak_fender_force, peak_dock_force),
            fender_contact_count=peak_contact.fender_contact_count,
            dock_contact_count=peak_contact.dock_contact_count,
            contact_geoms=peak_contact.contact_geoms,
        )
        self._max_fender_force_ep = max(self._max_fender_force_ep, peak_fender_force)
        self._max_dock_force_ep = max(self._max_dock_force_ep, peak_dock_force)
        self._step_count += 1

        # ---------- 1. 计算核心位姿与速度指标 ----------
        x, y, _ = state.pos_world
        roll, pitch, yaw = state.euler_rpy
        dx = float(x - self.target_xy[0])
        dy = float(y - self.target_xy[1])
        dist = float(np.hypot(dx, dy))
        guide_dist = float(np.hypot(dx, self.guide_y_scale * dy))
        yaw_err = wrap_angle_rad(yaw - self.target_yaw)
        speed_xy = state.speed_horizontal

        # 平滑参考航向：远距沿椭圆对中方向指向泊口，近距平滑过渡到目标航向 0
        alpha_near = float(np.exp(-((dist / 2.2) ** 2)))
        psi_to_berth = float(np.arctan2(-(self.guide_y_scale * dy), max(-dx, 0.6)))
        psi_ref = (1.0 - alpha_near) * psi_to_berth + alpha_near * self.target_yaw
        heading_err_ref = wrap_angle_rad(yaw - psi_ref)

        # ---------- 2. 构造无蹭分漏洞的多目标稠密奖励 ----------
        rw = self.rw
        head_pot = float(np.exp(-dist / 3.0) * np.cos(yaw_err))

        r_prog = rw["progress"] * (self._prev_guide_dist - guide_dist)
        r_head_pot = rw["heading_pot"] * (head_pot - self._prev_head_pot)
        r_dist_cost = rw["dist_cost"] * min(dist / 5.0, 1.5)
        r_head_cost = rw["heading_cost"] * (1.0 - float(np.cos(heading_err_ref)))
        r_near_yaw = rw["near_yaw_cost"] * float(np.exp(-((dist / 1.8) ** 2))) * (1.0 - float(np.cos(yaw_err)))
        r_near_speed = (
            rw["near_speed_cost"]
            * float(np.exp(-((dist / self._near_speed_radius_m) ** 2)))
            * min(speed_xy / 1.0, 2.0)
        )
        if self._r2_on and self._reward_shaping is not None:
            rs = self._reward_shaping
            rot_wb = self.data.xmat[self.hydro.body_id].reshape(3, 3)
            vel_world_xy = rot_wb[:2, :] @ state.vel_body[:3]
            v_close = max(
                0.0,
                -(dx * float(vel_world_xy[0]) + dy * float(vel_world_xy[1])) / max(dist, 1e-6),
            )
            d_in = float(rs["r2.d_in"])
            w_r2 = _smoothstep01((dist - d_in) / float(rs["r2.d_in_span"])) * _smoothstep01(
                (float(rs["r2.d_out"]) - dist) / float(rs["r2.d_out_span"])
            )
            v_ref = min(
                float(rs["r2.v_max"]),
                float(np.sqrt(self.speed_tol_mps**2 + 2.0 * float(rs["r2.a_b"]) * max(0.0, dist - d_in))),
            )
            r_brake = -float(rs["r2.k"]) * _quadstep01((v_close - v_ref) / float(rs["r2.dv"]))
            r_near_speed = (1.0 - w_r2) * r_near_speed + w_r2 * (
                float(rs["r2.eta"]) * r_near_speed + r_brake
            )

        # 仅在泊位极近距（默认 d < precision_radius_m）激活居中 + 对正 + 低速三重精停吸引
        r_prec = (
            rw["precision_bonus"]
            * float(np.exp(-((dist / 0.38) ** 2)))
            * float(np.exp(-((yaw_err / 0.25) ** 2)))
            * float(np.exp(-((speed_xy / 0.30) ** 2)))
            if dist < self._precision_radius_m
            else 0.0
        )

        # 动作能耗与平滑约束
        act_sq = float(np.dot(act, act))
        dact = act - self._prev_action
        dact_sq = float(np.dot(dact, dact))
        self._energy_acc += float(np.sum(np.abs(state.thrust_actual))) * self.dt_ctrl
        self._smooth_acc += float(np.linalg.norm(dact))

        r_act = rw["action_l2"] * act_sq
        r_smooth = rw["action_smooth"] * dact_sq
        r_time = rw["time_penalty"]

        # 6-DOF 异常大倾角温和抑制（8 度以内免罚）
        max_tilt_rad = max(abs(roll), abs(pitch))
        excess_tilt = max(0.0, max_tilt_rad - np.deg2rad(8.0))
        r_tilt = rw["tilt_penalty"] * (excess_tilt**2)

        # 防止绕到 U 型码头外侧死角贴墙蹭距离
        r_outside_pier = rw["outside_pier_penalty"] if (x > -1.2 and abs(y) > 1.25) else 0.0

        # 泊位内部（x > -1.30 且 |y| < 1.00）温和防贴墙势能：|y| <= 0.22 m 零罚，迫使居中留出横摇余量
        wall_cost_coef = float(rw.get("wall_margin_cost", 0.0))
        if wall_cost_coef != 0.0 and x > -1.30 and abs(y) < 1.00 and abs(y) > 0.22:
            r_wall = wall_cost_coef * ((abs(y) - 0.22) ** 2)
        else:
            r_wall = 0.0

        # 橡胶护舷轻触（<= 180 N）允许免罚；超过安全上限后按超额法向力渐进惩罚并做单步下限封顶
        excess_fender = max(0.0, peak_fender_force - self.fender_safe_force_n)
        r_fender_raw = rw["fender_excess_per_n"] * excess_fender
        fender_cap = rw.get("fender_step_cap")
        if fender_cap is not None and float(fender_cap) < 0.0:
            r_fender = max(float(fender_cap), r_fender_raw)
        else:
            r_fender = r_fender_raw

        reward = (
            r_prog
            + r_head_pot
            + r_dist_cost
            + r_head_cost
            + r_near_yaw
            + r_near_speed
            + r_prec
            + r_act
            + r_smooth
            + r_time
            + r_tilt
            + r_outside_pier
            + r_wall
            + r_fender
        )
        if self._r3_on and self._reward_shaping is not None:
            rs = self._reward_shaping
            rho_y = 0.54 * abs(float(np.cos(yaw))) + 1.0 * abs(float(np.sin(yaw)))
            w_r3 = _smoothstep01(
                (x - float(rs["r3.x_far"])) / float(rs["r3.x_far_span"])
            ) * _smoothstep01((float(rs["r3.x_near"]) - x) / float(rs["r3.x_near_span"]))
            r_r3 = (
                -float(rs["r3.k"])
                * w_r3
                * _quadstep01((abs(y) + rho_y - (1.06 - float(rs["r3.margin"]))) / float(rs["r3.dy"]))
            )
            reward += r_r3
        if self._r4_on and self._reward_shaping is not None:
            rs = self._reward_shaping
            if peak_fender_force > self.fender_safe_force_n:
                base_j = float(rs["r4.base_jump"])
                f_span = max(self.fender_crash_force_n - self.fender_safe_force_n, 1e-6)
                q_risk = base_j + (1.0 - base_j) * float(
                    np.clip((peak_fender_force - self.fender_safe_force_n) / f_span, 0.0, 1.0)
                )
            else:
                q_risk = 0.0
            new_peak_risk = max(self._r4_peak_risk, q_risk)
            if new_peak_risk > self._r4_peak_risk:
                reward += -float(rs["r4.k"]) * (new_peak_risk - self._r4_peak_risk)
                self._r4_peak_risk = new_peak_risk
        if self._r6_active_ep and self._reward_shaping is not None:
            rs = self._reward_shaping
            w_r6_dist = _smoothstep01((dist - float(rs["r6.d_start"])) / float(rs["r6.d_span"]))
            if w_r6_dist > 0.0:
                v_guide = (self._prev_guide_dist - guide_dist) / max(self.dt_ctrl, 1e-6)
                w_r6_stall = _smoothstep01((float(rs["r6.v_min"]) - v_guide) / float(rs["r6.v_span"]))
                reward += -float(rs["r6.k"]) * w_r6_dist * w_r6_stall

        # ---------- 3. 判定终止、停稳成功与截断 ----------
        terminated = False
        truncated = False
        event = "running"

        in_berth_ok = self._is_within_berth_criteria(state)
        if in_berth_ok and peak_dock_force <= 1.0 and peak_fender_force <= self.fender_safe_force_n:
            self._hold_steps += 1
            self._strict_consec_hold_steps += 1
            if self._strict_consec_hold_steps > self._max_strict_consec_hold_steps:
                self._max_strict_consec_hold_steps = self._strict_consec_hold_steps
            center_weight = 0.5 + 0.5 * float(np.exp(-((dy / 0.22) ** 2)))
            reward += rw["hold_step_bonus"] * center_weight
        else:
            self._hold_steps = max(0, self._hold_steps - 2) if dist < 0.50 else 0
            self._strict_consec_hold_steps = 0

        # 按安全优先级依次判定终止事件
        if peak_dock_force > self.dock_crash_force_n:
            terminated = True
            event = "dock_crash"
            reward += rw["dock_crash_penalty"]
        elif peak_fender_force > self.fender_crash_force_n:
            terminated = True
            event = "fender_crash"
            reward += rw["fender_crash_penalty"]
        elif state.max_tilt_deg > self.max_tilt_deg:
            terminated = True
            event = "capsize"
            reward += rw["capsize_penalty"]
        elif (
            x < self.bounds_x[0]
            or x > self.bounds_x[1]
            or y < self.bounds_y[0]
            or y > self.bounds_y[1]
            or dist > self.max_radius_m
            or (x > 0.3 and abs(y) > 2.2)
        ):
            terminated = True
            event = "out_of_bounds"
            reward += rw["oob_penalty"]
        elif self._hold_steps >= self.hold_steps_required:
            terminated = True
            event = "success"
            reward += rw["success_bonus"]
        elif self._step_count >= self.max_episode_steps:
            truncated = True
            event = "timeout"

        if self._r1_active_ep and self._reward_shaping is not None:
            r1_pot_next = 0.0 if terminated else self._compute_r1_potential(dist)
            r1_gamma = float(self._reward_shaping["r1.gamma"])
            reward += r1_gamma * r1_pot_next - self._prev_r1_pot
            self._prev_r1_pot = r1_pot_next
            self._last_r1_pot = r1_pot_next
        else:
            self._last_r1_pot = 0.0

        self._prev_dist = dist
        self._prev_guide_dist = guide_dist
        self._prev_head_pot = head_pot
        self._prev_action = act.copy()

        single_obs = self._build_single_obs(state)
        self._obs_history.append(single_obs)

        return (
            self._get_stacked_obs(),
            float(reward),
            terminated,
            truncated,
            self._build_info(state, event=event),
        )

    def render(self) -> np.ndarray | None:
        """渲染当前港口俯视视角 RGB 帧（用于轨迹快照与对比视频录制）。"""
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 0
        opt.geomgroup[2] = 1  # 仅渲染 Group 2 视觉外观层
        opt.sitegroup[:] = 0
        self._renderer.update_scene(self.data, camera="harbor_overview", scene_option=opt)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        super().close()
