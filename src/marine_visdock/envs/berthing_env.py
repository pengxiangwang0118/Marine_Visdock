"""基于 MuJoCo 6-DOF 物理仿真引擎的无人船自主靠泊 Gymnasium 标准环境。

核心设计要点：
  1. 严格区分常规传感器观测（obs，仅含 IMU/GNSS/ESC 可测物理量，供 Actor 使用）与
     特权真值信息（info["privileged_obs"]，含真实质量/阻尼偏移、海流、6-DOF 波浪载荷与
     护舷碰撞力，供后续非对称 Critic 教练使用），训练期与部署期信息天然解耦；
  2. 支持历史观测滑窗（history_len >= 1）和外部波浪/海流扰动回调接口，后续叠加波浪
     与特权 PPO 时无需推倒重写环境；
  3. 采用“势能靠近 + 航向平滑对准 + 三重精停减速 + 连续停稳 2 秒大额奖励 + 推进器平滑约束”
     的多目标稠密奖励机制，杜绝原地刷分与高频抽搐。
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
    build_otter_params,
    read_berth_contacts,
)

# 外部环境扰动回调签名: (sim_time_s, state_6dof) -> (current_vel_world_3d, wave_wrench_body_6d)
DisturbanceFn = Callable[[float, USVState6DOF], tuple[np.ndarray, np.ndarray]]

SINGLE_OBS_DIM = 19
PRIVILEGED_OBS_DIM = 15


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
        xml_path: Path | None = None,
        domain_randomization: bool | None = None,
        history_len: int | None = None,
        max_episode_steps: int | None = None,
        disturbance_fn: DisturbanceFn | None = None,
        render_mode: str | None = None,
        render_width: int = 800,
        render_height: int = 450,
    ) -> None:
        super().__init__()

        self.env_cfg = load_berthing_env_config(env_cfg_path)
        self.physics_cfg_path = physics_cfg_path or (CONFIGS_DIR / "otter_physics.yaml")
        self.xml_path = xml_path or (ASSETS_DIR / "usv_berthing.xml")

        if curriculum_stage not in self.env_cfg["curriculum_stages"]:
            valid = list(self.env_cfg["curriculum_stages"].keys())
            raise ValueError(f"Unknown curriculum_stage '{curriculum_stage}'. Valid: {valid}")
        self.curriculum_stage = curriculum_stage

        env_sec = self.env_cfg["env"]
        self.max_episode_steps = int(
            max_episode_steps if max_episode_steps is not None else env_sec["max_episode_steps"]
        )
        self.history_len = int(
            history_len if history_len is not None else env_sec["history_len"]
        )
        if self.history_len < 1:
            raise ValueError("history_len must be >= 1.")
        self.domain_randomization = bool(
            domain_randomization
            if domain_randomization is not None
            else env_sec["domain_randomization"]
        )
        self.guide_y_scale = float(env_sec.get("guide_y_scale", 1.6))
        self.disturbance_fn = disturbance_fn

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

        # 构建 MuJoCo 模型、数据与 6-DOF Fossen 物理引擎
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.params: Otter6DOFParams = build_otter_params(
            cfg_path=self.physics_cfg_path, randomize=False
        )
        self.hydro = Fossen6DOFHydrodynamics(self.params)
        self.hydro.sync_to_mujoco(self.model)

        self.dt_sim = float(self.model.opt.timestep)
        self.control_substeps = int(self.params.control_substeps)
        self.dt_ctrl = self.dt_sim * self.control_substeps
        self.hold_steps_required = max(1, int(round(self.hold_duration_s / self.dt_ctrl)))

        # Gymnasium 动作与观测空间定义
        # 动作: [左桨推力指令, 右桨推力指令] ∈ [-1, 1]^2，0 精确对应零推力
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        self.single_obs_dim = SINGLE_OBS_DIM
        self.privileged_obs_dim = PRIVILEGED_OBS_DIM
        obs_dim = self.single_obs_dim * self.history_len
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32
        )

        # 回合运行期状态缓存
        self._step_count = 0
        self._hold_steps = 0
        self._prev_action = np.zeros(2, dtype=np.float64)
        self._prev_dist = 0.0
        self._prev_guide_dist = 0.0
        self._prev_head_pot = 0.0
        self._max_fender_force_ep = 0.0
        self._max_dock_force_ep = 0.0
        self._energy_acc = 0.0
        self._smooth_acc = 0.0
        self._last_current = np.zeros(3, dtype=np.float64)
        self._last_wave_wrench = np.zeros(6, dtype=np.float64)
        self._last_contact = ContactSummary(0.0, 0.0, 0.0, 0, 0, ())
        self._last_state: USVState6DOF | None = None
        self._obs_history: deque[np.ndarray] = deque(maxlen=self.history_len)

    def set_curriculum_stage(self, stage: str) -> None:
        """动态切换课程难度阶段（下一个 reset 生效）。"""
        if stage not in self.env_cfg["curriculum_stages"]:
            valid = list(self.env_cfg["curriculum_stages"].keys())
            raise ValueError(f"Unknown curriculum_stage '{stage}'. Valid: {valid}")
        self.curriculum_stage = stage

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
        rng = self.np_random

        if options and "init_pos" in options:
            x, y = float(options["init_pos"][0]), float(options["init_pos"][1])
            z = float(options["init_pos"][2]) if len(options["init_pos"]) > 2 else 0.0
        else:
            x = float(rng.uniform(*stage_cfg["x_range"]))
            y = float(rng.uniform(*stage_cfg["y_range"]))
            z = 0.0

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
        """构建 19 维常规船载传感器观测向量（全部量纲归一化至约 [-1, 1]）。"""
        x, y, z = state.pos_world
        roll, pitch, yaw = state.euler_rpy
        yaw_err = wrap_angle_rad(yaw - self.target_yaw)

        # 从船体指向目标泊位的位移向量，投影到船体水平坐标系（便于神经网络直观转向）
        dx_w = self.target_xy[0] - x
        dy_w = self.target_xy[1] - y
        cy, sy = np.cos(yaw), np.sin(yaw)
        dx_b = cy * dx_w + sy * dy_w
        dy_b = -sy * dx_w + cy * dy_w

        u, v, w, p, q, r = state.vel_body
        t_left, t_right = state.thrust_actual

        obs = np.array(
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
                self._prev_action[0],
                self._prev_action[1],
                t_left / 120.0,
                t_right / 120.0,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -10.0, 10.0)

    def _get_stacked_obs(self) -> np.ndarray:
        """将滑窗队列拼接为一维 float32 观测向量。"""
        if self.history_len == 1:
            return self._obs_history[-1].copy()
        return np.concatenate(list(self._obs_history), axis=0).astype(np.float32, copy=False)

    def _build_privileged_obs(self) -> np.ndarray:
        """构建 15 维特权真值向量（仅通过 info 传递给训练期 Critic，绝不混入 Actor 观测）。"""
        phys_priv = self.params.privileged_vector()  # 5D
        cur_priv = np.array(
            [self._last_current[0] / 1.0, self._last_current[1] / 1.0],
            dtype=np.float32,
        )  # 2D
        wave_scale = np.array([100.0, 100.0, 200.0, 50.0, 80.0, 50.0], dtype=np.float64)
        wave_priv = (self._last_wave_wrench / wave_scale).astype(np.float32)  # 6D
        contact_priv = np.array(
            [
                self._last_contact.fender_normal_force / 200.0,
                self._last_contact.dock_normal_force / 200.0,
            ],
            dtype=np.float32,
        )  # 2D
        return np.concatenate([phys_priv, cur_priv, wave_priv, contact_priv], axis=0)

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
        return {
            "event": event,
            "is_success": event == "success",
            "step": self._step_count,
            "sim_time_s": float(self.data.time),
            "dist_m": dist,
            "yaw_err_deg": yaw_err_deg,
            "speed_mps": state.speed_horizontal,
            "max_tilt_deg": state.max_tilt_deg,
            "hold_steps": self._hold_steps,
            "hold_progress": float(self._hold_steps / self.hold_steps_required),
            "fender_force_n": float(self._last_contact.fender_normal_force),
            "dock_force_n": float(self._last_contact.dock_normal_force),
            "max_fender_force_ep_n": float(self._max_fender_force_ep),
            "max_dock_force_ep_n": float(self._max_dock_force_ep),
            "energy_acc": float(self._energy_acc),
            "smooth_acc": float(self._smooth_acc),
            "total_mass_kg": float(self.params.total_mass),
            "privileged_obs": self._build_privileged_obs(),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        if options and "curriculum_stage" in options:
            self.set_curriculum_stage(str(options["curriculum_stage"]))

        # 每回合按配置刷新物理参数（开启域随机化时模拟空载~满载垃圾重量与阻尼漂移）
        use_dr = (
            bool(options["domain_randomization"])
            if (options and "domain_randomization" in options)
            else self.domain_randomization
        )
        self.params = build_otter_params(
            cfg_path=self.physics_cfg_path,
            randomize=use_dr,
            rng=self.np_random,
        )
        self.hydro.update_params(self.params, self.model)

        pos_xyz, rpy, vel6 = self._sample_initial_pose(options)
        state = self.hydro.reset(
            self.model, self.data, pos_xyz=pos_xyz, rpy=rpy, vel_body_6dof=vel6
        )

        self._step_count = 0
        self._hold_steps = 0
        self._prev_action[:] = 0.0
        dx0 = float(state.pos_world[0] - self.target_xy[0])
        dy0 = float(state.pos_world[1] - self.target_xy[1])
        self._prev_dist = float(np.hypot(dx0, dy0))
        self._prev_guide_dist = float(np.hypot(dx0, self.guide_y_scale * dy0))
        init_yaw_err = wrap_angle_rad(state.euler_rpy[2] - self.target_yaw)
        self._prev_head_pot = float(np.exp(-self._prev_dist / 3.0) * np.cos(init_yaw_err))
        self._max_fender_force_ep = 0.0
        self._max_dock_force_ep = 0.0
        self._energy_acc = 0.0
        self._smooth_acc = 0.0
        self._last_current[:] = 0.0
        self._last_wave_wrench[:] = 0.0
        self._last_contact = read_berth_contacts(self.model, self.data)
        self._last_state = state

        single_obs = self._build_single_obs(state)
        self._obs_history.clear()
        for _ in range(self.history_len):
            self._obs_history.append(single_obs.copy())

        return self._get_stacked_obs(), self._build_info(state, event="reset")

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        cmd_thrust = self._action_to_thrust_n(act)

        # 在单个控制周期（5 个 0.01 s 物理步）内持续步进，并记录峰值碰撞力
        peak_fender_force = 0.0
        peak_dock_force = 0.0
        peak_contact = ContactSummary(0.0, 0.0, 0.0, 0, 0, ())
        state = self._last_state

        for _ in range(self.control_substeps):
            if self.disturbance_fn is not None and state is not None:
                cur_w, wave_b = self.disturbance_fn(float(self.data.time), state)
                self._last_current = np.asarray(cur_w, dtype=np.float64)
                self._last_wave_wrench = np.asarray(wave_b, dtype=np.float64)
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
        # 原则：椭圆对中距离与航向对准采用势能差（原地停留严格为 0），过程引导采用非正代价，
        # 仅在进入目标泊位区域减速精停并持续保持时给予正向保持与终局成功大奖。
        rw = self.rw
        head_pot = float(np.exp(-dist / 3.0) * np.cos(yaw_err))

        r_prog = rw["progress"] * (self._prev_guide_dist - guide_dist)
        r_head_pot = rw["heading_pot"] * (head_pot - self._prev_head_pot)
        r_dist_cost = rw["dist_cost"] * min(dist / 5.0, 1.5)
        r_head_cost = rw["heading_cost"] * (1.0 - float(np.cos(heading_err_ref)))
        r_near_yaw = rw["near_yaw_cost"] * float(np.exp(-((dist / 1.8) ** 2))) * (1.0 - float(np.cos(yaw_err)))
        r_near_speed = (
            rw["near_speed_cost"] * float(np.exp(-((dist / 1.5) ** 2))) * min(speed_xy / 1.0, 2.0)
        )

        # 仅在泊位极近距（d < 0.7 m）激活居中 + 对正 + 低速三重精停吸引
        r_prec = (
            rw["precision_bonus"]
            * float(np.exp(-((dist / 0.38) ** 2)))
            * float(np.exp(-((yaw_err / 0.25) ** 2)))
            * float(np.exp(-((speed_xy / 0.30) ** 2)))
            if dist < 0.75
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

        # 橡胶护舷轻触（<= 150 N）允许免罚；超过安全上限后按超额法向力渐进惩罚
        excess_fender = max(0.0, peak_fender_force - self.fender_safe_force_n)
        r_fender = rw["fender_excess_per_n"] * excess_fender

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
            + r_fender
        )

        # ---------- 3. 判定终止、停稳成功与截断 ----------
        terminated = False
        truncated = False
        event = "running"

        in_berth_ok = self._is_within_berth_criteria(state)
        if in_berth_ok and peak_dock_force <= 1.0 and peak_fender_force <= self.fender_safe_force_n:
            self._hold_steps += 1
            reward += rw["hold_step_bonus"]
        else:
            # 容忍探索期单帧微抖动（缓慢回退计数而非直接清零），彻底离开泊位仍迅速归零
            self._hold_steps = max(0, self._hold_steps - 2) if dist < 0.50 else 0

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
