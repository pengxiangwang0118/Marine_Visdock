"""Fossen 6-DOF 无人船浮力、水动力、推进器一阶滞后与 MuJoCo 实时耦合模块。

数值稳定性核心设计（解决各向异性水附加质量在刚体引擎中的显式发散问题）：
  1. 转动三轴附加惯量直接并入 MuJoCo body_inertia（原生隐式求解，零发散风险）；
  2. 平动质量在 MuJoCo 中设为纵荡总有效质量 m_mj = m_11 = m_total + m_Au，使双桨推进器沿船体 +X
     的推力与转向/纵倾力矩在 MuJoCo 内部天然精确；
  3. 横荡与垂荡方向的附加质量差异通过精确加速度映射 f_mj = m_mj * M_t^{-1} * f_phys 实现，
     同时抵消 MuJoCo 内部刚体重力与刚体科氏项，代入 Fossen 精确静水浮力、回复力矩与流体科氏阻尼。
"""

from __future__ import annotations

from dataclasses import dataclass
import mujoco
import numpy as np

from marine_visdock.physics.params import Otter6DOFParams


@dataclass
class USVState6DOF:
    """可读的 6-DOF 船体运动状态快照（MuJoCo FLU 约定）。"""

    pos_world: np.ndarray      # [x, y, z] 世界坐标 (m)
    quat: np.ndarray           # [qw, qx, qy, qz] 单位四元数
    euler_rpy: np.ndarray      # [roll, pitch, yaw] 欧拉角 (rad)
    vel_body: np.ndarray       # [u, v, w, p, q, r] 船体坐标系 6 维速度 (m/s, rad/s)
    thrust_actual: np.ndarray  # [T_left, T_right] 经一阶滞后后的实际推力 (N)

    @property
    def speed_horizontal(self) -> float:
        return float(np.hypot(self.vel_body[0], self.vel_body[1]))

    @property
    def max_tilt_deg(self) -> float:
        return float(np.rad2deg(max(abs(self.euler_rpy[0]), abs(self.euler_rpy[1]))))


def rotmat_to_euler_zyx(rot: np.ndarray) -> np.ndarray:
    """将 3x3 旋转矩阵 R_b^n 转换为 ZYX 内旋欧拉角 [roll, pitch, yaw] (rad)。"""
    sin_pitch = float(np.clip(-rot[2, 0], -1.0, 1.0))
    pitch = float(np.arcsin(sin_pitch))
    roll = float(np.arctan2(rot[2, 1], rot[2, 2]))
    yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    return np.array([roll, pitch, yaw], dtype=np.float64)


def euler_zyx_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """将 ZYX 欧拉角 (roll, pitch, yaw) 转换为 MuJoCo [qw, qx, qy, qz] 单位四元数。"""
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


class Fossen6DOFHydrodynamics:
    """绑定到 MuJoCo `otter_usv` 刚体的 6-DOF Fossen 水动力与推进器物理引擎外挂。"""

    def __init__(self, params: Otter6DOFParams, body_name: str = "otter_usv") -> None:
        self.params = params
        self.body_name = body_name
        self.body_id: int = -1
        self.thrust_actual = np.zeros(2, dtype=np.float64)
        self._vel6_buf = np.zeros(6, dtype=np.float64)
        self._refresh_cached_terms()

    def _refresh_cached_terms(self) -> None:
        p = self.params
        self.m_trans = p.eff_mass_trans          # [m11, m22, m33]
        self.i_rot = p.eff_inertia_rot           # [I44, I55, I66]
        self.m_mj = float(self.m_trans[0])       # MuJoCo 标量质量对齐纵荡 m11
        self.g33, self.g44, self.g55 = p.hydrostatic_stiffness
        self.d_lin = p.linear_damping_6dof
        self.d_quad = p.quad_damping_6dof

    def update_params(self, params: Otter6DOFParams, model: mujoco.MjModel) -> None:
        """切换新一回合的参数（如域随机化更新空载/满载质量与阻尼）并同步至 MuJoCo。"""
        self.params = params
        self._refresh_cached_terms()
        self.sync_to_mujoco(model)

    def sync_to_mujoco(self, model: mujoco.MjModel) -> None:
        """将当前参数表的有效质量、三轴转动惯量、重心偏移和推力限幅写入 MuJoCo 内存。"""
        self.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.body_name)
        if self.body_id < 0:
            raise ValueError(f"Body '{self.body_name}' not found in MuJoCo model.")

        model.body_mass[self.body_id] = self.m_mj
        model.body_inertia[self.body_id, :] = self.i_rot
        model.body_ipos[self.body_id, :] = [self.params.cg_x, 0.0, self.params.cg_z]

        # 同步执行器推力硬限幅
        model.actuator_ctrlrange[:, 0] = self.params.max_reverse_thrust
        model.actuator_ctrlrange[:, 1] = self.params.max_forward_thrust

        # 同步模型常量（使新质量/惯量立即在动力学中生效）
        mujoco.mj_setConst(model, mujoco.MjData(model))

    def reset(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        pos_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
        vel_body_6dof: np.ndarray | None = None,
    ) -> USVState6DOF:
        """重置船体 6-DOF 位姿、速度、推进器滞后状态与外部流体力。"""
        if self.body_id < 0:
            self.sync_to_mujoco(model)

        mujoco.mj_resetData(model, data)
        quat = euler_zyx_to_quat(*rpy)
        data.qpos[0:3] = pos_xyz
        data.qpos[3:7] = quat

        if vel_body_6dof is not None:
            v6 = np.asarray(vel_body_6dof, dtype=np.float64)
            mujoco.mj_forward(model, data)
            rot = data.xmat[self.body_id].reshape(3, 3)
            # freejoint qvel = [v_world(3), omega_body(3)]
            data.qvel[0:3] = rot @ v6[0:3]
            data.qvel[3:6] = v6[3:6]
        else:
            data.qvel[:] = 0.0

        self.thrust_actual[:] = 0.0
        data.ctrl[:] = 0.0
        data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(model, data)
        return self.read_state(model, data)

    def read_state(self, model: mujoco.MjModel, data: mujoco.MjData) -> USVState6DOF:
        """读取当前船体 6-DOF 状态（位置取水线原点 xpos，速度取船体局部坐标系 CoM 6维速度）。"""
        if self.body_id < 0:
            self.sync_to_mujoco(model)

        rot = data.xmat[self.body_id].reshape(3, 3)
        euler_rpy = rotmat_to_euler_zyx(rot)

        # MuJoCo mj_objectVelocity (flg_local=1) 返回 [wx, wy, wz, vx, vy, vz]
        mujoco.mj_objectVelocity(
            model, data, mujoco.mjtObj.mjOBJ_BODY, self.body_id, self._vel6_buf, 1
        )
        vel_body = np.concatenate([self._vel6_buf[3:6], self._vel6_buf[0:3]]).copy()

        return USVState6DOF(
            pos_world=data.xpos[self.body_id].copy(),
            quat=data.xquat[self.body_id].copy(),
            euler_rpy=euler_rpy,
            vel_body=vel_body,
            thrust_actual=self.thrust_actual.copy(),
        )

    def step_thrusters(self, cmd_thrust: np.ndarray, dt: float) -> np.ndarray:
        """按一阶惯性环节更新双桨实际推力，并施加物理饱和限幅与效率倍率。"""
        p = self.params
        target = np.clip(
            np.asarray(cmd_thrust, dtype=np.float64) * p.thruster_gain,
            p.max_reverse_thrust,
            p.max_forward_thrust,
        )
        alpha = min(1.0, dt / max(p.time_constant, 1e-4))
        self.thrust_actual += alpha * (target - self.thrust_actual)
        return self.thrust_actual.copy()

    def apply_forces(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        actual_thrust: np.ndarray,
        current_vel_world: np.ndarray | None = None,
        wave_wrench_body: np.ndarray | None = None,
    ) -> None:
        """计算当前时刻 6-DOF 浮力回复、水动力阻尼、科氏项与风浪载荷，并注入 MuJoCo。"""
        if self.body_id < 0:
            self.sync_to_mujoco(model)

        rot = data.xmat[self.body_id].reshape(3, 3)
        euler_rpy = rotmat_to_euler_zyx(rot)
        roll, pitch, _ = euler_rpy

        # 读取船体坐标系 6 维速度: v_b = [u, v, w], omega_b = [p, q, r]
        mujoco.mj_objectVelocity(
            model, data, mujoco.mjtObj.mjOBJ_BODY, self.body_id, self._vel6_buf, 1
        )
        omega_b = self._vel6_buf[0:3].copy()
        v_b = self._vel6_buf[3:6].copy()

        # 相对水流速度（计入定常海流）
        if current_vel_world is not None:
            vc_world = np.asarray(current_vel_world, dtype=np.float64)
            vc_body = rot.T @ vc_world
        else:
            vc_body = np.zeros(3, dtype=np.float64)

        v_rel = v_b - vc_body
        nu_rel = np.concatenate([v_rel, omega_b])

        # 1. Fossen 6-DOF 水动力阻尼（线性 + 二次非线性）
        tau_damp = -(self.d_lin * nu_rel + self.d_quad * np.abs(nu_rel) * nu_rel)
        f_damp_b = tau_damp[0:3]
        t_damp_b = tau_damp[3:6]

        # 2. Fossen 静水浮力与稳性回复力/力矩（垂荡力沿世界 +Z 方向，转换至船体系）
        z_heave = float(data.xpos[self.body_id, 2] - self.params.equilibrium_z)
        f_buoy_world = np.array([0.0, 0.0, -self.g33 * z_heave], dtype=np.float64)
        f_buoy_b = rot.T @ f_buoy_world
        t_buoy_b = np.array([-self.g44 * roll, -self.g55 * pitch, 0.0], dtype=np.float64)

        # 3. 外部 6-DOF 波浪载荷（一阶高频摇荡 + 二阶慢漂，后续由波浪模块提供）
        if wave_wrench_body is not None:
            w6 = np.asarray(wave_wrench_body, dtype=np.float64)
            f_wave_b = w6[0:3]
            t_wave_b = w6[3:6]
        else:
            f_wave_b = np.zeros(3, dtype=np.float64)
            t_wave_b = np.zeros(3, dtype=np.float64)

        # 4. 平动加速度映射（精确实现各向异性附加质量 M_t = diag(m11, m22, m33)）
        #    抵消 MuJoCo 内部刚体科氏项 (+omega x v)，代以 Fossen 总质量科氏项 (-omega x (M_t * v_rel))
        f_phys_b = f_damp_b + f_buoy_b + f_wave_b
        coriolis_fossen = np.cross(omega_b, self.m_trans * v_rel)
        acc_target_b = (f_phys_b - coriolis_fossen) / self.m_trans
        f_xfrc_b = self.m_mj * (acc_target_b + np.cross(omega_b, v_b))

        # 转换至世界坐标系并精确抵消 MuJoCo 标量重力 (0, 0, +m_mj * g)
        f_xfrc_world = rot @ f_xfrc_b + np.array([0.0, 0.0, self.m_mj * self.params.gravity])

        # 5. 转动三轴直接施加物理阻尼、稳性回复与波浪力矩（转动惯量已原生含附加惯量）
        t_xfrc_b = t_damp_b + t_buoy_b + t_wave_b
        t_xfrc_world = rot @ t_xfrc_b

        data.xfrc_applied[self.body_id, 0:3] = f_xfrc_world
        data.xfrc_applied[self.body_id, 3:6] = t_xfrc_world
        data.ctrl[0] = float(actual_thrust[0])
        data.ctrl[1] = float(actual_thrust[1])

    def step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cmd_thrust: np.ndarray,
        current_vel_world: np.ndarray | None = None,
        wave_wrench_body: np.ndarray | None = None,
    ) -> USVState6DOF:
        """执行单个物理步长（dt = model.opt.timestep）：更新推进器 -> 注入 6-DOF 流体力 -> mj_step。"""
        dt = float(model.opt.timestep)
        actual = self.step_thrusters(cmd_thrust, dt)
        self.apply_forces(
            model,
            data,
            actual_thrust=actual,
            current_vel_world=current_vel_world,
            wave_wrench_body=wave_wrench_body,
        )
        mujoco.mj_step(model, data)
        return self.read_state(model, data)
