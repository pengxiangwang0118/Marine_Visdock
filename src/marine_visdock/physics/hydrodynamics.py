"""Fossen 6-DOF 无人船浮力、水动力、Munk 力矩、湿垃圾类自由液面晃荡与 MuJoCo 实时耦合模块。

核心物理与数值稳定性设计：
  1. 转动三轴附加惯量直接并入 MuJoCo body_inertia（原生隐式求解，零发散风险）；
  2. 平动质量在 MuJoCo 中设为纵荡总有效质量 m_mj = m_11 = m_total + m_Au，使双桨推进器沿船体 +X
     的推力与转向/纵倾力矩在 MuJoCo 内部天然精确；
  3. 横荡与垂荡方向的附加质量差异通过精确加速度映射 f_mj = m_mj * M_t^{-1} * f_phys 实现，
     并严格计入定常无旋海流下的刚体+附加质量平动科氏耦合与附加质量旋转 Munk 力矩
     tau_Munk = -v_r x (M_A_trans * v_r)；
  4. 静水回复采用大倾角 sin(roll)/sin(pitch) 回复力矩、随载重变化的真实吃水下沉 equilibrium_z、
     横向/纵向重心偏载静倾覆力矩，以及基于等效二阶阻尼振子的“零双扣”湿垃圾类自由液面动态晃荡力矩。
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
    slosh_disp: np.ndarray     # [eta_sx, eta_sy] 舱内湿垃圾等效动态晃荡位移 (m)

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
    """绑定到 MuJoCo `otter_usv` 刚体的 6-DOF Fossen 水动力、晃荡与推进器物理引擎外挂。"""

    def __init__(self, params: Otter6DOFParams, body_name: str = "otter_usv") -> None:
        self.params = params
        self.body_name = body_name
        self.body_id: int = -1
        self.thrust_actual = np.zeros(2, dtype=np.float64)
        # 湿垃圾/积水等效二阶晃荡振子状态：[x 纵滑, y 横滑] 位移与速度 (m, m/s)
        self.slosh_pos = np.zeros(2, dtype=np.float64)
        self.slosh_vel = np.zeros(2, dtype=np.float64)
        self._last_slosh_wrench = np.zeros(6, dtype=np.float64)
        self._vel6_buf = np.zeros(6, dtype=np.float64)
        self._refresh_cached_terms()

    def _refresh_cached_terms(self) -> None:
        p = self.params
        self.m_rb = float(p.total_mass)
        self.m_added_trans = p.added_mass_trans.copy()  # [m_Au, m_Av, m_Aw]
        self.m_trans = p.eff_mass_trans.copy()          # [m11, m22, m33]
        self.i_rot = p.eff_inertia_rot.copy()           # [I44, I55, I66]
        self.m_mj = float(self.m_trans[0])              # MuJoCo 标量质量对齐纵荡 m11
        self.g33, self.g44, self.g55 = p.hydrostatic_stiffness
        self.d_lin = p.linear_damping_6dof
        self.d_quad = p.quad_damping_6dof
        self.m_slosh = float(p.slosh_mass)

    def update_params(self, params: Otter6DOFParams, model: mujoco.MjModel) -> None:
        """切换新一回合的参数（如域随机化更新空载/满载质量、自由液面与阻尼）并同步至 MuJoCo。"""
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
        model.body_ipos[self.body_id, :] = [self.params.cg_x, self.params.cg_y, self.params.cg_z]

        # 同步执行器推力硬限幅
        model.actuator_ctrlrange[:, 0] = self.params.max_reverse_thrust
        model.actuator_ctrlrange[:, 1] = self.params.max_forward_thrust

        # 同步模型常量（使新质量/惯量立即在动力学中生效）
        mujoco.mj_setConst(model, mujoco.MjData(model))

    def reset(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        pos_xyz: tuple[float, float, float] | None = None,
        rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
        vel_body_6dof: np.ndarray | None = None,
    ) -> USVState6DOF:
        """重置船体 6-DOF 位姿、速度、推进器滞后状态与湿垃圾晃荡状态。"""
        if self.body_id < 0:
            self.sync_to_mujoco(model)

        mujoco.mj_resetData(model, data)
        if pos_xyz is None:
            pos_xyz = (0.0, 0.0, self.params.equilibrium_z)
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
        # 初始将晃荡振子置于当前初始倾角对应的静态平衡位移，避免开局人工阶跃冲击
        roll0, pitch0, _ = rpy
        p = self.params
        if self.m_slosh > 0.0:
            eq_x = float(np.clip((p.gravity * np.sin(pitch0)) / (p.slosh_omega_x**2), -p.slosh_max_disp_x, p.slosh_max_disp_x))
            eq_y = float(np.clip((-p.gravity * np.sin(roll0)) / (p.slosh_omega_y**2), -p.slosh_max_disp_y, p.slosh_max_disp_y))
            self.slosh_pos[:] = [eq_x, eq_y]
        else:
            self.slosh_pos[:] = 0.0
        self.slosh_vel[:] = 0.0
        self._last_slosh_wrench[:] = 0.0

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
            slosh_disp=self.slosh_pos.copy(),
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

    def _step_cargo_sloshing(
        self,
        roll: float,
        pitch: float,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """推进收集舱湿垃圾/积水等效二阶机械晃荡振子，输出零双扣动态晃荡力与力矩（船体 FLU 系）。

        推导说明（避免与静力学 Delta_GM 重复扣除）：
          - 静态平衡时的自由液面稳性折减已精确计入 G44 / G55；
          - 此处振子跟踪波浪/摇荡激励下的动态滞后偏移 delta_eta = eta_s - eta_eq(roll, pitch)，
            仅向船体注入由相位滞后与惯性冲撞产生的纯动态晃荡力与倾覆力矩。
        """
        if self.m_slosh <= 1e-6:
            self.slosh_pos[:] = 0.0
            self.slosh_vel[:] = 0.0
            self._last_slosh_wrench[:] = 0.0
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

        p = self.params
        g = p.gravity
        wx = p.slosh_omega_x
        wy = p.slosh_omega_y
        zeta = p.slosh_zeta

        # FLU 中：pitch > 0 为首倾（重力沿 +X 推向船头）；roll > 0 为右倾（重力沿 -Y 推向右舷）
        drive_x = g * np.sin(pitch)
        drive_y = -g * np.sin(roll)

        # 半隐式 Euler 积分（dt = 0.01 s，omega <= 5 rad/s，数值无条件稳定）
        acc_x = drive_x - 2.0 * zeta * wx * self.slosh_vel[0] - (wx**2) * self.slosh_pos[0]
        acc_y = drive_y - 2.0 * zeta * wy * self.slosh_vel[1] - (wy**2) * self.slosh_pos[1]

        self.slosh_vel[0] += acc_x * dt
        self.slosh_vel[1] += acc_y * dt
        self.slosh_pos[0] += self.slosh_vel[0] * dt
        self.slosh_pos[1] += self.slosh_vel[1] * dt

        # 收集舱壁面碰撞限位（触壁时吸收大部分动能，模拟湿垃圾贴壁阻力）
        if abs(self.slosh_pos[0]) > p.slosh_max_disp_x:
            self.slosh_pos[0] = float(np.sign(self.slosh_pos[0]) * p.slosh_max_disp_x)
            self.slosh_vel[0] *= -0.15
        if abs(self.slosh_pos[1]) > p.slosh_max_disp_y:
            self.slosh_pos[1] = float(np.sign(self.slosh_pos[1]) * p.slosh_max_disp_y)
            self.slosh_vel[1] *= -0.15

        # 准静力平衡位置（该部分对应静力学 Delta_GM 折减，需扣除以免双重计入）
        eq_x = float(np.clip(drive_x / (wx**2), -p.slosh_max_disp_x, p.slosh_max_disp_x))
        eq_y = float(np.clip(drive_y / (wy**2), -p.slosh_max_disp_y, p.slosh_max_disp_y))
        dyn_dx = self.slosh_pos[0] - eq_x
        dyn_dy = self.slosh_pos[1] - eq_y

        # 动态反作用力（湿垃圾加速滑移对船体的牛顿第三定律反冲）与动态相位滞后力矩
        # 对加速度反力做温和限幅避免刚性碰壁瞬间数值尖峰
        f_slosh_x = float(np.clip(-self.m_slosh * acc_x, -60.0, 60.0))
        f_slosh_y = float(np.clip(-self.m_slosh * acc_y, -60.0, 60.0))
        # FLU 中：r_s x F_g = (dx, dy, 0) x (0, 0, -m_s g) = (-m_s g * dy, +m_s g * dx, 0)
        t_slosh_x = float(-self.m_slosh * g * dyn_dy)
        t_slosh_y = float(self.m_slosh * g * dyn_dx)

        f_slosh_b = np.array([f_slosh_x, f_slosh_y, 0.0], dtype=np.float64)
        t_slosh_b = np.array([t_slosh_x, t_slosh_y, 0.0], dtype=np.float64)
        self._last_slosh_wrench[0:3] = f_slosh_b
        self._last_slosh_wrench[3:6] = t_slosh_b
        return f_slosh_b, t_slosh_b

    def apply_forces(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        actual_thrust: np.ndarray,
        current_vel_world: np.ndarray | None = None,
        wave_wrench_body: np.ndarray | None = None,
        dt: float | None = None,
    ) -> None:
        """计算当前时刻 6-DOF 浮力回复、水动力阻尼、Munk 力矩、晃荡与风浪载荷，并注入 MuJoCo。"""
        if self.body_id < 0:
            self.sync_to_mujoco(model)

        step_dt = float(model.opt.timestep) if dt is None else float(dt)
        rot = data.xmat[self.body_id].reshape(3, 3)
        euler_rpy = rotmat_to_euler_zyx(rot)
        roll, pitch, _ = euler_rpy

        # 读取船体坐标系 6 维速度: v_b = [u, v, w], omega_b = [p, q, r]
        mujoco.mj_objectVelocity(
            model, data, mujoco.mjtObj.mjOBJ_BODY, self.body_id, self._vel6_buf, 1
        )
        omega_b = self._vel6_buf[0:3].copy()
        v_b = self._vel6_buf[3:6].copy()

        # 相对水流速度（计入定常无旋海流）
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

        # 2. Fossen 静水浮力与大倾角稳性回复（含吃水变化 equilibrium_z、FSE 折减后 G44/G55 及偏载静倾力矩）
        z_heave = float(data.xpos[self.body_id, 2] - self.params.equilibrium_z)
        f_buoy_world = np.array([0.0, 0.0, -self.g33 * z_heave], dtype=np.float64)
        f_buoy_b = rot.T @ f_buoy_world

        cos_rp = float(np.cos(roll) * np.cos(pitch))
        mg = self.m_rb * self.params.gravity
        # 偏载重心 (cg_x, cg_y) 引起的静倾力矩：r_g x F_g = (-m*g*cg_y, +m*g*cg_x, 0)
        t_buoy_b = np.array(
            [
                -self.g44 * np.sin(roll) - mg * self.params.cg_y * cos_rp,
                -self.g55 * np.sin(pitch) + mg * self.params.cg_x * cos_rp,
                0.0,
            ],
            dtype=np.float64,
        )

        # 3. 舱内湿垃圾/积水类自由液面动态晃荡反力与力矩
        f_slosh_b, t_slosh_b = self._step_cargo_sloshing(roll, pitch, step_dt)

        # 4. 外部 6-DOF 波浪载荷（一阶高频摇荡 + 二阶慢漂）
        if wave_wrench_body is not None:
            w6 = np.asarray(wave_wrench_body, dtype=np.float64)
            f_wave_b = w6[0:3]
            t_wave_b = w6[3:6]
        else:
            f_wave_b = np.zeros(3, dtype=np.float64)
            t_wave_b = np.zeros(3, dtype=np.float64)

        # 5. 平动精确动力学（各向异性附加质量 M_t = m_rb*I + M_A + 定常无旋海流精确科氏项）
        #    m_rb*(dv_b/dt + omega x v_b) + M_A*(dv_b/dt + omega x v_c) + omega x (M_A * v_r) = f_phys
        f_phys_b = f_damp_b + f_buoy_b + f_slosh_b + f_wave_b
        coriolis_total = (
            np.cross(omega_b, self.m_rb * v_b + self.m_added_trans * v_rel)
            + self.m_added_trans * np.cross(omega_b, vc_body)
        )
        acc_target_b = (f_phys_b - coriolis_total) / self.m_trans
        f_xfrc_b = self.m_mj * (acc_target_b + np.cross(omega_b, v_b))

        # 转换至世界坐标系并精确抵消 MuJoCo 标量重力 (0, 0, +m_mj * g)
        f_xfrc_world = rot @ f_xfrc_b + np.array([0.0, 0.0, self.m_mj * self.params.gravity])

        # 6. 转动三轴动力学：叠加水动力 Munk 不稳定力矩 tau_Munk = -v_r x (M_A_trans * v_r)
        #    （斜航/强横流下横荡与纵荡附加质量差引起真实偏转力矩；转动惯量已原生含附加惯量）
        t_munk_b = -np.cross(v_rel, self.m_added_trans * v_rel)
        t_xfrc_b = t_damp_b + t_buoy_b + t_slosh_b + t_wave_b + t_munk_b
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
            dt=dt,
        )
        mujoco.mj_step(model, data)
        return self.read_state(model, data)
