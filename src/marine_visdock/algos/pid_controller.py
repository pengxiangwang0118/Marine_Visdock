"""传统船舶经典控制基线：两阶段阻尼积分视线制导 (Damped-ILOS) + 纵荡/艏向串级 PID 自主靠泊控制器。

设计原则（严格公平对照，杜绝“稻草人基线”）：
  1. 传感器输入与强化学习部署态 Actor 100% 对等：仅从环境返回的最新一帧带噪声 17 维
     船载常规观测（RTK-GNSS 位置、电子罗盘航向、IMU 速度/角速度）解码状态，绝不访问
     任何特权波浪力、海流速度或船体载重/阻尼真值；
  2. 理论依据：T. I. Fossen (2021) Chapter 12 (Integral Line-of-Sight Guidance) & Chapter 15
     (Cascade Speed/Heading PID + Dual-Thruster Control Allocation)，结合工程港口自主靠泊
     通用的“泊位口外待泊对中门（Staging Gate）→ 慢速直进精停（Final Approach & Hold）”两阶段架构；
  3. 关键工程环节：
     - 港池外阻尼 ILOS 归中：利用机载速度合成横向趋近率 y_dot = u*sin(psi) + v*cos(psi)
       消除进泊口前的横向超调；在船首尚未越过码头入口护角（x = -2.65 m）前完成对中与摆正；
     - 入口防撞安全退避：若在强横流/波浪下偏出入口安全走廊，主动低速倒车退回待泊门重新对正；
     - 通道内慢速直进与守位：纵荡位置-速度串级 PID（含抗流积分与过冲倒车制动）+ 艏向阻尼 PID，
       经 Otter 双桨正/倒车非对称推力精确逆映射分配至 [-1, 1]^2。
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _wrap_angle_rad(angle: float) -> float:
    """将弧度角折叠至 (-pi, pi]。"""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass
class LOSPIDConfig:
    """两阶段阻尼 ILOS + 串级 PID 自主靠泊控制器参数（按标称 Otter USV 6-DOF 动力学整定）。"""

    dt: float = 0.05  # 控制周期 20 Hz
    # 标称 Otter 推进器力臂与正/倒车最大推力（与 configs/otter_physics.yaml 一致）
    lever_arm: float = 0.395
    max_forward_thrust: float = 119.68
    max_reverse_thrust: float = 66.71
    # 常规传感器噪声低通滤波系数（一阶 EMA，抑制 RTK/IMU 测量噪声引起的微分抖动）
    meas_alpha_pos: float = 0.55
    meas_alpha_vel: float = 0.45

    # 两阶段入坞走廊与待泊对中门几何（船长 2.0 m，入口护角在 x = -1.58 m -> 船中需在 x <= -2.65 m 完成对中）
    staging_x: float = -3.25           # 泊位口外待泊对中门 X 坐标 (m)
    mouth_entry_x: float = -2.62       # 船首即将跨入泊位口前的对中检查线 (m)
    gate_y_tol: float = 0.36           # 允许直进泊位的横向对中容差 (m)
    gate_yaw_tol_deg: float = 15.0     # 允许直进泊位的航向对准容差 (deg)
    slip_safe_y: float = 0.65          # 泊位通道内横向安全半宽 (m)

    # 阻尼 ILOS 制导参数
    lookahead_far: float = 2.05        # 远距中轴线前视距离 Delta (m)
    lookahead_near: float = 1.48       # 近待泊门前视距离 Delta (m)
    ky_dot_outer: float = 1.50         # 港池外横向速度前馈阻尼时间常数 (s)，消除过中线超调
    ilos_sigma_y: float = 0.16         # 横向积分系数（仅在稳态小偏距下启用，抗定常横流无过冲）
    ilos_int_limit: float = 1.8        # 横向积分饱和上限 (m·s)
    inside_yaw_k_y: float = 0.38       # 通道内横向纠偏增益 (rad/m)
    inside_yaw_k_ydot: float = 0.48    # 通道内横向速度阻尼增益 (rad/(m/s))
    inside_max_crab_deg: float = 12.5  # 通道内最大允许纠偏偏角（防止船尾扫撞侧护舷）

    # 纵荡速度规划与串级 PID
    u_cruise_max: float = 1.05         # 港池外最大巡航靠近速度 (m/s)
    u_entry_max: float = 0.74          # 通道内最大安全进泊速度 (m/s)
    u_rev_max: float = 0.48            # 倒车制动/安全退避最大倒速 (m/s)
    kp_x: float = 0.64                 # 纵向位置外环比例增益 (1/s)
    ki_x: float = 0.09                 # 近泊位纵向抗流积分增益 (1/s^2)
    x_int_limit: float = 1.8           # 纵向位置积分饱和上限 (m·s)
    kp_u: float = 150.0                # 纵速内环比例增益 (N/(m/s))
    ki_u: float = 22.0                 # 纵速内环积分增益 (N/m)
    u_int_limit: float = 1.6           # 纵速积分饱和上限
    surge_ff_drag: float = 77.5        # 标称线性水阻前馈系数 |X_u| (N·s/m)

    # 艏向 PID 控制器
    kp_psi: float = 60.0               # 航向比例增益 (N·m/rad)
    kd_psi: float = 39.0               # 艏摇角速度阻尼增益 (N·m·s/rad)
    ki_psi: float = 5.0                # 航向积分增益 (N·m/(rad·s))
    psi_int_limit: float = 0.85        # 航向积分饱和上限 (rad·s)

    # 推力分配与动作变化率限幅
    max_tau_u: float = 220.0           # 纵荡合力限幅 (N)
    max_tau_r: float = 74.0            # 艏摇力矩限幅 (N·m)
    max_action_delta: float = 0.42     # 单控制步最大归一化动作变化量


class ClassicLOSPIDController:
    """传统双桨欠驱动无人船两阶段阻尼 ILOS + 串级 PID 靠泊控制器（零特权、纯常规传感观测）。"""

    def __init__(self, cfg: LOSPIDConfig | None = None, single_obs_dim: int = 17) -> None:
        self.cfg = cfg or LOSPIDConfig()
        self.single_obs_dim = int(single_obs_dim)
        self.reset()

    def reset(self) -> None:
        """回合开始前清空所有状态机、积分器与低通滤波状态。"""
        self._initialized = False
        self._x_f = 0.0
        self._y_f = 0.0
        self._yaw_f = 0.0
        self._u_f = 0.0
        self._v_f = 0.0
        self._r_f = 0.0

        self._committed_entry = False
        self._y_int = 0.0
        self._x_int = 0.0
        self._u_int = 0.0
        self._psi_int = 0.0
        self._prev_action = np.zeros(2, dtype=np.float64)

    def _decode_latest_obs(self, obs: np.ndarray) -> tuple[float, float, float, float, float, float]:
        """从环境常规观测（支持单帧或历史堆叠）末尾提取最新传感器测量值。"""
        arr = np.asarray(obs, dtype=np.float64).ravel()
        if arr.size < self.single_obs_dim:
            raise ValueError(f"Expected obs size >= {self.single_obs_dim}, got {arr.size}")
        frame = arr[-self.single_obs_dim :]
        x = 10.0 * float(frame[0])
        y = 10.0 * float(frame[1])
        cos_yaw = float(frame[4])
        sin_yaw = float(frame[5])
        yaw = float(np.arctan2(sin_yaw, cos_yaw))
        u = 3.0 * float(frame[9])
        v = 2.0 * float(frame[10])
        r = 1.5 * float(frame[14])
        return x, y, yaw, u, v, r

    def _update_filter(
        self, x: float, y: float, yaw: float, u: float, v: float, r: float
    ) -> tuple[float, float, float, float, float, float]:
        """一阶指数平滑滤除常规 RTK/IMU 高斯高频噪声（正确处理航向跨 ±pi 折叠）。"""
        if not self._initialized:
            self._x_f, self._y_f, self._yaw_f = x, y, yaw
            self._u_f, self._v_f, self._r_f = u, v, r
            self._initialized = True
        else:
            ap = self.cfg.meas_alpha_pos
            av = self.cfg.meas_alpha_vel
            self._x_f = ap * x + (1.0 - ap) * self._x_f
            self._y_f = ap * y + (1.0 - ap) * self._y_f
            dyaw = _wrap_angle_rad(yaw - self._yaw_f)
            self._yaw_f = _wrap_angle_rad(self._yaw_f + ap * dyaw)
            self._u_f = av * u + (1.0 - av) * self._u_f
            self._v_f = av * v + (1.0 - av) * self._v_f
            self._r_f = av * r + (1.0 - av) * self._r_f
        return self._x_f, self._y_f, self._yaw_f, self._u_f, self._v_f, self._r_f

    def _allocate_thrusters(self, tau_u: float, tau_r: float) -> np.ndarray:
        """将期望纵荡合力与艏摇力矩按 Otter 正/倒车非对称推力特性逆映射至 [-1, 1]^2。"""
        cfg = self.cfg
        tau_u = float(np.clip(tau_u, -cfg.max_tau_u, cfg.max_tau_u))
        tau_r = float(np.clip(tau_r, -cfg.max_tau_r, cfg.max_tau_r))

        # Otter FLU 符号约定: tau_u = T_L + T_R, tau_r = (T_R - T_L) * lever_arm
        diff = 0.5 * (tau_r / cfg.lever_arm)
        t_left = 0.5 * tau_u - diff
        t_right = 0.5 * tau_u + diff

        fwd = cfg.max_forward_thrust
        rev = cfg.max_reverse_thrust
        t_left = float(np.clip(t_left, -rev, fwd))
        t_right = float(np.clip(t_right, -rev, fwd))

        a_left = t_left / fwd if t_left >= 0.0 else t_left / rev
        a_right = t_right / fwd if t_right >= 0.0 else t_right / rev
        act = np.clip(np.array([a_left, a_right], dtype=np.float64), -1.0, 1.0)

        delta = np.clip(act - self._prev_action, -cfg.max_action_delta, cfg.max_action_delta)
        act = np.clip(self._prev_action + delta, -1.0, 1.0)
        self._prev_action = act.copy()
        return act

    def act(self, obs: np.ndarray) -> np.ndarray:
        """根据当前常规传感器观测输出归一化双桨推力指令 [a_left, a_right] in [-1, 1]^2。"""
        cfg = self.cfg
        x_raw, y_raw, yaw_raw, u_raw, v_raw, r_raw = self._decode_latest_obs(obs)
        x, y, yaw, u, v, r = self._update_filter(
            x_raw, y_raw, yaw_raw, u_raw, v_raw, r_raw
        )

        # 世界坐标系下的横向速度与纵向速度（纯由常规传感器 u, v, yaw 合成）
        y_dot = u * float(np.sin(yaw)) + v * float(np.cos(yaw))
        yaw_tol = np.deg2rad(cfg.gate_yaw_tol_deg)

        # 模式切换（带滞回防抖）：
        #   - 只有当船体已经在对中走廊内（|y| <= gate_y_tol 且 |yaw| <= gate_yaw_tol）或已平稳入坞时才切入终段直进；
        #   - 若在泊位口附近被浪拍偏超出安全走廊，则退出终段模式并先安全退回待泊门重新对正。
        if not self._committed_entry:
            if (x >= -4.2 and abs(y) <= cfg.gate_y_tol and abs(yaw) <= yaw_tol) or (
                x >= -2.1 and abs(y) <= 0.45 and abs(yaw) <= np.deg2rad(20.0)
            ):
                self._committed_entry = True
        else:
            if (x < -1.8 and abs(y) > 0.55) or (x < -2.3 and abs(yaw) > np.deg2rad(28.0)):
                self._committed_entry = False

        # 紧急防撞退避：仅当确实压到码头入口护角前方且横向偏离时（0.45 < |y| < 2.25），直倒退回安全水域
        danger_mouth = (
            (not self._committed_entry)
            and (x > cfg.mouth_entry_x)
            and (0.45 < abs(y) < 2.25)
        )

        if danger_mouth:
            # 保持船头大致朝 +X，果断沿 -X 倒车撤离入口护角危险区
            psi_des = 0.0
            psi_err = _wrap_angle_rad(psi_des - yaw)
            u_des = -cfg.u_rev_max
            self._x_int *= 0.90
        elif not self._committed_entry:
            # 阶段 1：港池外待泊对中门（Staging Gate）导引 —— 先无超调归中至 (staging_x, 0)，再摆正船头至 0°
            dx_gate = cfg.staging_x - x
            dy_gate = 0.0 - y
            dist_gate = float(np.hypot(dx_gate, dy_gate))

            if abs(y) <= 0.45 and abs(dx_gate) <= 1.25:
                # 已抵达待泊门中轴附近：就地缓速摆正船头对准 +X，准备直进泊位
                psi_des = float(
                    np.clip(-(0.45 * y + 0.55 * y_dot), -np.deg2rad(24.0), np.deg2rad(24.0))
                )
                psi_err = _wrap_angle_rad(psi_des - yaw)
                if x > cfg.mouth_entry_x - 0.15 and abs(yaw) > yaw_tol:
                    u_des = -0.15
                else:
                    u_des = float(np.clip(0.42 * (cfg.mouth_entry_x - x) + 0.08, -0.20, 0.45)) * max(
                        0.0, float(np.cos(psi_err))
                    ) ** 2
            elif x < cfg.staging_x - 0.55:
                # 距离待泊门较远：阻尼 ILOS 沿中轴线平滑归中（含 y_dot 前馈阻尼，仅在稳态小偏距启用积分防过冲）
                progress_w = float(np.clip((cfg.staging_x - x) / 4.0, 0.0, 1.0))
                delta = cfg.lookahead_near + (cfg.lookahead_far - cfg.lookahead_near) * progress_w
                if abs(y) < 0.70 and abs(y_dot) < 0.22:
                    self._y_int = float(
                        np.clip(self._y_int + y * cfg.dt, -cfg.ilos_int_limit, cfg.ilos_int_limit)
                    )
                y_eff = y + cfg.ky_dot_outer * y_dot + cfg.ilos_sigma_y * self._y_int
                psi_des = float(-np.arctan2(y_eff, delta))
                psi_err = _wrap_angle_rad(psi_des - yaw)

                u_raw_des = float(np.clip(0.62 * dist_gate + 0.22, 0.24, cfg.u_cruise_max))
                u_des = u_raw_des * (max(0.0, float(np.cos(psi_err))) ** 2)
            else:
                # X 已在待泊门附近 [-3.8, -2.62]，但横向仍偏大：转向瞄准后方安全对中点 (-3.55, 0)
                aim_x = cfg.staging_x - 0.30
                psi_des = float(np.arctan2(-y - 0.80 * y_dot, aim_x - x))
                psi_err = _wrap_angle_rad(psi_des - yaw)
                u_raw_des = float(np.clip(0.54 * dist_gate, 0.14, 0.72))
                u_des = u_raw_des * (max(0.0, float(np.cos(psi_err))) ** 2)
                if x > cfg.mouth_entry_x - 0.10 and np.cos(yaw) > 0.2:
                    u_des = min(u_des, 0.0)
        else:
            # 阶段 2：已对准泊位中轴线 -> 慢速直进 + 纵向平滑制动 + 泊位精停守位
            if abs(y) < 0.60 and abs(y_dot) < 0.30:
                self._y_int = float(
                    np.clip(self._y_int + 0.85 * y * cfg.dt, -cfg.ilos_int_limit, cfg.ilos_int_limit)
                )

            in_depth = float(np.clip((x - (-2.60)) / 2.60, 0.0, 1.0))
            max_crab = np.deg2rad(cfg.inside_max_crab_deg * (1.0 - 0.40 * in_depth))
            psi_des = float(
                np.clip(
                    -(cfg.inside_yaw_k_y * y + cfg.inside_yaw_k_ydot * y_dot + 0.12 * self._y_int),
                    -max_crab,
                    max_crab,
                )
            )
            psi_err = _wrap_angle_rad(psi_des - yaw)

            e_x = 0.0 - x
            if abs(e_x) < 1.4:
                self._x_int = float(
                    np.clip(self._x_int + e_x * cfg.dt, -cfg.x_int_limit, cfg.x_int_limit)
                )
            else:
                self._x_int *= 0.96

            u_des = float(
                np.clip(cfg.kp_x * e_x + cfg.ki_x * self._x_int, -cfg.u_rev_max, cfg.u_entry_max)
            )
            if u_des > 0.0 and abs(psi_err) > np.deg2rad(15.0):
                u_des *= max(0.15, float(np.cos(psi_err)) ** 2)

        # 内环纵速 PID + 标称线性水阻前馈
        e_u = u_des - u
        self._u_int = float(np.clip(self._u_int + e_u * cfg.dt, -cfg.u_int_limit, cfg.u_int_limit))
        tau_u = cfg.surge_ff_drag * u_des + cfg.kp_u * e_u + cfg.ki_u * self._u_int

        # 艏向 PID（带角速度阻尼与抗饱和积分）
        if abs(psi_err) < np.deg2rad(30.0):
            self._psi_int = float(
                np.clip(self._psi_int + psi_err * cfg.dt, -cfg.psi_int_limit, cfg.psi_int_limit)
            )
        else:
            self._psi_int *= 0.94
        tau_r = cfg.kp_psi * psi_err + cfg.ki_psi * self._psi_int - cfg.kd_psi * r

        return self._allocate_thrusters(tau_u, tau_r)

    def act_deterministic(self, obs: np.ndarray, device: str = "cpu") -> np.ndarray:
        """与 StandaloneActor 统一的推理签名，便于评测管线多态调用。"""
        del device
        return self.act(obs).astype(np.float32)
