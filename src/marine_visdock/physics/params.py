"""Otter USV 6-DOF 物理参数读取、派生水动力系数计算与域随机化采样。

全部公式对齐 Thor I. Fossen (2021) Handbook of Marine Craft Hydrodynamics and
Motion Control (2nd Ed.) 与官方开源 PythonVehicleSimulator (vehicles/otter.py)。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import yaml

from marine_visdock import CONFIGS_DIR


@dataclass
class Otter6DOFParams:
    """单回合生效的 6-DOF Otter USV 完整物理与水动力参数集合（支持域随机化）。"""

    # 基础仿真与流体常数
    timestep: float
    control_substeps: int
    gravity: float
    water_density: float

    # 主尺度与浮筒几何
    length: float
    beam: float
    pontoon_waterline_beam: float
    pontoon_y_offset: float
    cw_pont: float
    cb_pont: float

    # 刚体质量与重心（空载干重 + 当前载荷）
    hull_dry_mass: float
    payload_mass: float
    cg_x: float
    cg_z: float
    r44_ratio: float
    r55_ratio: float
    r66_ratio: float

    # 附加质量比例
    x_udot_ratio: float
    y_vdot_ratio: float
    z_wdot_ratio: float
    k_pdot_ratio: float
    m_qdot_ratio: float
    n_rdot_ratio: float

    # 静水浮力与稳性阻尼比
    equilibrium_z: float
    zeta_heave: float
    zeta_roll: float
    zeta_pitch: float

    # 水平面水动力阻尼参数
    u_max_mps: float
    bollard_fwd_kgf: float
    t_sway: float
    t_yaw: float
    quad_surge_drag: float
    quad_sway_drag: float
    quad_heave_drag: float
    yaw_nonlinear_factor: float

    # 推进器参数
    lever_arm: float
    time_constant: float
    max_forward_thrust: float
    max_reverse_thrust: float
    thruster_gain: float = 1.0

    # 域随机化倍率（默认 1.0 表示基准无扰动）
    linear_damping_scale: float = 1.0
    quad_damping_scale: float = 1.0

    # 安全与护舷阈值
    safe_contact_force_n: float = 150.0
    crash_contact_force_n: float = 400.0
    max_safe_tilt_deg: float = 35.0

    # ---------- 派生刚体与总有效惯量 ----------

    @property
    def total_mass(self) -> float:
        """船体总刚体质量 m_total = m_hull + m_payload (kg)。"""
        return self.hull_dry_mass + self.payload_mass

    @property
    def rigid_inertia_diag(self) -> np.ndarray:
        """船体刚体三轴主转动惯量 [I_xx, I_yy, I_zz] (kg*m^2)。"""
        r44 = self.r44_ratio * self.beam
        r55 = self.r55_ratio * self.length
        r66 = self.r66_ratio * self.length
        # 载荷同样分布在船体中后舱内，按总质量比例增大主转动惯量
        m = self.total_mass
        return np.array([m * r44**2, m * r55**2, m * r66**2], dtype=np.float64)

    @property
    def added_mass_trans(self) -> np.ndarray:
        """平动三轴附加质量 [-X_udot, -Y_vdot, -Z_wdot] (kg)。"""
        m0 = self.hull_dry_mass
        return np.array(
            [
                self.x_udot_ratio * m0,
                self.y_vdot_ratio * m0,
                self.z_wdot_ratio * m0,
            ],
            dtype=np.float64,
        )

    @property
    def added_mass_rot(self) -> np.ndarray:
        """转动三轴附加惯量 [-K_pdot, -M_qdot, -N_rdot] (kg*m^2)。"""
        i_rb = self.rigid_inertia_diag
        return np.array(
            [
                self.k_pdot_ratio * i_rb[0],
                self.m_qdot_ratio * i_rb[1],
                self.n_rdot_ratio * i_rb[2],
            ],
            dtype=np.float64,
        )

    @property
    def eff_mass_trans(self) -> np.ndarray:
        """总有效平动质量 [m11, m22, m33] = m_total + M_A_trans (kg)。"""
        return self.total_mass + self.added_mass_trans

    @property
    def eff_inertia_rot(self) -> np.ndarray:
        """总有效转动惯量 [I44, I55, I66] = I_rb + M_A_rot (kg*m^2)。"""
        return self.rigid_inertia_diag + self.added_mass_rot

    # ---------- 派生 Fossen 静水浮力与稳性回复刚度 (Chapter 4) ----------

    @property
    def hydrostatic_stiffness(self) -> tuple[float, float, float]:
        """计算静水垂荡/横摇/纵摇回复刚度 (G33 [N/m], G44 [N*m/rad], G55 [N*m/rad])。"""
        rho = self.water_density
        g = self.gravity
        L = self.length
        B_p = self.pontoon_waterline_beam
        Cw = self.cw_pont
        Cb = self.cb_pont
        y_p = self.pontoon_y_offset

        # 单浮筒与双浮筒水线面积
        aw_pont = Cw * L * B_p
        nabla = self.total_mass / rho  # 排水体积 (m^3)
        draft = nabla / (2.0 * Cb * B_p * L)

        # 横向与纵向水线面惯性矩（严格对齐 Fossen otter.py）
        i_t = (
            2.0 * (1.0 / 12.0) * L * (B_p**3) * (6.0 * (Cw**3) / ((1.0 + Cw) * (1.0 + 2.0 * Cw)))
            + 2.0 * aw_pont * (y_p**2)
        )
        i_l = 0.8 * 2.0 * (1.0 / 12.0) * B_p * (L**3)

        kb = (1.0 / 3.0) * (2.5 * draft - 0.5 * nabla / (L * B_p))
        bm_t = i_t / nabla
        bm_l = i_l / nabla
        kg = draft + self.cg_z  # 重心距基线高度 (m)

        # 保证初稳性高 GM > 0.15 m，避免极端随机化出现负稳性
        gm_t = max(kb + bm_t - kg, 0.15)
        gm_l = max(kb + bm_l - kg, 0.30)

        g33 = rho * g * (2.0 * aw_pont)
        g44 = rho * g * nabla * gm_t
        g55 = rho * g * nabla * gm_l
        return float(g33), float(g44), float(g55)

    # ---------- 派生 6-DOF 线性与二次水动力阻尼 ----------

    @property
    def linear_damping_6dof(self) -> np.ndarray:
        """6-DOF 正值线性阻尼系数 [d_u, d_v, d_w, d_p, d_q, d_r]。"""
        m11, m22, m33 = self.eff_mass_trans
        i44, i55, i66 = self.eff_inertia_rot
        g33, g44, g55 = self.hydrostatic_stiffness

        w3 = float(np.sqrt(g33 / m33))
        w4 = float(np.sqrt(g44 / i44))
        w5 = float(np.sqrt(g55 / i55))

        d_u = (self.bollard_fwd_kgf * self.gravity) / self.u_max_mps
        d_v = m22 / self.t_sway
        d_w = 2.0 * self.zeta_heave * w3 * m33
        d_p = 2.0 * self.zeta_roll * w4 * i44
        d_q = 2.0 * self.zeta_pitch * w5 * i55
        d_r = i66 / self.t_yaw

        base = np.array([d_u, d_v, d_w, d_p, d_q, d_r], dtype=np.float64)
        return base * self.linear_damping_scale

    @property
    def quad_damping_6dof(self) -> np.ndarray:
        """6-DOF 正值二次非线性阻尼系数 [d_uu, d_vv, d_ww, d_pp, d_qq, d_rr]。"""
        d_lin = self.linear_damping_6dof
        d_pp = 2.0 * d_lin[3]
        d_qq = 2.0 * d_lin[4]
        d_rr = self.yaw_nonlinear_factor * (d_lin[5] / max(self.linear_damping_scale, 1e-6))

        base = np.array(
            [
                self.quad_surge_drag,
                self.quad_sway_drag,
                self.quad_heave_drag,
                d_pp,
                d_qq,
                d_rr,
            ],
            dtype=np.float64,
        )
        return base * self.quad_damping_scale

    def privileged_vector(self) -> np.ndarray:
        """导出供特权强化学习 Critic 使用的归一化物理偏移向量（5 维）。"""
        return np.array(
            [
                (self.total_mass - 65.0) / 15.0,
                self.cg_x / 0.10,
                self.linear_damping_scale - 1.0,
                self.quad_damping_scale - 1.0,
                self.thruster_gain - 1.0,
            ],
            dtype=np.float32,
        )


def load_raw_physics_config(cfg_path: Path | None = None) -> dict[str, Any]:
    """加载 YAML 物理参数总账本原始字典。"""
    path = cfg_path or (CONFIGS_DIR / "otter_physics.yaml")
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_otter_params(
    cfg_path: Path | None = None,
    randomize: bool = False,
    rng: np.random.Generator | None = None,
) -> Otter6DOFParams:
    """从 YAML 构建基准或域随机化后的 Otter6DOFParams 实例。"""
    raw = load_raw_physics_config(cfg_path)
    sim = raw["simulation"]
    geo = raw["geometry"]
    mi = raw["mass_and_inertia"]
    am = raw["added_mass"]
    hs = raw["hydrostatics"]
    hy = raw["hydrodynamics"]
    th = raw["thrusters"]
    bf = raw["berth_and_fenders"]
    dr = raw["domain_randomization"]

    payload = float(mi["nominal_payload"])
    cg_x = float(mi["rg_x"])
    lin_scale = 1.0
    quad_scale = 1.0
    th_gain = 1.0
    tau_n = float(th["time_constant"])

    if randomize:
        gen = rng if rng is not None else np.random.default_rng()
        payload = float(gen.uniform(*dr["payload_mass_range_kg"]))
        cg_x = float(gen.uniform(*dr["cg_x_shift_range_m"]))
        lin_scale = float(gen.uniform(*dr["linear_damping_scale"]))
        quad_scale = float(gen.uniform(*dr["quad_damping_scale"]))
        th_gain = float(gen.uniform(*dr["thruster_gain_scale"]))
        tau_n *= float(gen.uniform(*dr["thruster_tau_scale"]))

    return Otter6DOFParams(
        timestep=float(sim["timestep"]),
        control_substeps=int(sim["control_substeps"]),
        gravity=float(sim["gravity"]),
        water_density=float(sim["water_density"]),
        length=float(geo["length"]),
        beam=float(geo["beam"]),
        pontoon_waterline_beam=float(geo["pontoon_waterline_beam"]),
        pontoon_y_offset=float(geo["pontoon_y_offset"]),
        cw_pont=float(geo["cw_pont"]),
        cb_pont=float(geo["cb_pont"]),
        hull_dry_mass=float(mi["hull_dry_mass"]),
        payload_mass=payload,
        cg_x=cg_x,
        cg_z=float(mi["cg_z_flu"]),
        r44_ratio=float(mi["r44_ratio"]),
        r55_ratio=float(mi["r55_ratio"]),
        r66_ratio=float(mi["r66_ratio"]),
        x_udot_ratio=float(am["x_udot_ratio"]),
        y_vdot_ratio=float(am["y_vdot_ratio"]),
        z_wdot_ratio=float(am["z_wdot_ratio"]),
        k_pdot_ratio=float(am["k_pdot_ratio"]),
        m_qdot_ratio=float(am["m_qdot_ratio"]),
        n_rdot_ratio=float(am["n_rdot_ratio"]),
        equilibrium_z=float(hs["equilibrium_z"]),
        zeta_heave=float(hs["zeta_heave"]),
        zeta_roll=float(hs["zeta_roll"]),
        zeta_pitch=float(hs["zeta_pitch"]),
        u_max_mps=float(hy["u_max_mps"]),
        bollard_fwd_kgf=float(hy["bollard_fwd_kgf"]),
        t_sway=float(hy["t_sway"]),
        t_yaw=float(hy["t_yaw"]),
        quad_surge_drag=float(hy["quad_surge_drag"]),
        quad_sway_drag=float(hy["quad_sway_drag"]),
        quad_heave_drag=float(hy["quad_heave_drag"]),
        yaw_nonlinear_factor=float(hy["yaw_nonlinear_factor"]),
        lever_arm=float(th["lever_arm"]),
        time_constant=tau_n,
        max_forward_thrust=float(th["max_forward_thrust"]),
        max_reverse_thrust=float(th["max_reverse_thrust"]),
        thruster_gain=th_gain,
        linear_damping_scale=lin_scale,
        quad_damping_scale=quad_scale,
        safe_contact_force_n=float(bf["safe_contact_force_n"]),
        crash_contact_force_n=float(bf["crash_contact_force_n"]),
        max_safe_tilt_deg=float(bf["max_safe_tilt_deg"]),
    )
