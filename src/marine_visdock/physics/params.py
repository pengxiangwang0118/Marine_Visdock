"""Otter USV 6-DOF 物理参数读取、派生水动力系数、自由液面稳性折减与域随机化采样。

全部基础水动力公式对齐 Thor I. Fossen (2021) Handbook of Marine Craft Hydrodynamics and
Motion Control (2nd Ed.) 与官方开源 PythonVehicleSimulator (vehicles/otter.py)；
同时针对水面垃圾清洁船收集舱内湿垃圾/积水特征，引入：
  - 随载重变化的真实吃水下沉量、综合重心高度 KG 与平动附加质量排水量缩放；
  - 船舶静力学类自由液面效应（Free Surface Effect, FSE）稳性高折减 Delta_GM_T / Delta_GM_L；
  - 等效二阶机械晃荡振子参数（配合 hydrodynamics.py 输出零双扣动态相位滞后晃荡力矩）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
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
    nominal_payload: float
    payload_mass: float
    cg_x: float
    cg_y: float
    cg_z_hull: float
    cargo_cg_z: float
    r44_ratio: float
    r55_ratio: float
    r66_ratio: float

    # 收集舱类自由液面（FSE）与湿垃圾等效晃荡参数
    sloshing_enabled: bool
    bin_length: float
    bin_width: float
    slosh_density_ratio: float
    fse_factor: float
    slosh_mass_ratio: float
    slosh_omega_y: float
    slosh_omega_x: float
    slosh_zeta: float
    slosh_max_disp_y: float
    slosh_max_disp_x: float

    # 附加质量空载基准比例
    x_udot_ratio: float
    y_vdot_ratio: float
    z_wdot_ratio: float
    k_pdot_ratio: float
    m_qdot_ratio: float
    n_rdot_ratio: float

    # 静水浮力与稳性阻尼比
    equilibrium_z_nominal: float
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
    nominal_time_constant: float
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

    # ---------- 派生刚体、重心与动态吃水 ----------

    @property
    def total_mass(self) -> float:
        """船体总刚体质量 m_total = m_hull + m_payload (kg)。"""
        return self.hull_dry_mass + self.payload_mass

    @property
    def cg_z(self) -> float:
        """全船综合重心高度 z_g (m，FLU 水线系)：空载 0.08 m，随垃圾装入小幅抬高。"""
        m_tot = max(self.total_mass, 1e-6)
        return float(
            (self.hull_dry_mass * self.cg_z_hull + self.payload_mass * self.cargo_cg_z) / m_tot
        )

    @property
    def displacement_volume(self) -> float:
        """静水排水体积 nabla = m_total / rho (m^3)。"""
        return float(self.total_mass / self.water_density)

    @property
    def draft(self) -> float:
        """当前载重对应的静水吃水 T (m)。"""
        denom = 2.0 * self.cb_pont * self.pontoon_waterline_beam * self.length
        return float(self.displacement_volume / denom)

    @property
    def nominal_draft_calc(self) -> float:
        """基准运行载重（hull_dry_mass + nominal_payload）对应的静水吃水 T_nom (m)。"""
        nabla_nom = (self.hull_dry_mass + self.nominal_payload) / self.water_density
        denom = 2.0 * self.cb_pont * self.pontoon_waterline_beam * self.length
        return float(nabla_nom / denom)

    @property
    def equilibrium_z(self) -> float:
        """当前载重在 MuJoCo 世界系中的静水平衡水线高度 z_eq (m)。

        基准 65 kg 工况精确平衡于 equilibrium_z_nominal (0.0 m)；
        空载（55 kg）略微上浮（+2.4 cm），满载（80 kg）真实吃水下沉（-3.7 cm）。
        """
        delta_draft = self.draft - self.nominal_draft_calc
        return float(self.equilibrium_z_nominal - delta_draft)

    @property
    def active_fse_factor(self) -> float:
        """实际生效的自由液面活跃系数（空舱或无晃荡时平滑衰减至 0）。"""
        if not self.sloshing_enabled or self.fse_factor <= 0.0:
            return 0.0
        # 载荷极少（< 2 kg）时不足以在全舱形成贯通液面，按载荷比例平滑过渡
        fill_scale = min(1.0, max(0.0, self.payload_mass / 5.0))
        return float(self.fse_factor * fill_scale)

    @property
    def slosh_mass(self) -> float:
        """参与动态滑移/晃荡的等效湿垃圾质量 m_s (kg)。"""
        if not self.sloshing_enabled or self.active_fse_factor <= 0.0:
            return 0.0
        return float(self.payload_mass * self.slosh_mass_ratio * min(1.0, self.fse_factor + 0.25))

    # ---------- 派生刚体惯量与排水量耦合附加质量 ----------

    @property
    def rigid_inertia_diag(self) -> np.ndarray:
        """船体刚体三轴主转动惯量 [I_xx, I_yy, I_zz] (kg*m^2)。"""
        r44 = self.r44_ratio * self.beam
        r55 = self.r55_ratio * self.length
        r66 = self.r66_ratio * self.length
        m = self.total_mass
        return np.array([m * r44**2, m * r55**2, m * r66**2], dtype=np.float64)

    @property
    def added_mass_trans(self) -> np.ndarray:
        """平动三轴附加质量 [-X_udot, -Y_vdot, -Z_wdot] (kg)，随吃水/排水量变化真实缩放。"""
        m0 = self.hull_dry_mass
        disp_ratio = self.total_mass / max(m0, 1e-6)
        # 横荡迎流面积近似正比于吃水 T ~ disp_ratio，纵荡与垂荡按排量 2/3 次方缩放
        scale_xz = disp_ratio ** (2.0 / 3.0)
        scale_y = disp_ratio
        return np.array(
            [
                self.x_udot_ratio * m0 * scale_xz,
                self.y_vdot_ratio * m0 * scale_y,
                self.z_wdot_ratio * m0 * scale_xz,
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

    # ---------- 派生 Fossen 静水浮力、自由液面折减与稳性回复刚度 (Chapter 4) ----------

    @property
    def stability_metrics(self) -> dict[str, float]:
        """返回完整船舶静力学关键指标（KB, BM_T, BM_L, KG, delta_GM_T, delta_GM_L, GM_T, GM_L）。"""
        L = self.length
        B_p = self.pontoon_waterline_beam
        Cw = self.cw_pont
        y_p = self.pontoon_y_offset

        aw_pont = Cw * L * B_p
        nabla = self.displacement_volume
        draft = self.draft

        # 双体浮筒横向与纵向水线面惯性矩（严格对齐 Fossen otter.py）
        i_t = (
            2.0 * (1.0 / 12.0) * L * (B_p**3) * (6.0 * (Cw**3) / ((1.0 + Cw) * (1.0 + 2.0 * Cw)))
            + 2.0 * aw_pont * (y_p**2)
        )
        i_l = 0.8 * 2.0 * (1.0 / 12.0) * B_p * (L**3)

        kb = (1.0 / 3.0) * (2.5 * draft - 0.5 * nabla / (L * B_p))
        bm_t = i_t / nabla
        bm_l = i_l / nabla
        kg = draft + self.cg_z

        gm_t_rigid = kb + bm_t - kg
        gm_l_rigid = kb + bm_l - kg

        # 湿垃圾收集舱类自由液面效应（Free Surface Effect）稳性高折减：
        #   Delta_GM_T = fse_eff * (rho_s / rho_w) * (l_c * b_c^3 / 12) / nabla
        #   Delta_GM_L = fse_eff * (rho_s / rho_w) * (b_c * l_c^3 / 12) / nabla
        fse_eff = self.active_fse_factor
        i_fse_t = (1.0 / 12.0) * self.bin_length * (self.bin_width**3)
        i_fse_l = (1.0 / 12.0) * self.bin_width * (self.bin_length**3)
        delta_gm_t = fse_eff * self.slosh_density_ratio * i_fse_t / nabla
        delta_gm_l = fse_eff * self.slosh_density_ratio * i_fse_l / nabla

        # 保证初稳性高满足安全下限，避免极端随机组合产生负稳性发散
        gm_t_eff = max(gm_t_rigid - delta_gm_t, 0.15)
        gm_l_eff = max(gm_l_rigid - delta_gm_l, 0.30)

        return {
            "aw_total": float(2.0 * aw_pont),
            "nabla": float(nabla),
            "draft": float(draft),
            "kb": float(kb),
            "bm_t": float(bm_t),
            "bm_l": float(bm_l),
            "kg": float(kg),
            "gm_t_rigid": float(gm_t_rigid),
            "gm_l_rigid": float(gm_l_rigid),
            "delta_gm_t": float(delta_gm_t),
            "delta_gm_l": float(delta_gm_l),
            "gm_t_eff": float(gm_t_eff),
            "gm_l_eff": float(gm_l_eff),
            "fse_gm_t_ratio": float(delta_gm_t / max(gm_t_rigid, 1e-6)),
        }

    @property
    def hydrostatic_stiffness(self) -> tuple[float, float, float]:
        """计算计入自由液面折减后的静水回复刚度 (G33 [N/m], G44 [N*m/rad], G55 [N*m/rad])。"""
        sm = self.stability_metrics
        rho = self.water_density
        g = self.gravity
        g33 = rho * g * sm["aw_total"]
        g44 = rho * g * sm["nabla"] * sm["gm_t_eff"]
        g55 = rho * g * sm["nabla"] * sm["gm_l_eff"]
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
        inv_lin = 1.0 / max(self.linear_damping_scale, 1e-6)
        d_pp = 2.0 * (d_lin[3] * inv_lin)
        d_qq = 2.0 * (d_lin[4] * inv_lin)
        d_rr = self.yaw_nonlinear_factor * (d_lin[5] * inv_lin)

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
        """导出供特权强化学习 Critic 使用的归一化物理与稳性偏移向量（8 维）。

        分量依次为：
          0: 总质量偏移 (m - 65) / 15
          1: 纵向重心偏移 cg_x / 0.10
          2: 横向偏载偏移 cg_y / 0.05
          3: 自由液面横向稳性折减比 (delta_GM_T / GM_T_rigid) / 0.15
          4: 线性水阻尼缩放偏移 (scale - 1)
          5: 二次水阻尼缩放偏移 (scale - 1)
          6: 推进器效率增益偏移 (gain - 1)
          7: 推进器时间常数缩放偏移 (tau / tau_nom - 1)
        """
        sm = self.stability_metrics
        tau_scale = self.time_constant / max(self.nominal_time_constant, 1e-4)
        return np.array(
            [
                (self.total_mass - (self.hull_dry_mass + self.nominal_payload)) / 15.0,
                self.cg_x / 0.10,
                self.cg_y / 0.05,
                sm["fse_gm_t_ratio"] / 0.15,
                self.linear_damping_scale - 1.0,
                self.quad_damping_scale - 1.0,
                self.thruster_gain - 1.0,
                tau_scale - 1.0,
            ],
            dtype=np.float32,
        )


def load_raw_physics_config(cfg_path: Path | None = None) -> dict[str, Any]:
    """加载 YAML 物理参数总账本原始字典。"""
    path = cfg_path or (CONFIGS_DIR / "otter_physics.yaml")
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _scale_range(nom: float, lo_hi: Sequence[float], alpha: float) -> tuple[float, float]:
    """将域随机化上下界以标称值为中心按比例 alpha ∈ [0, 1] 缩放为严格嵌套区间。"""
    lo, hi = float(lo_hi[0]), float(lo_hi[1])
    return (nom + alpha * (lo - nom), nom + alpha * (hi - nom))


def build_otter_params(
    cfg_path: Path | None = None,
    randomize: bool = False,
    rng: np.random.Generator | None = None,
    overrides: dict[str, Any] | None = None,
    dr_scale: float = 1.0,
) -> Otter6DOFParams:
    """从 YAML 构建基准或域随机化后的 Otter6DOFParams 实例。"""
    alpha = float(dr_scale)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"dr_scale must be within [0.0, 1.0], got {dr_scale}.")
    raw = load_raw_physics_config(cfg_path)
    sim = raw["simulation"]
    geo = raw["geometry"]
    mi = raw["mass_and_inertia"]
    cs = raw["cargo_sloshing"]
    am = raw["added_mass"]
    hs = raw["hydrostatics"]
    hy = raw["hydrodynamics"]
    th = raw["thrusters"]
    bf = raw["berth_and_fenders"]
    dr = raw["domain_randomization"]

    payload = float(mi["nominal_payload"])
    cg_x = float(mi["rg_x"])
    cg_y = float(mi["rg_y"])
    fse_factor = float(cs["nominal_fse_factor"])
    slosh_mass_ratio = float(cs["slosh_mass_ratio"])
    lin_scale = 1.0
    quad_scale = 1.0
    th_gain = 1.0
    tau_nom = float(th["time_constant"])
    tau_n = tau_nom

    if randomize:
        gen = rng if rng is not None else np.random.default_rng()
        payload = float(gen.uniform(*_scale_range(payload, dr["payload_mass_range_kg"], alpha)))
        fill = float(np.clip(payload / 25.0, 0.0, 1.0))
        cg_factor = 0.20 + 0.80 * fill
        cg_x = float(gen.uniform(*_scale_range(cg_x, dr["cg_x_shift_range_m"], alpha))) * cg_factor
        cg_y = float(gen.uniform(*_scale_range(cg_y, dr["cg_y_shift_range_m"], alpha))) * cg_factor
        fse_factor = float(gen.uniform(*_scale_range(fse_factor, dr["fse_factor_range"], alpha)))
        slosh_mass_ratio = float(
            gen.uniform(*_scale_range(slosh_mass_ratio, dr["slosh_mass_ratio_range"], alpha))
        )
        lin_scale = float(gen.uniform(*_scale_range(1.0, dr["linear_damping_scale"], alpha)))
        quad_scale = float(gen.uniform(*_scale_range(1.0, dr["quad_damping_scale"], alpha)))
        th_gain = float(gen.uniform(*_scale_range(1.0, dr["thruster_gain_scale"], alpha)))
        tau_n = tau_nom * float(gen.uniform(*_scale_range(1.0, dr["thruster_tau_scale"], alpha)))

    params = Otter6DOFParams(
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
        nominal_payload=float(mi["nominal_payload"]),
        payload_mass=payload,
        cg_x=cg_x,
        cg_y=cg_y,
        cg_z_hull=float(mi["cg_z_flu"]),
        cargo_cg_z=float(mi["cargo_cg_z_flu"]),
        r44_ratio=float(mi["r44_ratio"]),
        r55_ratio=float(mi["r55_ratio"]),
        r66_ratio=float(mi["r66_ratio"]),
        sloshing_enabled=bool(cs["enabled"]),
        bin_length=float(cs["bin_length"]),
        bin_width=float(cs["bin_width"]),
        slosh_density_ratio=float(cs["slosh_density_ratio"]),
        fse_factor=fse_factor,
        slosh_mass_ratio=slosh_mass_ratio,
        slosh_omega_y=float(cs["omega_y"]),
        slosh_omega_x=float(cs["omega_x"]),
        slosh_zeta=float(cs["zeta_slosh"]),
        slosh_max_disp_y=float(cs["max_disp_y"]),
        slosh_max_disp_x=float(cs["max_disp_x"]),
        x_udot_ratio=float(am["x_udot_ratio"]),
        y_vdot_ratio=float(am["y_vdot_ratio"]),
        z_wdot_ratio=float(am["z_wdot_ratio"]),
        k_pdot_ratio=float(am["k_pdot_ratio"]),
        m_qdot_ratio=float(am["m_qdot_ratio"]),
        n_rdot_ratio=float(am["n_rdot_ratio"]),
        equilibrium_z_nominal=float(hs["equilibrium_z"]),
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
        nominal_time_constant=tau_nom,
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

    if overrides:
        for k, v in overrides.items():
            if not hasattr(params, k):
                raise ValueError(f"Unknown Otter6DOFParams override key '{k}'.")
            setattr(params, k, v)
    return params
