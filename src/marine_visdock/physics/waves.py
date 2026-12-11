"""6-DOF 随机波浪（JONSWAP 谱一阶高频摇荡 + 二阶波群慢漂）与定常海流扰动引擎。

物理建模参考：
  - T. I. Fossen (2021), Handbook of Marine Craft Hydrodynamics and Motion Control (2nd Ed.),
    Chapter 10 (Environmental Forces and Moments).
  - DNV-RP-C205 Environmental Conditions and Environmental Loads (JONSWAP Spectrum).

核心特性：
  1. 严格按 2.0 m 级双体清洁船尺度建模：直接利用左右浮筒实时世界坐标波面高差驱动横摇，
     利用船长积分滤波函数 j1(k_x L / 2) 驱动纵摇与斜浪一阶艏摇，原生满足遭遇频率公式
     omega_e = omega - (omega^2 * U / g) * cos(chi)；
  2. 利用复解析包络 |eta_c(t)|^2 合成真实波群起伏的二阶慢漂力/力矩（Newman 近似）；
  3. 同步暴露向量化时空波面高程查询接口 `surface_elevation(x, y, t)`，后续模块五可直接驱动
     与物理受力完全同步的 3D 动态波浪海面网格渲染。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import yaml

from marine_visdock import CONFIGS_DIR
from marine_visdock.physics.hydrodynamics import USVState6DOF
from marine_visdock.physics.params import Otter6DOFParams


def load_sea_states_config(cfg_path: Path | None = None) -> dict[str, Any]:
    """加载分层海况与波浪谱配置文件。"""
    path = cfg_path or (CONFIGS_DIR / "sea_states.yaml")
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _spherical_bessel_j1_norm(alpha: np.ndarray) -> np.ndarray:
    """计算 3*(sin(a) - a*cos(a)) / a^3（a -> 0 时精确收敛于 1.0），用于船长力矩积分滤波。"""
    a = np.asarray(alpha, dtype=np.float64)
    out = np.empty_like(a)
    small = np.abs(a) < 1e-3
    a_s = a[small]
    out[small] = 1.0 - (a_s * a_s) / 10.0 + (a_s**4) / 280.0
    a_l = a[~small]
    out[~small] = 3.0 * (np.sin(a_l) - a_l * np.cos(a_l)) / (a_l**3)
    return out


@dataclass
class SeaStateSample:
    """单回合采样得到的海况宏观统计参数（用于日志记录、评测与论文出图）。"""

    name: str
    hs_m: float
    tp_s: float
    wave_dir_rad: float
    current_speed_mps: float
    current_dir_rad: float

    @property
    def current_vel_world(self) -> np.ndarray:
        """世界坐标系定常海流三维速度 [v_cx, v_cy, 0] (m/s)。"""
        return np.array(
            [
                self.current_speed_mps * np.cos(self.current_dir_rad),
                self.current_speed_mps * np.sin(self.current_dir_rad),
                0.0,
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sea_state": self.name,
            "hs_m": float(self.hs_m),
            "tp_s": float(self.tp_s),
            "wave_dir_deg": float(np.rad2deg(self.wave_dir_rad)),
            "current_speed_mps": float(self.current_speed_mps),
            "current_dir_deg": float(np.rad2deg(self.current_dir_rad)),
        }


class WaveCurrentField:
    """单回合确定性的 6-DOF 随机方向波浪场与定常海流场实例。

    实现 `DisturbanceFn` 回调接口：
        current_vel_world_3d, wave_wrench_body_6d = field(sim_time_s, state, params)
    """

    def __init__(
        self,
        sample: SeaStateSample,
        model_cfg: dict[str, Any],
        rng: np.random.Generator | None = None,
        gravity: float = 9.81,
    ) -> None:
        self.sample = sample
        self.model_cfg = dict(model_cfg)
        self.gravity = float(gravity)
        self.current_vel_world = sample.current_vel_world

        self.drift_cx = float(model_cfg.get("drift_cx", 0.10))
        self.drift_cy = float(model_cfg.get("drift_cy", 0.16))
        self.drift_cn = float(model_cfg.get("drift_cn", 0.02))
        self.diff_rp = float(model_cfg.get("diffraction_roll_pitch", 0.92))
        self.yaw_1st_gain = float(model_cfg.get("yaw_first_order_gain", 0.60))
        self.env_cap_ratio = float(model_cfg.get("drift_env_cap_ratio", 4.5))

        gen = rng if rng is not None else np.random.default_rng()
        self._build_jonswap_components(gen)

    def _build_jonswap_components(self, rng: np.random.Generator) -> None:
        """按标准 JONSWAP 频谱生成能量精确归一化的多分量随机方向波组。"""
        hs = float(self.sample.hs_m)
        tp = max(float(self.sample.tp_s), 0.5)
        n_comp = int(self.model_cfg.get("num_components", 18))

        if hs <= 1e-6 or n_comp <= 0:
            self.active = False
            self.amplitudes = np.zeros(0, dtype=np.float64)
            self.omegas = np.zeros(0, dtype=np.float64)
            self.wavenumbers = np.zeros(0, dtype=np.float64)
            self.dirs = np.zeros(0, dtype=np.float64)
            self.cos_dirs = np.zeros(0, dtype=np.float64)
            self.sin_dirs = np.zeros(0, dtype=np.float64)
            self.phases = np.zeros(0, dtype=np.float64)
            self.mean_env_sq = 0.0
            return

        self.active = True
        gamma = float(self.model_cfg.get("jonswap_gamma", 3.3))
        w_p = 2.0 * np.pi / tp
        w_min = float(self.model_cfg.get("omega_min_ratio", 0.55)) * w_p
        w_max = float(self.model_cfg.get("omega_max_ratio", 2.60)) * w_p

        # 构造带轻微随机抖动的不等间隔频率网格，消除等间隔叠加产生的人工时间周期性
        edges = np.linspace(w_min, w_max, n_comp + 1)
        d_omega = np.diff(edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        jitter = rng.uniform(-0.35, 0.35, size=n_comp) * d_omega
        omegas = np.clip(centers + jitter, w_min * 0.95, w_max * 1.05)

        # 标准 JONSWAP 谱密度 S(omega)
        sigma = np.where(omegas <= w_p, 0.07, 0.09)
        r_exp = np.exp(-0.5 * ((omegas - w_p) / (sigma * w_p)) ** 2)
        a_gamma = 1.0 - 0.287 * np.log(max(gamma, 1.0))
        s_omega = (
            (5.0 / 16.0)
            * (hs**2)
            * (w_p**4)
            * (omegas ** (-5.0))
            * np.exp(-1.25 * (omegas / w_p) ** (-4.0))
            * a_gamma
            * (gamma**r_exp)
        )

        # 精确能量归一化：保证 sum(0.5 * A_i^2) == m_0 == H_s^2 / 16
        raw_energy = float(np.sum(s_omega * d_omega))
        target_m0 = (hs**2) / 16.0
        if raw_energy > 1e-12:
            s_omega *= target_m0 / raw_energy
        amplitudes = np.sqrt(2.0 * np.maximum(s_omega * d_omega, 0.0))

        # 短峰波方向扩展（对称余弦平方分布采样近似）
        spread_rad = float(np.deg2rad(self.model_cfg.get("dir_spreading_deg", 15.0)))
        if spread_rad > 1e-6:
            # 三角/余弦聚焦采样（相比均匀分布更贴近 cos^2 扩展）
            u1 = rng.uniform(-1.0, 1.0, size=n_comp)
            u2 = rng.uniform(-1.0, 1.0, size=n_comp)
            delta_beta = 0.5 * (u1 + u2) * spread_rad
        else:
            delta_beta = np.zeros(n_comp, dtype=np.float64)

        dirs = self.sample.wave_dir_rad + delta_beta
        phases = rng.uniform(0.0, 2.0 * np.pi, size=n_comp)

        self.amplitudes = amplitudes.astype(np.float64)
        self.omegas = omegas.astype(np.float64)
        self.wavenumbers = (omegas**2) / self.gravity
        self.dirs = dirs.astype(np.float64)
        self.cos_dirs = np.cos(dirs).astype(np.float64)
        self.sin_dirs = np.sin(dirs).astype(np.float64)
        self.phases = phases.astype(np.float64)
        # 解析包络平方期望 E[|eta_c|^2] = sum(A_i^2) = H_s^2 / 8
        self.mean_env_sq = float(np.sum(self.amplitudes**2))

    def surface_elevation(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray,
        sim_time_s: float,
    ) -> float | np.ndarray:
        """查询任意世界坐标 (x, y) 在时刻 t 的精确自由水面高程 eta(x, y, t) (m)。

        同时支持标量与任意形状 NumPy 网格数组，供物理仿真与模块五 3D 动态海面渲染共享。
        """
        scalar_in = np.ndim(x) == 0 and np.ndim(y) == 0
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if not self.active:
            return 0.0 if scalar_in else np.zeros(np.broadcast(x_arr, y_arr).shape, dtype=np.float64)

        # (..., 1) 与 (N,) 广播，向量化求和
        proj = x_arr[..., None] * self.cos_dirs + y_arr[..., None] * self.sin_dirs
        theta = self.wavenumbers * proj - self.omegas * float(sim_time_s) + self.phases
        eta = np.sum(self.amplitudes * np.cos(theta), axis=-1)
        return float(eta) if scalar_in else eta

    def compute_disturbance(
        self,
        sim_time_s: float,
        state: USVState6DOF,
        params: Otter6DOFParams,
    ) -> tuple[np.ndarray, np.ndarray]:
        """计算当前时刻 (定常海流世界速度 3D, 船体 FLU 坐标系 6-DOF 波浪合力/力矩)。"""
        if not self.active:
            return self.current_vel_world.copy(), np.zeros(6, dtype=np.float64)

        x = float(state.pos_world[0])
        y = float(state.pos_world[1])
        yaw = float(state.euler_rpy[2])

        # 相对波向角 chi_i = beta_i - psi 及船体坐标系波数投影
        chi = self.dirs - yaw
        kx = self.wavenumbers * np.cos(chi)
        ky = self.wavenumbers * np.sin(chi)

        # 船体中心实时相位（原生包含船速运动带来的遭遇频率效应 omega_e）
        theta_c = (
            self.wavenumbers * (x * self.cos_dirs + y * self.sin_dirs)
            - self.omegas * float(sim_time_s)
            + self.phases
        )
        cos_th = np.cos(theta_c)
        sin_th = np.sin(theta_c)

        # Smith 吃水衰减与双体船几何尺寸滤波
        L = params.length
        B = params.beam
        y_p = params.pontoon_y_offset
        draft_eff = max(params.draft, 0.08)
        smith = np.exp(-self.wavenumbers * draft_eff)
        # np.sinc(z) = sin(pi * z) / (pi * z)，此处参数取 (kx * L) / (2 * pi)
        kappa_l = np.sinc((kx * L) / (2.0 * np.pi))
        kappa_b = np.cos(ky * y_p)
        j1_l = _spherical_bessel_j1_norm(0.5 * kx * L)

        a_eff = self.amplitudes * smith
        g33, g44, g55 = params.hydrostatic_stiffness
        m_add = params.added_mass_trans
        rho = params.water_density
        g = params.gravity
        disp_mass = params.total_mass  # rho * nabla == m_total

        # ---- 1. 一阶高频 6-DOF 波浪激振力与力矩 ----
        # (1a) 垂荡：双浮筒平均有效波面浮力 + 水粒子垂向附加质量惯性力
        eta_heave = float(np.sum(a_eff * kappa_l * kappa_b * cos_th))
        eta_heave_dd = float(-np.sum(a_eff * (self.omegas**2) * kappa_l * kappa_b * cos_th))
        fz_1 = g33 * eta_heave + m_add[2] * eta_heave_dd

        # (1b) 横摇：左右两浮筒中心精确波面高差 (eta_L - eta_R) 驱动（FLU: eta_L > eta_R -> +Mx 右倾）
        eta_diff_lr = float(-2.0 * np.sum(a_eff * kappa_l * np.sin(ky * y_p) * sin_th))
        alpha_roll = eta_diff_lr / max(2.0 * y_p, 1e-4)
        mx_1 = self.diff_rp * g44 * alpha_roll

        # (1c) 纵摇：沿船长力矩加权有效波斜率驱动（FLU: 船头波高 > 船尾 -> alpha_pitch > 0 -> -My 抬头）
        alpha_pitch = float(-np.sum(a_eff * kappa_b * j1_l * kx * sin_th))
        my_1 = -self.diff_rp * g55 * alpha_pitch

        # (1d) 纵荡与横荡：Froude-Krylov 压力梯度 + 附加质量流体加速度力
        slope_x = float(-np.sum(a_eff * kappa_l * kappa_b * kx * sin_th))
        slope_y = float(-np.sum(a_eff * kappa_l * kappa_b * ky * sin_th))
        fx_1 = -(disp_mass + m_add[0]) * g * slope_x
        fy_1 = -(disp_mass + m_add[1]) * g * slope_y

        # (1e) 艏摇：斜浪下首尾横向压力梯度差力矩（纯顶浪/纯横浪自动归零，45°斜浪最大）
        twist_grad = float(-np.sum(a_eff * kappa_b * j1_l * (kx * ky * L / 12.0) * cos_th))
        mz_1 = -self.yaw_1st_gain * (disp_mass + m_add[1]) * g * L * twist_grad

        # ---- 2. 二阶 Newman 波群慢漂力与偏转力矩 ----
        # 利用船体中心复解析包络平方 |eta_c(t)|^2 自然产生真实波群慢漂起伏
        eta_re = float(np.sum(self.amplitudes * cos_th))
        eta_im = float(np.sum(self.amplitudes * sin_th))
        env_sq = min(eta_re * eta_re + eta_im * eta_im, self.env_cap_ratio * self.mean_env_sq)

        mean_chi = self.sample.wave_dir_rad - yaw
        half_rho_g = 0.5 * rho * g
        fx_2 = half_rho_g * B * self.drift_cx * env_sq * float(np.cos(mean_chi))
        fy_2 = half_rho_g * L * self.drift_cy * env_sq * float(np.sin(mean_chi))
        mz_2 = half_rho_g * (L**2) * self.drift_cn * env_sq * float(np.sin(2.0 * mean_chi))

        wrench = np.array(
            [fx_1 + fx_2, fy_1 + fy_2, fz_1, mx_1, my_1, mz_1 + mz_2],
            dtype=np.float64,
        )
        return self.current_vel_world.copy(), wrench


def build_wave_current_field(
    sea_state: str = "moderate",
    cfg_path: Path | None = None,
    rng: np.random.Generator | None = None,
    overrides: dict[str, Any] | None = None,
    gravity: float = 9.81,
) -> WaveCurrentField:
    """从 configs/sea_states.yaml 采样并构建单回合 6-DOF 波浪与海流场实例。

    overrides 可显式固定测试海况，支持字段：
      hs_m, tp_s, wave_dir_deg, current_speed_mps, current_dir_deg, dir_spreading_deg
    """
    raw = load_sea_states_config(cfg_path)
    states = raw["sea_states"]
    if sea_state not in states:
        raise ValueError(f"Unknown sea_state '{sea_state}'. Valid: {list(states.keys())}")

    sec = states[sea_state]
    model_cfg = dict(raw["wave_model"])
    gen = rng if rng is not None else np.random.default_rng()

    hs_m = float(gen.uniform(*sec["hs_range_m"]))
    tp_s = float(gen.uniform(*sec["tp_range_s"]))
    wave_dir_deg = float(gen.uniform(*sec["wave_dir_range_deg"]))
    cur_speed = float(gen.uniform(*sec["current_speed_range_mps"]))
    cur_dir_deg = float(gen.uniform(*sec["current_dir_range_deg"]))

    if overrides:
        if "hs_m" in overrides:
            hs_m = float(overrides["hs_m"])
        if "tp_s" in overrides:
            tp_s = float(overrides["tp_s"])
        if "wave_dir_deg" in overrides:
            wave_dir_deg = float(overrides["wave_dir_deg"])
        if "current_speed_mps" in overrides:
            cur_speed = float(overrides["current_speed_mps"])
        if "current_dir_deg" in overrides:
            cur_dir_deg = float(overrides["current_dir_deg"])
        if "dir_spreading_deg" in overrides:
            model_cfg["dir_spreading_deg"] = float(overrides["dir_spreading_deg"])

    sample = SeaStateSample(
        name=sea_state,
        hs_m=hs_m,
        tp_s=tp_s,
        wave_dir_rad=float(np.deg2rad(wave_dir_deg)),
        current_speed_mps=cur_speed,
        current_dir_rad=float(np.deg2rad(cur_dir_deg)),
    )
    return WaveCurrentField(sample=sample, model_cfg=model_cfg, rng=gen, gravity=gravity)
