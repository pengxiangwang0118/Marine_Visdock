"""基于 GPU（PyTorch CUDA / CPU 回退）的高解析度物理光学海面着色引擎。

面向港池 3D 动态波面网格实时合成 1024×1024 物理光学海面贴图（~4.5 cm/纹素），
与 3D 动态网格顶点高程 `WaveCurrentField` 逐帧严格同步：
  1. 各向异性多尺度方向波谱：真实 JONSWAP 宏观大浪 + 40 组沿主浪向定向汇聚的中高频
     风浪毛细波（±50° 方向扩展，形成真实的连贯波列与细腻粼粼水纹，杜绝各向同性噪点斑块）；
  2. 真实侧光 Schlick Fresnel 反射与锐利微面阳光碎闪：深邃沉稳的近岸海洋蓝青水体 +
     晴空斜射微光 + 细腻针尖状阳光闪烁（绝不产生大片过曝白斑）；
  3. 远距大气海雾自然过渡：18 m 外柔和融入远海地平线色，彻底消除海天接缝；
  4. 港池实体光影融合：混凝土码头壁脚暗影遮蔽（AO）+ 细碎贴壁水线浪沫 +
     双尾推进器气泡白沫尾流与柔和船体开尔文尾迹。
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch

from marine_visdock.physics.waves import WaveCurrentField

# 远海地平线统一基准色（与动态海面外缘无缝衔接，线形空间）
HORIZON_OCEAN_RGB = (0.115, 0.245, 0.340)


def camera_world_position(cam: mujoco.MjvCamera) -> np.ndarray:
    """根据 MuJoCo FREE 相机参数精确反算相机在世界坐标系中的三维位置。"""
    az = math.radians(float(cam.azimuth))
    el = math.radians(float(cam.elevation))
    dist = float(cam.distance)
    fwd = np.array(
        [
            math.cos(el) * math.cos(az),
            math.cos(el) * math.sin(az),
            math.sin(el),
        ],
        dtype=np.float64,
    )
    return np.asarray(cam.lookat, dtype=np.float64) - dist * fwd


class GPUOceanShader:
    """面向港池 3D 动态波面网格的高解析度 GPU 物理光学海面着色器（RTX 4050 CUDA 实时加速）。"""

    def __init__(
        self,
        *,
        tex_width: int = 1024,
        tex_height: int = 1024,
        x_bounds: tuple[float, float] = (-14.0, 36.0),
        y_bounds: tuple[float, float] = (-14.0, 36.0),
        num_capillary_waves: int = 44,
        seed: int = 202605,
        device: str | None = None,
    ) -> None:
        self.tex_width = int(tex_width)
        self.tex_height = int(tex_height)
        self.x_bounds = (float(x_bounds[0]), float(x_bounds[1]))
        self.y_bounds = (float(y_bounds[0]), float(y_bounds[1]))

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        xs = torch.linspace(self.x_bounds[0], self.x_bounds[1], self.tex_width, device=self.device, dtype=self.dtype)
        ys = torch.linspace(self.y_bounds[0], self.y_bounds[1], self.tex_height, device=self.device, dtype=self.dtype)
        self.YY, self.XX = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)

        # 外缘 5.0 m 柔和衰减包络（港池核心区 100% 真实波浪，最外缘平滑融入远海地平线）
        dx_e = torch.minimum(self.XX - self.x_bounds[0], self.x_bounds[1] - self.XX)
        dy_e = torch.minimum(self.YY - self.y_bounds[0], self.y_bounds[1] - self.YY)
        t_e = torch.clamp(torch.minimum(dx_e, dy_e) / 5.0, 0.0, 1.0)
        self.edge_taper = t_e * t_e * (3.0 - 2.0 * t_e)

        # 多尺度各向异性风浪毛细波基组（覆盖 0.13 m 细腻风纹 ~ 2.8 m 碎浪）
        rng = np.random.default_rng(seed)
        wavelengths = np.geomspace(0.13, 2.8, num_capillary_waves)
        ks = (2.0 * np.pi) / wavelengths
        omegas = np.sqrt(9.81 * ks + 7.4e-5 * (ks**3))
        n_main = int(num_capillary_waves * 0.78)
        rel_main = 0.5 * (rng.uniform(-1.0, 1.0, n_main) + rng.uniform(-1.0, 1.0, n_main)) * np.deg2rad(48.0)
        rel_cross = rng.uniform(-np.deg2rad(120.0), np.deg2rad(120.0), num_capillary_waves - n_main)
        rel_angles = np.concatenate([rel_main, rel_cross])
        # 精细风浪斜率谱：中高频细腻有锐度，水面波光清透有立体感
        slopes = 0.0175 * ((wavelengths / 0.8) ** 0.14) * rng.uniform(0.75, 1.25, size=num_capillary_waves)
        amps = slopes / ks
        phases = rng.uniform(0.0, 2.0 * np.pi, size=num_capillary_waves)

        self._base_ks = ks.astype(np.float32)
        self._base_rel_angles = rel_angles.astype(np.float32)
        self.cap_omega = torch.tensor(omegas, device=self.device, dtype=self.dtype)
        self.cap_amp = torch.tensor(amps, device=self.device, dtype=self.dtype)
        self.cap_phase = torch.tensor(phases, device=self.device, dtype=self.dtype)
        self.cap_kx = torch.zeros(num_capillary_waves, device=self.device, dtype=self.dtype)
        self.cap_ky = torch.zeros(num_capillary_waves, device=self.device, dtype=self.dtype)
        self._set_capillary_heading(0.35)

        self.foam_noise = self._build_organic_foam_noise(rng)
        self.dock_ao, self.dock_shore_mask = self._build_dock_masks()

        # 太阳光取明朗高侧光，使迎光波棱闪耀细腻钻石碎光而不产生整片白雾
        sun = torch.tensor([-0.24, 0.62, 0.75], device=self.device, dtype=torch.float32)
        self.sun_dir = sun / torch.linalg.norm(sun)

        self._wf_ref: WaveCurrentField | None = None
        self._wf_synced = False
        self._wf_active = False
        self._wf_hs = 0.0
        self._wf_kx: torch.Tensor | None = None
        self._wf_ky: torch.Tensor | None = None
        self._wf_amp: torch.Tensor | None = None
        self._wf_omega: torch.Tensor | None = None
        self._wf_phase: torch.Tensor | None = None

    def _set_capillary_heading(self, base_dir_rad: float) -> None:
        angs = float(base_dir_rad) + self._base_rel_angles
        self.cap_kx = torch.tensor(self._base_ks * np.cos(angs), device=self.device, dtype=self.dtype)
        self.cap_ky = torch.tensor(self._base_ks * np.sin(angs), device=self.device, dtype=self.dtype)

    def _build_organic_foam_noise(self, rng: np.random.Generator) -> torch.Tensor:
        acc = torch.zeros_like(self.XX)
        w_sum = 0.0
        for freq, weight in ((2.2, 0.35), (5.0, 0.30), (11.0, 0.22), (22.0, 0.13)):
            ang1 = float(rng.uniform(0, 2 * np.pi))
            ang2 = ang1 + float(rng.uniform(0.95, 1.85))
            p1 = float(rng.uniform(0, 2 * np.pi))
            p2 = float(rng.uniform(0, 2 * np.pi))
            u1 = self.XX * math.cos(ang1) + self.YY * math.sin(ang1)
            u2 = self.XX * math.cos(ang2) + self.YY * math.sin(ang2)
            layer = 0.5 + 0.5 * torch.sin(freq * u1 + p1) * torch.cos(freq * u2 + p2)
            acc = acc + weight * layer
            w_sum += weight
        return torch.clamp(acc / max(w_sum, 1e-6), 0.0, 1.0)

    def _build_dock_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        def _box_sdf(cx: float, cy: float, hx: float, hy: float) -> torch.Tensor:
            qx = torch.abs(self.XX - cx) - hx
            qy = torch.abs(self.YY - cy) - hy
            outside = torch.sqrt(torch.clamp(qx, min=0.0) ** 2 + torch.clamp(qy, min=0.0) ** 2)
            inside = torch.clamp(torch.maximum(qx, qy), max=0.0)
            return outside + inside

        d_end = _box_sdf(2.05, 0.0, 0.45, 2.45)
        d_left = _box_sdf(0.0, 1.85, 1.60, 0.60)
        d_right = _box_sdf(0.0, -1.85, 1.60, 0.60)
        d_dock = torch.minimum(torch.minimum(d_end, d_left), d_right)

        # 码头壁脚 0~1.4 m 处自然天空遮挡暗化（模拟混凝土墙在水面上的沉稳倒影与阴影）
        ao = 0.64 + 0.36 * torch.clamp(d_dock / 1.40, 0.0, 1.0)
        # 极薄贴壁水线微浪花（0~16 cm）
        shore = torch.exp(-((torch.clamp(d_dock, min=0.0) / 0.11) ** 2)) * (d_dock >= -0.04).float()
        return ao, shore

    def _sync_wave_field(self, wave_field: WaveCurrentField | None) -> None:
        if self._wf_synced and (wave_field is self._wf_ref):
            return
        self._wf_ref = wave_field
        self._wf_synced = True
        if wave_field is None or not wave_field.active or wave_field.amplitudes.size == 0:
            self._wf_active = False
            self._wf_hs = 0.0
            self._wf_kx = None
            self._set_capillary_heading(0.35)
            return
        self._wf_active = True
        self._wf_hs = float(wave_field.sample.hs_m)
        self._set_capillary_heading(float(wave_field.sample.wave_dir_rad))
        kx = wave_field.wavenumbers * wave_field.cos_dirs
        ky = wave_field.wavenumbers * wave_field.sin_dirs
        self._wf_kx = torch.tensor(kx, device=self.device, dtype=self.dtype)
        self._wf_ky = torch.tensor(ky, device=self.device, dtype=self.dtype)
        self._wf_amp = torch.tensor(wave_field.amplitudes, device=self.device, dtype=self.dtype)
        self._wf_omega = torch.tensor(wave_field.omegas, device=self.device, dtype=self.dtype)
        self._wf_phase = torch.tensor(wave_field.phases, device=self.device, dtype=self.dtype)

    def _compute_boat_wake_mask(
        self,
        qpos: np.ndarray | None,
        trail_xy: np.ndarray | None,
        thrust_lr: tuple[float, float],
        sim_time_s: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """生成细腻真实的双体船贴水微沫、双尾螺旋桨气泡白水与柔和扩散尾迹。"""
        wake_foam = torch.zeros_like(self.XX)
        wake_rip = torch.zeros_like(self.XX)
        if qpos is None:
            return wake_foam, wake_rip

        bx, by = float(qpos[0]), float(qpos[1])
        qw, qx, qy, qz = (float(v) for v in qpos[3:7])
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cy, sy = math.cos(yaw), math.sin(yaw)

        dx_w = self.XX - bx
        dy_w = self.YY - by
        lx = cy * dx_w + sy * dy_w
        ly = -sy * dx_w + cy * dy_w

        # 1. 双浮筒水线贴合微浪花与船首微推水波
        hull_d = torch.minimum(
            torch.sqrt(torch.clamp(torch.abs(lx) - 0.85, min=0.0) ** 2 + torch.clamp(torch.abs(ly - 0.395) - 0.13, min=0.0) ** 2),
            torch.sqrt(torch.clamp(torch.abs(lx) - 0.85, min=0.0) ** 2 + torch.clamp(torch.abs(ly + 0.395) - 0.13, min=0.0) ** 2),
        )
        wake_foam = wake_foam + 0.30 * torch.exp(-((hull_d / 0.09) ** 2))

        # 2. 双尾螺旋桨喷流白沫（推力越大尾流越长，指数自然消散，彻底消除硬切尾边界）
        tl, tr = abs(float(thrust_lr[0])), abs(float(thrust_lr[1]))
        pl = min(1.0, tl / 60.0)
        pr = min(1.0, tr / 60.0)
        behind = torch.clamp(-0.98 - lx, min=0.0)
        # 用平滑过渡开启而非硬阶跃，并靠高斯+指数自然衰减到零
        start_ramp = torch.clamp((-0.92 - lx) / 0.22, 0.0, 1.0)
        spread = 0.11 + 0.16 * behind
        fade = torch.exp(-behind / 0.85) * start_ramp
        jet_l = pl * fade * torch.exp(-(((ly - 0.395) / spread) ** 2))
        jet_r = pr * fade * torch.exp(-(((ly + 0.395) / spread) ** 2))
        wake_foam = wake_foam + 0.72 * (jet_l + jet_r)

        # 3. 沿最近航迹缓慢消散的柔和尾迹白水
        if trail_xy is not None and len(trail_xy) >= 4:
            pts = np.asarray(trail_xy[-60:], dtype=np.float32)
            stride = max(1, len(pts) // 20)
            sub = pts[::stride]
            px = torch.tensor(sub[:, 0], device=self.device, dtype=self.dtype)[:, None, None]
            py = torch.tensor(sub[:, 1], device=self.device, dtype=self.dtype)[:, None, None]
            n_sub = len(sub)
            age = torch.linspace(1.0, 0.0, n_sub, device=self.device, dtype=self.dtype)[:, None, None]
            sigma = 0.17 + 0.34 * age
            d2 = (self.XX[None] - px) ** 2 + (self.YY[None] - py) ** 2
            gauss = torch.exp(-d2 / (2.0 * sigma * sigma)) * ((1.0 - age) ** 1.4)
            trail_w = torch.amax(gauss, dim=0)
            trail_w = trail_w * (1.0 - torch.exp(-((dx_w * dx_w + dy_w * dy_w) / 0.85)))
            wake_foam = wake_foam + 0.24 * trail_w
            wake_rip = 0.06 * trail_w * torch.sin(7.3 * self.XX + 4.9 * self.YY - 5.2 * float(sim_time_s))

        # 无规则非正交多频湍流气泡噪声（彻底消除网格圆点感，呈现真实翻涌泡沫边缘）
        t_s = float(sim_time_s)
        n1 = torch.sin(5.7 * self.XX + 3.1 * self.YY - 2.9 * t_s) * torch.cos(4.3 * self.XX - 6.8 * self.YY + 2.1 * t_s)
        n2 = torch.sin(11.3 * self.XX - 7.9 * self.YY + 4.1 * t_s) * torch.cos(9.7 * self.XX + 12.1 * self.YY - 3.3 * t_s)
        turb = torch.clamp(0.50 + 0.30 * n1 + 0.20 * n2, 0.0, 1.0)
        tex = 0.50 * self.foam_noise + 0.50 * turb
        # 非线性侵蚀让泡沫边缘自然呈细碎泡沫絮状，彻底无规则几何感
        wake_foam = torch.clamp((wake_foam * (0.35 + 1.15 * tex) - 0.06) / 0.94, 0.0, 0.84)
        return wake_foam, wake_rip

    @torch.no_grad()
    def render_ocean_texture(
        self,
        wave_field: WaveCurrentField | None,
        sim_time_s: float,
        camera_pos_world: np.ndarray,
        *,
        qpos: np.ndarray | None = None,
        trail_xy: np.ndarray | None = None,
        thrust_lr: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        """合成 1024×1024 uint8 RGB 高清物理光学海面贴图。"""
        self._sync_wave_field(wave_field)
        t = float(sim_time_s)

        # ---- 1. 宏观物理 JONSWAP 波高与梯度 ----
        eta = torch.zeros_like(self.XX)
        gx = torch.zeros_like(self.XX)
        gy = torch.zeros_like(self.XX)
        if self._wf_active and self._wf_kx is not None:
            for i in range(self._wf_amp.numel()):
                kx = self._wf_kx[i]
                ky = self._wf_ky[i]
                amp = self._wf_amp[i]
                th = kx * self.XX + ky * self.YY - self._wf_omega[i] * t + self._wf_phase[i]
                eta = eta + amp * torch.cos(th)
                sth = torch.sin(th)
                gx = gx - (amp * kx) * sth
                gy = gy - (amp * ky) * sth
            eta = eta * self.edge_taper
            gx = gx * self.edge_taper
            gy = gy * self.edge_taper

        # ---- 2. 各向异性连贯毛细风浪微纹（近船俯视与远景均保持细腻真实的液面折光感） ----
        chop_scale = (0.52 + 0.65 * min(1.0, self._wf_hs / 0.50)) * self.edge_taper
        cgx = torch.zeros_like(self.XX)
        cgy = torch.zeros_like(self.XX)
        chunk = 9
        n_cap = self.cap_amp.numel()
        for s0 in range(0, n_cap, chunk):
            s1 = min(s0 + chunk, n_cap)
            kx = self.cap_kx[s0:s1, None, None]
            ky = self.cap_ky[s0:s1, None, None]
            amp = self.cap_amp[s0:s1, None, None]
            om = self.cap_omega[s0:s1, None, None]
            ph = self.cap_phase[s0:s1, None, None]
            th = kx * self.XX[None] + ky * self.YY[None] - om * t + ph
            sth = torch.sin(th)
            sharpen = 1.0 + 0.22 * torch.cos(th)
            cgx = cgx - torch.sum((amp * kx) * sth * sharpen, dim=0)
            cgy = cgy - torch.sum((amp * ky) * sth * sharpen, dim=0)

        wake_foam, wake_rip = self._compute_boat_wake_mask(qpos, trail_xy, thrust_lr, t)

        gx_tot = gx * 1.15 + cgx * chop_scale + wake_rip
        gy_tot = gy * 1.15 + cgy * chop_scale - wake_rip
        inv_len = torch.rsqrt(gx_tot * gx_tot + gy_tot * gy_tot + 1.0)
        nx = -gx_tot * inv_len
        ny = -gy_tot * inv_len
        nz = inv_len

        # ---- 3. 相机视角相关的真实 Schlick Fresnel 天空反射 ----
        cx, cy_c, cz = (float(v) for v in camera_pos_world)
        vx = cx - self.XX
        vy = cy_c - self.YY
        vz = cz - eta
        v_inv = torch.rsqrt(vx * vx + vy * vy + vz * vz + 1e-6)
        vx, vy, vz = vx * v_inv, vy * v_inv, vz * v_inv

        ndotv = torch.clamp(nx * vx + ny * vy + nz * vz, 0.0, 1.0)
        # 提升近景俯视段反射下限至 0.08，让船体近旁的水面微纹也能反射出清晰的液面光泽层次
        fresnel = torch.clamp(0.08 + 0.60 * ((1.0 - ndotv) ** 3.6), 0.08, 0.68)

        rz = torch.clamp(2.0 * ndotv * nz - vz, 0.0, 1.0)
        sky_t = torch.clamp(rz ** 0.62, 0.0, 1.0)
        # 清澈干净的海港晴空渐变（克制自然，波面转折处明暗清晰）
        sky_r = (0.64 * (1.0 - sky_t) + 0.20 * sky_t) * self.dock_ao
        sky_g = (0.78 * (1.0 - sky_t) + 0.44 * sky_t) * self.dock_ao
        sky_b = (0.88 * (1.0 - sky_t) + 0.68 * sky_t) * self.dock_ao

        # ---- 4. 沉稳真实的近岸海水吸收体色 + 柔和波峰次表面散射 + 近景漫反射波面层次 ----
        lx, ly, lz = float(self.sun_dir[0]), float(self.sun_dir[1]), float(self.sun_dir[2])
        ndotl = torch.clamp(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
        # 微面法向对比增强，让近船俯视区的水波棱线立体通透
        wave_shade = torch.clamp((ndotl - 0.35) / 0.65, 0.0, 1.0)

        hs_ref = max(self._wf_hs, 0.20)
        crest_h = torch.clamp(eta / (0.70 * hs_ref), 0.0, 1.0)
        sss = crest_h * (0.35 + 0.65 * torch.clamp(1.0 - ndotv, 0.0, 1.0)) * (0.35 + 0.65 * ndotl)

        # 真实近岸深海蓝绿色：暗谷稳重，迎光波面通透蓝绿
        deep_r = (0.018 + 0.048 * wave_shade + 0.048 * sss) * self.dock_ao
        deep_g = (0.098 + 0.115 * wave_shade + 0.155 * sss) * self.dock_ao
        deep_b = (0.155 + 0.135 * wave_shade + 0.130 * sss) * self.dock_ao

        col_r = deep_r * (1.0 - fresnel) + sky_r * fresnel
        col_g = deep_g * (1.0 - fresnel) + sky_g * fresnel
        col_b = deep_b * (1.0 - fresnel) + sky_b * fresnel

        # ---- 5. 锐利精致的阳光水面碎闪（fp32 精度计算高次幂避免半精度阶梯） ----
        hx, hy, hz = lx + vx, ly + vy, lz + vz
        h_inv = torch.rsqrt(hx * hx + hy * hy + hz * hz + 1e-6)
        ndoth = torch.clamp((nx * hx + ny * hy + nz * hz) * h_inv, 0.0, 1.0).float()

        glint_sharp = (ndoth ** 340.0) * 2.10
        glint_soft = (ndoth ** 64.0) * 0.18
        sun_spec = (glint_sharp + glint_soft) * self.dock_ao.float()

        col_r = col_r + sun_spec * 1.00
        col_g = col_g + sun_spec * 0.97
        col_b = col_b + sun_spec * 0.92

        # ---- 6. 精细泡沫（双桨白沫 + 贴壁微浪花 + 仅 4 级陡尖浪零星浪花） ----
        shore_foam = (0.26 + 0.20 * min(1.0, self._wf_hs / 0.45)) * self.dock_shore_mask * (
            torch.clamp((self.foam_noise - 0.34) / 0.66, 0.0, 1.0)
        )
        slope_mag = torch.sqrt(gx_tot * gx_tot + gy_tot * gy_tot)
        rough_gate = max(0.0, min(1.0, (self._wf_hs - 0.36) / 0.28))
        whitecap = (
            rough_gate
            * torch.clamp((crest_h - 0.68) / 0.32, 0.0, 1.0)
            * torch.clamp((slope_mag - 0.20) / 0.25, 0.0, 1.0)
            * torch.clamp((self.foam_noise - 0.48) / 0.52, 0.0, 1.0)
            * 0.72
        )
        total_foam = torch.clamp(wake_foam + shore_foam + whitecap, 0.0, 0.88)

        col_r = col_r * (1.0 - total_foam) + 0.90 * total_foam
        col_g = col_g * (1.0 - total_foam) + 0.94 * total_foam
        col_b = col_b * (1.0 - total_foam) + 0.97 * total_foam

        # 外缘柔和融入统一远海地平线色，彻底消除海面边界接缝
        h_r, h_g, h_b = HORIZON_OCEAN_RGB
        blend_h = 1.0 - self.edge_taper
        col_r = col_r * (1.0 - blend_h) + h_r * blend_h
        col_g = col_g * (1.0 - blend_h) + h_g * blend_h
        col_b = col_b * (1.0 - blend_h) + h_b * blend_h

        # ACES 电影级色调映射（fp32 精度防半精度溢出）
        rgb = torch.stack([col_r, col_g, col_b], dim=-1).float()
        rgb = torch.clamp(rgb, 0.0, 3.0)
        rgb = (rgb * (2.51 * rgb + 0.03)) / (rgb * (2.43 * rgb + 0.59) + 0.14)
        rgb_u8 = torch.clamp(rgb * 255.0, 0.0, 255.0).to(torch.uint8)
        return rgb_u8.cpu().numpy()
