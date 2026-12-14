"""物理同步 3D 动态海面波浪离屏渲染与成对轨迹回放核心模块（模块五）。

设计原则：
  1. 零侵入物理基线：严禁修改 `assets/usv_berthing.xml` 与 `configs/*.yaml`，通过内存 `MjSpec`
     副本构建纯渲染场景，将静态平面海水替换为高分辨率半透明动态三角网格海面，并补全深海海底
     底衬与自然海港日光，使水下红船底、双尾电机舱与三叶铜桨透过清澈波面依稀可见；
  2. 物理严格同步：每帧直接读取 `WaveCurrentField` 的全部 JONSWAP 方向波分量，向量化计算
     精确自由水面高程 eta(x, y, t) 及解析梯度 (deta/dx, deta/dy)，同步更新网格顶点世界高程、
     精确平滑法向量以及带波谷深海/波峰微泛白泡沫质感的动态海面贴图；
  3. 仿真与渲染彻底解耦：`rollout_episode_replay` 复用模块四基准评测的确定性成对种子与零特权
     Actor 加载逻辑录制完整 6-DOF `qpos` 与物理遥测；`DynamicWaveSceneRenderer` 缓存同一时刻
     波面上传，使四分屏同起点对比中 4 艘船共享 100% 严丝合缝的同一动态海浪相位。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from marine_visdock import ASSETS_DIR, PROJECT_ROOT
from marine_visdock.algos import ClassicLOSPIDController, load_standalone_actor
from marine_visdock.envs import USVBerthingEnv
from marine_visdock.physics.waves import WaveCurrentField
from marine_visdock.viz.ocean_shader import (
    HORIZON_OCEAN_RGB,
    GPUOceanShader,
    camera_world_position,
)
from marine_visdock.viz.pub_style import PUB_COLORS

if TYPE_CHECKING:
    from marine_visdock.eval.benchmark import MethodSpec, ScenarioSpec


def hex_to_rgba(hex_color: str, alpha: float = 1.0) -> np.ndarray:
    """将 '#RRGGBB' 颜色字符串转换为 MuJoCo float32 RGBA 数组 [r, g, b, a]。"""
    s = hex_color.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Expected 6-char hex color, got '{hex_color}'.")
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    return np.array([r, g, b, float(alpha)], dtype=np.float32)


def quat_to_yaw(quat_wxyz: np.ndarray) -> float:
    """从 MuJoCo [qw, qx, qy, qz] 四元数提取航向角 yaw (rad)。"""
    qw, qx, qy, qz = (float(v) for v in quat_wxyz)
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return float(np.arctan2(siny_cosp, cosy_cosp))


def _wrap_angle(rad: float) -> float:
    return float((rad + np.pi) % (2.0 * np.pi) - np.pi)


def evaluate_wave_surface_and_grad(
    wave_field: WaveCurrentField | None,
    x_world: np.ndarray,
    y_world: np.ndarray,
    sim_time_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """向量化计算世界坐标网格上精确自由水面高程 eta 与空间梯度 (deta/dx, deta/dy)。

    与 `WaveCurrentField.surface_elevation(x, y, t)` 数学公式严格一致：
        eta(x, y, t) = sum_i A_i * cos(k_i * (x*cos(beta_i) + y*sin(beta_i)) - omega_i*t + phi_i)
        deta/dx      = -sum_i A_i * k_i * cos(beta_i) * sin(theta_i)
        deta/dy      = -sum_i A_i * k_i * sin(beta_i) * sin(theta_i)
    """
    x_arr = np.asarray(x_world, dtype=np.float64)
    y_arr = np.asarray(y_world, dtype=np.float64)
    shape = np.broadcast_shapes(x_arr.shape, y_arr.shape)
    if wave_field is None or not wave_field.active or wave_field.amplitudes.size == 0:
        z0 = np.zeros(shape, dtype=np.float64)
        return z0, z0.copy(), z0.copy()

    t = float(sim_time_s)
    # 逐分量累加避免构造 (ny, nx, n_comp) 大临时三维数组，显著降低内存带宽并提速
    eta = np.zeros(shape, dtype=np.float64)
    deta_dx = np.zeros(shape, dtype=np.float64)
    deta_dy = np.zeros(shape, dtype=np.float64)

    amps = wave_field.amplitudes
    ks = wave_field.wavenumbers
    cdirs = wave_field.cos_dirs
    sdirs = wave_field.sin_dirs
    omegas = wave_field.omegas
    phases = wave_field.phases

    for i in range(amps.size):
        kx = ks[i] * cdirs[i]
        ky = ks[i] * sdirs[i]
        theta = kx * x_arr + ky * y_arr - omegas[i] * t + phases[i]
        a_i = amps[i]
        eta += a_i * np.cos(theta)
        sin_th = np.sin(theta)
        deta_dx -= (a_i * kx) * sin_th
        deta_dy -= (a_i * ky) * sin_th

    return eta, deta_dx, deta_dy


@dataclass
class EpisodeReplay:
    """单次成对评测回合的完整 6-DOF 物理回放数据包（供 3D 视频与论文关键帧共享）。"""

    method: MethodSpec
    scenario: ScenarioSpec
    seed: int
    wave_field: WaveCurrentField | None
    sea_meta: dict[str, Any]
    t: np.ndarray              # (T,) 仿真时刻 (s)
    qpos: np.ndarray           # (T, 7) 精确 6-DOF 位姿 [x, y, z, qw, qx, qy, qz]
    dist_m: np.ndarray         # (T,) 距目标泊位中心水平距离 (m)
    yaw_err_deg: np.ndarray    # (T,) 绝对航向误差 (deg)
    speed_mps: np.ndarray      # (T,) 水平航速 (m/s)
    roll_deg: np.ndarray       # (T,) 横摇角 (deg)
    pitch_deg: np.ndarray      # (T,) 纵摇角 (deg)
    fender_force_n: np.ndarray # (T,) 瞬时护舷接触力 (N)
    dock_force_n: np.ndarray   # (T,) 瞬时混凝土码头接触力 (N)
    thrust_left: np.ndarray    # (T,) 左桨真实推力 (N)
    thrust_right: np.ndarray   # (T,) 右桨真实推力 (N)
    hold_steps: np.ndarray     # (T,) 连续停稳计数
    event: str
    success: bool
    safe_berthing: bool
    duration_s: float
    peak_force_n: float
    peak_tilt_deg: float
    final_dist_m: float
    final_yaw_deg: float
    energy: float

    @property
    def num_frames(self) -> int:
        return int(self.t.shape[0])

    @property
    def xy_path(self) -> np.ndarray:
        return self.qpos[:, :2]


def rollout_episode_replay(
    method: MethodSpec,
    scenario: ScenarioSpec,
    seed: int,
) -> EpisodeReplay:
    """在严格部署态零特权协议下录制单方法完整 6-DOF 物理回放数据。"""
    from marine_visdock.eval.benchmark import resolve_actor_obs_config

    is_oracle = False
    priv_obs_mode = "v1"
    if method.kind == "pid":
        controller: Any = ClassicLOSPIDController()
        history_len = 1
        history_lags: list[int] | None = None
        include_ideal_thrust = False
    else:
        actor_path = Path(method.actor_path)
        if not actor_path.is_absolute():
            actor_path = PROJECT_ROOT / actor_path
        cfg_obs = resolve_actor_obs_config(actor_path, allow_oracle=method.allow_oracle)
        controller, _ = load_standalone_actor(
            actor_path, device="cpu", allow_oracle=method.allow_oracle
        )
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

    try:
        obs, info = env.reset(seed=seed, options=options if options else None)
        if method.kind == "pid":
            controller.reset()

        wave_field = env.wave_field
        st0 = env._last_state
        assert st0 is not None

        t_list = [0.0]
        qpos_list = [env.data.qpos[:7].copy()]
        dist_list = [float(info["dist_m"])]
        yaw_err_list = [float(info["yaw_err_deg"])]
        speed_list = [float(st0.speed_horizontal)]
        roll_list = [float(np.rad2deg(st0.euler_rpy[0]))]
        pitch_list = [float(np.rad2deg(st0.euler_rpy[1]))]
        fender_list = [float(info["fender_force_n"])]
        dock_list = [float(info["dock_force_n"])]
        tl_list = [float(st0.thrust_actual[0])]
        tr_list = [float(st0.thrust_actual[1])]
        hold_list = [int(info.get("hold_steps", 0))]

        done = False
        while not done:
            ctrl_obs = (
                np.concatenate(
                    [obs, np.asarray(info["privileged_obs"], dtype=np.float32)], axis=0
                )
                if is_oracle
                else obs
            )
            act = controller.act_deterministic(ctrl_obs, device="cpu")
            obs, _, term, trunc, info = env.step(act)
            st = env._last_state
            assert st is not None
            t_list.append(float(info["sim_time_s"]))
            qpos_list.append(env.data.qpos[:7].copy())
            dist_list.append(float(info["dist_m"]))
            yaw_err_list.append(float(info["yaw_err_deg"]))
            speed_list.append(float(st.speed_horizontal))
            roll_list.append(float(np.rad2deg(st.euler_rpy[0])))
            pitch_list.append(float(np.rad2deg(st.euler_rpy[1])))
            fender_list.append(float(info["fender_force_n"]))
            dock_list.append(float(info["dock_force_n"]))
            tl_list.append(float(st.thrust_actual[0]))
            tr_list.append(float(st.thrust_actual[1]))
            hold_list.append(int(info.get("hold_steps", 0)))
            done = bool(term or trunc)

        peak_fender = float(info["max_fender_force_ep_n"])
        peak_dock = float(info["max_dock_force_ep_n"])
        peak_force = max(peak_fender, peak_dock)
        event = str(info["event"])
        success = event == "success"
        safe_berthing = bool(
            success and peak_fender <= float(env.fender_safe_force_n) and peak_dock <= 1.0
        )
        sea_meta = {
            "hs_m": float(info["hs_m"]),
            "tp_s": float(info["tp_s"]),
            "wave_dir_deg": float(info["wave_dir_deg"]),
            "current_speed_mps": float(info["current_speed_mps"]),
            "current_dir_deg": float(info["current_dir_deg"]),
            "total_mass_kg": float(info["total_mass_kg"]),
            "fse_gm_t_ratio": float(info["fse_gm_t_ratio"]),
            "thruster_gain": float(env.params.thruster_gain),
            "time_constant_s": float(env.params.time_constant),
        }
        return EpisodeReplay(
            method=method,
            scenario=scenario,
            seed=int(seed),
            wave_field=wave_field,
            sea_meta=sea_meta,
            t=np.asarray(t_list, dtype=np.float64),
            qpos=np.asarray(qpos_list, dtype=np.float64),
            dist_m=np.asarray(dist_list, dtype=np.float64),
            yaw_err_deg=np.asarray(yaw_err_list, dtype=np.float64),
            speed_mps=np.asarray(speed_list, dtype=np.float64),
            roll_deg=np.asarray(roll_list, dtype=np.float64),
            pitch_deg=np.asarray(pitch_list, dtype=np.float64),
            fender_force_n=np.asarray(fender_list, dtype=np.float64),
            dock_force_n=np.asarray(dock_list, dtype=np.float64),
            thrust_left=np.asarray(tl_list, dtype=np.float64),
            thrust_right=np.asarray(tr_list, dtype=np.float64),
            hold_steps=np.asarray(hold_list, dtype=np.int32),
            event=event,
            success=success,
            safe_berthing=safe_berthing,
            duration_s=float(info["sim_time_s"]),
            peak_force_n=peak_force,
            peak_tilt_deg=float(info["max_tilt_ep_deg"]),
            final_dist_m=float(info["dist_m"]),
            final_yaw_deg=float(info["yaw_err_deg"]),
            energy=float(info["energy_acc"]),
        )
    finally:
        env.close()


def make_harbor_overview_camera(
    lookat: tuple[float, float, float] = (-2.35, 0.0, 0.15),
    distance: float = 11.2,
    azimuth: float = 36.0,
    elevation: float = -29.0,
) -> mujoco.MjvCamera:
    """构造兼顾进坞全航线、波浪起伏与 U 型泊位开口全貌的港池斜俯视主相机。

    MuJoCo 中 azimuth 为相机朝向 lookat 的水平方位角：azimuth=+36° 时相机位于港池外海
    左后上方 (-X, -Y, +Z)，正对 U 型码头开口望入，小船由画面左中自然向右上驶入泊位，
    码头端墙绝不遮挡船体与弹性护舷。
    """
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = list(lookat)
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


def make_berth_closeup_camera(
    lookat: tuple[float, float, float] = (-0.85, 0.0, 0.18),
    distance: float = 6.4,
    azimuth: float = 32.0,
    elevation: float = -23.0,
) -> mujoco.MjvCamera:
    """构造用于论文 3D 关键帧近景与入坞瞬间特写的泊位中近景相机。"""
    return make_harbor_overview_camera(
        lookat=lookat, distance=distance, azimuth=azimuth, elevation=elevation
    )


class SmoothChaseCamera:
    """低通平滑的船尾 3/4 跟随相机（过滤 6-DOF 高频横纵摇抖动，近泊位柔和拉近）。"""

    def __init__(
        self,
        *,
        base_distance: float = 4.9,
        berth_distance: float = 4.2,
        elevation: float = -22.5,
        yaw_offset_deg: float = 20.0,
        alpha_pos: float = 0.14,
        alpha_yaw: float = 0.09,
    ) -> None:
        self.base_distance = float(base_distance)
        self.berth_distance = float(berth_distance)
        self.elevation = float(elevation)
        self.yaw_offset_deg = float(yaw_offset_deg)
        self.alpha_pos = float(alpha_pos)
        self.alpha_yaw = float(alpha_yaw)
        self._lookat: np.ndarray | None = None
        self._azimuth_rad: float | None = None
        self._distance: float | None = None

    def reset(self) -> None:
        self._lookat = None
        self._azimuth_rad = None
        self._distance = None

    def update(self, qpos: np.ndarray) -> mujoco.MjvCamera:
        x, y = float(qpos[0]), float(qpos[1])
        yaw = quat_to_yaw(qpos[3:7])
        dist_berth = float(np.hypot(x, y))

        # 视线落点微微前瞻至船首前方与泊位之间，构图始终把双尾推进器与前方 U 型泊位同框呈现
        lead_x = x + 0.65 * float(np.cos(yaw))
        lead_y = y + 0.65 * float(np.sin(yaw))
        blend = float(np.clip(1.0 - dist_berth / 4.2, 0.0, 0.35))
        target_lookat = np.array(
            [
                (1.0 - blend) * lead_x + blend * 0.05,
                (1.0 - blend) * lead_y + blend * 0.0,
                0.22,
            ],
            dtype=np.float64,
        )

        # MuJoCo azimuth 为相机视线朝向：与船艏航向一致（略偏 20° 右后侧 3/4 视角）即位于船尾后方向前看
        target_az = _wrap_angle(yaw + float(np.deg2rad(self.yaw_offset_deg)))
        # 接近泊位时柔和拉近镜头，清楚展现船体精停、横纵摇与护舷间隙
        near_ratio = float(np.clip(1.0 - dist_berth / 4.0, 0.0, 1.0))
        target_dist = self.base_distance * (1.0 - near_ratio) + self.berth_distance * near_ratio

        if self._lookat is None or self._azimuth_rad is None or self._distance is None:
            self._lookat = target_lookat
            self._azimuth_rad = target_az
            self._distance = target_dist
        else:
            self._lookat = (1.0 - self.alpha_pos) * self._lookat + self.alpha_pos * target_lookat
            d_az = _wrap_angle(target_az - self._azimuth_rad)
            self._azimuth_rad = _wrap_angle(self._azimuth_rad + self.alpha_yaw * d_az)
            self._distance = (1.0 - self.alpha_pos) * self._distance + self.alpha_pos * target_dist

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = self._lookat
        cam.distance = float(self._distance)
        cam.azimuth = float(np.rad2deg(self._azimuth_rad))
        cam.elevation = self.elevation
        return cam


def _add_scene_capsule(
    scene: mujoco.MjvScene,
    p1: np.ndarray,
    p2: np.ndarray,
    radius: float,
    rgba: np.ndarray,
) -> None:
    """向当前 `MjvScene` 安全注入一根 3D 胶囊连线（超出 maxgeom 自动忽略）。"""
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        rgba.astype(np.float32),
    )
    mujoco.mjv_connector(
        geom,
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        float(radius),
        np.asarray(p1, dtype=np.float64),
        np.asarray(p2, dtype=np.float64),
    )
    scene.ngeom += 1


def _add_scene_arrow(
    scene: mujoco.MjvScene,
    p1: np.ndarray,
    p2: np.ndarray,
    radius: float,
    rgba: np.ndarray,
) -> None:
    """向当前 `MjvScene` 注入一根 3D 方向箭头（用于海浪与海流方向指示）。"""
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        int(mujoco.mjtGeom.mjGEOM_ARROW),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        rgba.astype(np.float32),
    )
    mujoco.mjv_connector(
        geom,
        int(mujoco.mjtGeom.mjGEOM_ARROW),
        float(radius),
        np.asarray(p1, dtype=np.float64),
        np.asarray(p2, dtype=np.float64),
    )
    scene.ngeom += 1


def _add_scene_sphere(
    scene: mujoco.MjvScene,
    pos: np.ndarray,
    radius: float,
    rgba: np.ndarray,
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
        np.array([float(radius), 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        rgba.astype(np.float32),
    )
    scene.ngeom += 1


class DynamicWaveSceneRenderer:
    """带实时物理同步 3D 动态波浪网格、动态海面质感与 3D 航迹叠加的 MuJoCo 离屏渲染器。"""

    def __init__(
        self,
        *,
        width: int = 960,
        height: int = 540,
        grid_nx: int = 144,
        grid_ny: int = 144,
        tex_size: int = 1024,
        x_bounds: tuple[float, float] = (-14.0, 36.0),
        y_bounds: tuple[float, float] = (-14.0, 36.0),
        xml_path: Path | None = None,
        max_geom: int = 4000,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.grid_nx = int(grid_nx)
        self.grid_ny = int(grid_ny)
        self.tex_size = int(tex_size)
        self.x_bounds = (float(x_bounds[0]), float(x_bounds[1]))
        self.y_bounds = (float(y_bounds[0]), float(y_bounds[1]))
        self.xml_path = Path(xml_path) if xml_path is not None else (ASSETS_DIR / "usv_berthing.xml")

        self.model = self._build_render_model()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        # 精确反解编译后动态海面网格的世界坐标与旋转矩阵（彻底免疫 MuJoCo 惯量主轴自动旋转）
        self._wave_mid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MESH, "dyn_wave_mesh")
        self._wave_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "dyn_sea_surface")
        self._wave_tid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXTURE, "dyn_water_tex")
        self._vadr = int(self.model.mesh_vertadr[self._wave_mid])
        self._vnum = int(self.model.mesh_vertnum[self._wave_mid])
        self._nadr = int(self.model.mesh_normaladr[self._wave_mid])
        self._nnum = int(self.model.mesh_normalnum[self._wave_mid])
        self._tadr = int(self.model.tex_adr[self._wave_tid])
        self._tw = int(self.model.tex_width[self._wave_tid])
        self._th = int(self.model.tex_height[self._wave_tid])
        self._tnc = int(self.model.tex_nchannel[self._wave_tid])

        # 编译后 geom 的世界位姿即为 mesh 本地坐标到世界坐标的精确刚体变换
        geom_pos = self.model.geom_pos[self._wave_gid].copy()
        rmat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rmat, self.model.geom_quat[self._wave_gid])
        self._R_g = rmat.reshape(3, 3)  # v_world = geom_pos + v_local @ R_g.T
        self._z_local = self._R_g.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)

        self._v_base_local = self.model.mesh_vert[self._vadr : self._vadr + self._vnum].copy()
        v_world0 = geom_pos[None, :] + self._v_base_local @ self._R_g.T
        self._wx_flat = v_world0[:, 0].copy()
        self._wy_flat = v_world0[:, 1].copy()

        # 外缘 5.0 m 柔和衰减包络：港池核心区保持 100% 物理精确波高，最外缘平滑衔接远海
        dx_edge = np.minimum(self._wx_flat - self.x_bounds[0], self.x_bounds[1] - self._wx_flat)
        dy_edge = np.minimum(self._wy_flat - self.y_bounds[0], self.y_bounds[1] - self._wy_flat)
        self._edge_taper_v = np.clip(np.minimum(dx_edge, dy_edge) / 5.0, 0.0, 1.0)
        self._edge_taper_v = self._edge_taper_v * self._edge_taper_v * (3.0 - 2.0 * self._edge_taper_v)

        # GPU 物理光学海面着色器（1024×1024 Fresnel 反射 + GGX 阳光碎闪 + 44 组多尺度毛细风浪 + 双桨尾流白沫）
        self._ocean_shader = GPUOceanShader(
            tex_width=self._tw,
            tex_height=self._th,
            x_bounds=self.x_bounds,
            y_bounds=self.y_bounds,
        )

        # 船尾左右螺旋桨 visual geom 索引（用于按实际推力平滑旋转螺旋桨视觉细节）
        self._lprop_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_propeller_vis")
        self._rprop_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_propeller_vis")
        self._lprop_q0 = self.model.geom_quat[self._lprop_gid].copy() if self._lprop_gid >= 0 else None
        self._rprop_q0 = self.model.geom_quat[self._rprop_gid].copy() if self._rprop_gid >= 0 else None

        self._scene_opt = mujoco.MjvOption()
        self._scene_opt.geomgroup[:] = False
        self._scene_opt.geomgroup[2] = True  # 仅显示外观视觉层，绝不露出碰撞壳
        self._scene_opt.sitegroup[:] = False

        self._renderer = mujoco.Renderer(
            self.model, height=self.height, width=self.width, max_geom=int(max_geom)
        )
        self._cached_wave_field: WaveCurrentField | None = None
        self._last_mesh_time_ms: int | None = None
        self._closed = False

    def _build_render_model(self) -> mujoco.MjModel:
        """基于原 XML 的只读内存副本构建含动态海面、海底与自然港池光照的渲染模型。"""
        spec = mujoco.MjSpec.from_file(str(self.xml_path))

        # 提升离屏分辨率上限并优化明快清爽的晴朗海港日光与远景雾化
        spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), self.width, 1920)
        spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), self.height, 1080)
        spec.visual.headlight.ambient[:] = [0.26, 0.28, 0.31]
        spec.visual.headlight.diffuse[:] = [0.30, 0.32, 0.35]
        spec.visual.headlight.specular[:] = [0.16, 0.18, 0.20]
        spec.visual.rgba.haze[:] = [0.80, 0.89, 0.96, 1.0]

        # 调整主光源为侧逆/斜侧阳光，使从 -X,-Y 望向码头时 3D 波浪呈现清晰明暗层次与柔和日光反射
        for lt in spec.lights:
            if lt.name == "sun":
                lt.pos[:] = [12.0, 14.0, 13.0]
                lt.dir[:] = [-0.52, -0.58, -0.62]
                lt.diffuse[:] = [0.78, 0.77, 0.73]
                lt.specular[:] = [0.58, 0.60, 0.58]
                lt.castshadow = True
            elif lt.name == "fill_light":
                lt.pos[:] = [-12.0, -10.0, 10.0]
                lt.dir[:] = [0.48, 0.45, -0.75]
                lt.diffuse[:] = [0.30, 0.34, 0.40]
                lt.castshadow = False

        # 删除原静态平面水面与易被波峰穿模遮挡的固定高度目标方片
        for g in list(spec.worldbody.geoms):
            if g.name in ("sea_surface", "berth_target_box"):
                spec.delete(g)

        # 给纯渲染副本的混凝土码头添加细腻海港混凝土微颗粒质感（绝不修改原物理 XML）
        spec.add_texture(
            name="concrete_grain_tex",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
            rgb1=[0.57, 0.59, 0.62],
            random=0.045,
            width=128,
            height=128,
        )
        for mat_s in spec.materials:
            if mat_s.name == "dock_concrete":
                mat_s.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "concrete_grain_tex"
                mat_s.texrepeat[:] = [3.0, 3.0]
                mat_s.texuniform = True
                mat_s.rgba[:] = [1.0, 1.0, 1.0, 1.0]
                mat_s.specular = 0.08
                mat_s.shininess = 0.08

        # 拼接 4 块严格位于动态波面外缘之外的远海裙边（顶面 z = 0），精准匹配动态海面外缘实测亮度
        hr, hg, hb = (
            (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)
            for c in HORIZON_OCEAN_RGB
        )
        spec.add_material(
            name="far_ocean_mat",
            rgba=[hr * 0.58, hg * 0.58, hb * 0.58, 1.0],
            emission=0.52,
            specular=0.02,
            shininess=0.08,
        )
        xb0, xb1 = self.x_bounds
        yb0, yb1 = self.y_bounds
        cx_w = 0.5 * (xb0 + xb1)
        cy_w = 0.5 * (yb0 + yb1)
        hx_w = 0.5 * (xb1 - xb0)
        hy_w = 0.5 * (yb1 - yb0)
        ext = 90.0
        skirts = [
            ("far_ocean_east", [xb1 + ext, cy_w, -0.05], [ext, hy_w + 2.0 * ext, 0.05]),
            ("far_ocean_west", [xb0 - ext, cy_w, -0.05], [ext, hy_w + 2.0 * ext, 0.05]),
            ("far_ocean_north", [cx_w, yb1 + ext, -0.05], [hx_w + 0.1, ext, 0.05]),
            ("far_ocean_south", [cx_w, yb0 - ext, -0.05], [hx_w + 0.1, ext, 0.05]),
        ]
        for s_name, s_pos, s_size in skirts:
            spec.worldbody.add_geom(
                name=s_name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=s_pos,
                size=s_size,
                group=2,
                contype=0,
                conaffinity=0,
                material="far_ocean_mat",
            )
        # 港池深海底板（采用真实近岸浑浊水体光学吸收深青底色 + 温和自发光，彻底消除水底“漂浮黑影”假象）
        spec.add_material(
            name="seabed_mat",
            rgba=[0.02, 0.08, 0.12, 1.0],
            emission=0.55,
            specular=0.0,
            shininess=0.0,
        )
        spec.worldbody.add_geom(
            name="harbor_seabed",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[cx_w, cy_w, -2.2],
            size=[hx_w + 2.0, hy_w + 2.0, 0.05],
            group=2,
            contype=0,
            conaffinity=0,
            material="seabed_mat",
        )

        # 构造局部居中网格，再由 geom pos 平移到港池中心，保证坐标精确干净
        cx = 0.5 * (self.x_bounds[0] + self.x_bounds[1])
        cy = 0.5 * (self.y_bounds[0] + self.y_bounds[1])
        hx = 0.5 * (self.x_bounds[1] - self.x_bounds[0])
        hy = 0.5 * (self.y_bounds[1] - self.y_bounds[0])

        nx, ny = self.grid_nx, self.grid_ny
        xs_loc = np.linspace(-hx, hx, nx, dtype=np.float64)
        ys_loc = np.linspace(-hy, hy, ny, dtype=np.float64)
        XX_loc, YY_loc = np.meshgrid(xs_loc, ys_loc, indexing="xy")  # (ny, nx)
        verts = np.stack([XX_loc, YY_loc, np.zeros_like(XX_loc)], axis=-1).reshape(-1, 3)
        normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (nx * ny, 1))

        # MuJoCo 2D 纹理坐标：u 沿 X 递增、v 沿 Y 递增，与 meshgrid(indexing='ij') 行列严格对齐（不可翻转为 1-v）
        u = np.linspace(0.0, 1.0, nx, dtype=np.float64)
        v = np.linspace(0.0, 1.0, ny, dtype=np.float64)
        UU, VV = np.meshgrid(u, v, indexing="xy")
        texcoords = np.stack([UU, VV], axis=-1).reshape(-1, 2)

        ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="xy")
        v0 = (jj * nx + ii).ravel()
        v1 = v0 + 1
        v2 = v0 + nx
        v3 = v2 + 1
        faces = np.concatenate(
            [np.stack([v0, v1, v3], axis=-1), np.stack([v0, v3, v2], axis=-1)],
            axis=0,
        )

        spec.add_mesh(
            name="dyn_wave_mesh",
            uservert=verts.ravel().tolist(),
            usernormal=normals.ravel().tolist(),
            usertexcoord=texcoords.ravel().tolist(),
            userface=faces.ravel().tolist(),
            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )

        spec.add_texture(
            name="dyn_water_tex",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
            rgb1=[0.08, 0.24, 0.34],
            width=self.tex_size,
            height=self.tex_size,
        )
        # 采用高自发光权重直接呈现 512×512 GPU 逐像素物理 Fresnel + GGX 阳光碎闪贴图，
        # 避免 MuJoCo 逐顶点粗糙 Gouraud 着色把高频波光洗糊；保留 0.90 半透以隐约显现船底与螺旋桨
        mat = spec.add_material(
            name="dyn_water_mat",
            rgba=[1.0, 1.0, 1.0, 0.90],
            emission=0.86,
            reflectance=0.04,
            shininess=0.35,
            specular=0.12,
        )
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "dyn_water_tex"

        spec.worldbody.add_geom(
            name="dyn_sea_surface",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="dyn_wave_mesh",
            pos=[cx, cy, 0.0],
            group=2,
            contype=0,
            conaffinity=0,
            material="dyn_water_mat",
        )

        return spec.compile()

    def update_wave_surface(
        self,
        wave_field: WaveCurrentField | None,
        sim_time_s: float,
        *,
        camera_pos_world: np.ndarray | None = None,
        qpos: np.ndarray | None = None,
        trail_xy: np.ndarray | None = None,
        thrust_lr: tuple[float, float] = (0.0, 0.0),
        force: bool = False,
    ) -> None:
        """按物理波浪场实时更新 3D 动态海面网格与 1024×1024 GPU 物理光学海面贴图。"""
        time_ms = int(round(float(sim_time_s) * 1000.0))
        if force or self._cached_wave_field is not wave_field or self._last_mesh_time_ms != time_ms:
            self._cached_wave_field = wave_field
            self._last_mesh_time_ms = time_ms
            eta_v, dx_v, dy_v = evaluate_wave_surface_and_grad(
                wave_field, self._wx_flat, self._wy_flat, sim_time_s
            )
            eta_v = eta_v * self._edge_taper_v
            dx_v = dx_v * self._edge_taper_v
            dy_v = dy_v * self._edge_taper_v
            self.model.mesh_vert[self._vadr : self._vadr + self._vnum] = (
                self._v_base_local + eta_v[:, None] * self._z_local[None, :]
            )
            if self._nnum == self._vnum:
                inv_len = 1.0 / np.sqrt(dx_v * dx_v + dy_v * dy_v + 1.0)
                n_world = np.stack([-dx_v * inv_len, -dy_v * inv_len, inv_len], axis=-1)
                self.model.mesh_normal[self._nadr : self._nadr + self._nnum] = n_world @ self._R_g
            mujoco.mjr_uploadMesh(self.model, self._renderer._mjr_context, self._wave_mid)

        # 使用 GPU 物理光学着色器生成 1024×1024 高清 Fresnel + GGX 阳光碎闪 + 双桨白沫贴图
        cam_p = (
            np.asarray(camera_pos_world, dtype=np.float64)
            if camera_pos_world is not None
            else np.array([-10.0, -7.0, 6.0], dtype=np.float64)
        )
        rgb_u8 = self._ocean_shader.render_ocean_texture(
            wave_field,
            sim_time_s,
            cam_p,
            qpos=qpos,
            trail_xy=trail_xy,
            thrust_lr=thrust_lr,
        )
        if self._tnc == 3:
            self.model.tex_data[self._tadr : self._tadr + self._tw * self._th * 3] = rgb_u8.ravel()
        else:
            rgba = np.empty((self._th, self._tw, 4), dtype=np.uint8)
            rgba[..., :3] = rgb_u8
            rgba[..., 3] = 255
            self.model.tex_data[self._tadr : self._tadr + self._tw * self._th * 4] = rgba.ravel()
        mujoco.mjr_uploadTexture(self.model, self._renderer._mjr_context, self._wave_tid)

    def _inject_overlays(
        self,
        *,
        wave_field: WaveCurrentField | None,
        sim_time_s: float,
        trail_xy: np.ndarray | None,
        trail_color_hex: str | None,
        show_berth_guide: bool,
        berthed_ok: bool,
        show_env_arrows: bool,
    ) -> None:
        scene = self._renderer.scene

        def _z_at(x: float, y: float, offset: float) -> float:
            if wave_field is None or not wave_field.active:
                return float(offset)
            return float(wave_field.surface_elevation(x, y, sim_time_s)) + float(offset)

        # 1. 贴合波面起伏的柔性泊位目标引导框（2.4 m x 1.6 m）与中心准星
        if show_berth_guide:
            guide_rgba = (
                np.array([0.24, 0.78, 1.00, 0.92], dtype=np.float32)
                if berthed_ok
                else np.array([0.20, 0.90, 0.56, 0.88], dtype=np.float32)
            )
            corners = [(-1.20, -0.80), (1.20, -0.80), (1.20, 0.80), (-1.20, 0.80)]
            for idx in range(4):
                x0, y0 = corners[idx]
                x1, y1 = corners[(idx + 1) % 4]
                n_seg = 4
                for s_i in range(n_seg):
                    a0 = s_i / n_seg
                    a1 = (s_i + 1) / n_seg
                    px0, py0 = x0 + (x1 - x0) * a0, y0 + (y1 - y0) * a0
                    px1, py1 = x0 + (x1 - x0) * a1, y0 + (y1 - y0) * a1
                    _add_scene_capsule(
                        scene,
                        np.array([px0, py0, _z_at(px0, py0, 0.042)]),
                        np.array([px1, py1, _z_at(px1, py1, 0.042)]),
                        radius=0.032,
                        rgba=guide_rgba,
                    )
            c_z = _z_at(0.0, 0.0, 0.046)
            _add_scene_capsule(
                scene,
                np.array([-0.26, 0.0, c_z]),
                np.array([0.26, 0.0, c_z]),
                radius=0.022,
                rgba=guide_rgba,
            )
            _add_scene_capsule(
                scene,
                np.array([0.0, -0.26, c_z]),
                np.array([0.0, 0.26, c_z]),
                radius=0.022,
                rgba=guide_rgba,
            )

        # 2. MuJoCo 科研仿真风格精简虚线轨迹标示（仅作工程仿真航迹参考，绝不做成粗圆柱假尾迹）
        if trail_xy is not None and len(trail_xy) >= 2 and trail_color_hex:
            pts = np.asarray(trail_xy, dtype=np.float64)
            stride = max(1, len(pts) // 90)
            sub = pts[::stride]
            if not np.allclose(sub[-1], pts[-1]):
                sub = np.vstack([sub, pts[-1:]])
            if wave_field is not None and wave_field.active:
                zs = np.asarray(
                    wave_field.surface_elevation(sub[:, 0], sub[:, 1], sim_time_s),
                    dtype=np.float64,
                ) + 0.055
            else:
                zs = np.full(len(sub), 0.055, dtype=np.float64)

            raw_rgba = hex_to_rgba(trail_color_hex, 1.0)
            lifted_rgb = np.clip(0.68 * raw_rgba[:3] + 0.32 * np.array([1.0, 1.0, 1.0], dtype=np.float32), 0.0, 1.0)
            n_pts = len(sub)
            for i in range(0, n_pts - 1, 2):
                p1 = np.array([sub[i, 0], sub[i, 1], zs[i]], dtype=np.float64)
                p2 = np.array([sub[i + 1, 0], sub[i + 1, 1], zs[i + 1]], dtype=np.float64)
                if np.linalg.norm(p2 - p1) < 1e-4:
                    continue
                frac = (i + 1) / max(1, n_pts - 1)
                seg_rgba = np.array(
                    [lifted_rgb[0], lifted_rgb[1], lifted_rgb[2], float(0.42 + 0.42 * frac)],
                    dtype=np.float32,
                )
                _add_scene_capsule(scene, p1, p2, radius=0.022, rgba=seg_rgba)
            _add_scene_sphere(
                scene,
                np.array([sub[0, 0], sub[0, 1], zs[0] + 0.015], dtype=np.float64),
                radius=0.065,
                rgba=np.array([0.96, 0.98, 1.0, 0.85], dtype=np.float32),
            )

        # 3. 港池空旷角落的波浪传播主方向 3D 指示箭头（克制半透，不抢船体焦点）
        if show_env_arrows and wave_field is not None and wave_field.active:
            ax0, ay0 = -6.2, 3.6
            az0 = _z_at(ax0, ay0, 0.14)
            wdir = float(wave_field.sample.wave_dir_rad)
            length = 1.35
            ax1 = ax0 + length * float(np.cos(wdir))
            ay1 = ay0 + length * float(np.sin(wdir))
            _add_scene_arrow(
                scene,
                np.array([ax0, ay0, az0]),
                np.array([ax1, ay1, az0]),
                radius=0.045,
                rgba=np.array([0.86, 0.95, 1.0, 0.72], dtype=np.float32),
            )

    def render_frame(
        self,
        qpos: np.ndarray,
        *,
        camera: mujoco.MjvCamera | str,
        wave_field: WaveCurrentField | None = None,
        sim_time_s: float = 0.0,
        trail_xy: np.ndarray | None = None,
        trail_color_hex: str | None = None,
        show_berth_guide: bool = True,
        berthed_ok: bool = False,
        show_env_arrows: bool = False,
        thrust_lr: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        """渲染单帧 3D 物理同步动态波浪图像，返回 (H, W, 3) uint8 RGB 数组。"""
        cam_pos = (
            camera_world_position(camera)
            if isinstance(camera, mujoco.MjvCamera)
            else np.array([-11.5, -8.5, 6.8], dtype=np.float64)
        )
        self.update_wave_surface(
            wave_field,
            sim_time_s,
            camera_pos_world=cam_pos,
            qpos=qpos,
            trail_xy=trail_xy,
            thrust_lr=thrust_lr,
        )

        # 旋转双桨视觉细节（纯外观微调，不影响物理）
        if self._lprop_gid >= 0 and self._lprop_q0 is not None:
            ang_l = float(sim_time_s) * (4.0 + 0.12 * float(thrust_lr[0]))
            q_spin_l = np.array([np.cos(0.5 * ang_l), np.sin(0.5 * ang_l), 0.0, 0.0], dtype=np.float64)
            mujoco.mju_mulQuat(self.model.geom_quat[self._lprop_gid], self._lprop_q0, q_spin_l)
        if self._rprop_gid >= 0 and self._rprop_q0 is not None:
            ang_r = float(sim_time_s) * (4.0 + 0.12 * float(thrust_lr[1]))
            q_spin_r = np.array([np.cos(0.5 * ang_r), -np.sin(0.5 * ang_r), 0.0, 0.0], dtype=np.float64)
            mujoco.mju_mulQuat(self.model.geom_quat[self._rprop_gid], self._rprop_q0, q_spin_r)

        self.data.qpos[:7] = np.asarray(qpos, dtype=np.float64)[:7]
        mujoco.mj_forward(self.model, self.data)
        self._renderer.update_scene(self.data, camera=camera, scene_option=self._scene_opt)
        self._inject_overlays(
            wave_field=wave_field,
            sim_time_s=sim_time_s,
            trail_xy=trail_xy,
            trail_color_hex=trail_color_hex,
            show_berth_guide=show_berth_guide,
            berthed_ok=berthed_ok,
            show_env_arrows=show_env_arrows,
        )
        return self._renderer.render().copy()

    def close(self) -> None:
        if not self._closed:
            self._renderer.close()
            self._closed = True

    def __enter__(self) -> DynamicWaveSceneRenderer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
