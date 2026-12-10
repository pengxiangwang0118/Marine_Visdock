"""生成双体海漂垃圾清洁船的 MuJoCo 网格：钝圆双浮筒、船尾中空导流罩、三叶螺旋桨与穿孔金属贴图。

坐标约定（MuJoCo 标准 FLU）：
  +X 朝船头（前进方向），-X 朝船尾，+Y 朝左舷，-Y 朝右舷，+Z 朝上（水线 z = 0）。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from marine_visdock import ASSETS_DIR


def pontoon_planform_2d(
    half_width: float = 0.145,
    x_stern: float = -1.00,
    x_taper_start: float = 0.50,
    x_bow: float = 1.00,
    nose_half_width_ratio: float = 0.34,
    n_arc: int = 6,
) -> np.ndarray:
    """生成单个浮筒的 2D 俯视轮廓点（逆时针 CCW，严格凸多边形）。"""
    w = half_width
    w_nose = w * nose_half_width_ratio

    ts = np.linspace(0.0, 1.0, n_arc + 1)
    angles = ts * (np.pi / 2.0)
    bow_x = x_taper_start + (x_bow - x_taper_start) * np.sin(angles)
    bow_y = w_nose + (w - w_nose) * np.cos(angles)

    pts: list[tuple[float, float]] = [(x_stern, -w)]
    for x, y in zip(bow_x, -bow_y):
        pts.append((float(x), float(y)))
    for x, y in zip(bow_x[::-1], bow_y[::-1]):
        pts.append((float(x), float(y)))
    pts.append((x_stern, w))

    cleaned: list[tuple[float, float]] = []
    for p in pts:
        if not cleaned or np.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 1e-6:
            cleaned.append(p)
    return np.asarray(cleaned, dtype=np.float64)


def extrude_convex_prism(
    poly_xy: np.ndarray,
    z_bottom: float,
    z_top: float,
    bottom_scale_xy: tuple[float, float] = (1.0, 1.0),
    top_scale_xy: tuple[float, float] = (1.0, 1.0),
    bow_keel_rise: float = 0.0,
) -> trimesh.Trimesh:
    """将 2D 凸多边形沿 Z 轴拉伸为封闭水密凸包网格，可选底部船首微翘。"""
    n = len(poly_xy)
    x_min, x_max = float(poly_xy[:, 0].min()), float(poly_xy[:, 0].max())
    span_x = max(x_max - x_min, 1e-6)

    bottom_verts = np.zeros((n, 3), dtype=np.float64)
    top_verts = np.zeros((n, 3), dtype=np.float64)

    for i, (x, y) in enumerate(poly_xy):
        bow_frac = max(0.0, (x - (x_min + 0.65 * span_x)) / (0.35 * span_x))
        z_b = z_bottom + bow_keel_rise * (bow_frac**1.8)
        bottom_verts[i] = [x * bottom_scale_xy[0], y * bottom_scale_xy[1], z_b]
        top_verts[i] = [x * top_scale_xy[0], y * top_scale_xy[1], z_top]

    all_verts = np.vstack([bottom_verts, top_verts])
    mesh = trimesh.Trimesh(vertices=all_verts).convex_hull
    mesh.fix_normals()
    assert mesh.is_watertight and mesh.volume > 0
    return mesh


def build_aft_cowling_mesh() -> trimesh.Trimesh:
    """生成浮筒中后部斜坡抬高的白色设备舱罩（贴合实拍图侧面轮廓）。"""
    profile_xz = np.array(
        [
            [0.34, 0.250],
            [0.10, 0.335],
            [-0.12, 0.390],
            [-0.95, 0.390],
            [-0.95, 0.250],
        ],
        dtype=np.float64,
    )
    hw_base = 0.132
    hw_top = 0.118

    verts = []
    for x, z in profile_xz:
        hw = hw_top if z > 0.34 else hw_base
        verts.append([x, -hw, z])
        verts.append([x, hw, z])
    mesh = trimesh.Trimesh(vertices=np.asarray(verts)).convex_hull
    mesh.fix_normals()
    assert mesh.is_watertight and mesh.volume > 0
    return mesh


def build_outboard_cowl_mesh() -> trimesh.Trimesh:
    """生成船尾舷外/电动推进器顶部流线型电机舱外壳（局部原点位于挂架上方）。"""
    # 类似实拍图 2 船尾可见的紧凑流线型尾电机罩，长 ~0.18 m、宽 ~0.11 m、高 ~0.11 m
    verts = np.array(
        [
            # 底部轮廓 (z = -0.045)
            [0.065, -0.048, -0.045],
            [0.065, 0.048, -0.045],
            [-0.085, -0.042, -0.045],
            [-0.085, 0.042, -0.045],
            # 中部最宽肩线 (z = 0.005)
            [0.085, -0.056, 0.005],
            [0.085, 0.056, 0.005],
            [-0.095, -0.050, 0.005],
            [-0.095, 0.050, 0.005],
            # 顶部圆滑斜背 (z = 0.060 前略高、后微收)
            [0.050, -0.040, 0.062],
            [0.050, 0.040, 0.062],
            [-0.065, -0.034, 0.050],
            [-0.065, 0.034, 0.050],
        ],
        dtype=np.float64,
    )
    mesh = trimesh.Trimesh(vertices=verts).convex_hull
    mesh.fix_normals()
    assert mesh.is_watertight and mesh.volume > 0
    return mesh


def build_hollow_thruster_nozzle(
    r_inner: float = 0.072,
    r_outer: float = 0.082,
    length: float = 0.078,
    n_seg: int = 32,
) -> trimesh.Trimesh:
    """生成中空环形推进器导流护罩（轴线沿 X 轴，透过环孔可清晰看到内部三叶螺旋桨）。"""
    # 沿轴向 X（从 -length/2 到 +length/2）构建带轻微入口倒角的环形剖面
    hx = 0.5 * length
    profile_xr = [
        (-hx, r_inner + 0.002),
        (-hx + 0.008, r_inner),
        (hx - 0.010, r_inner),
        (hx, r_inner + 0.004),
        (hx, r_outer),
        (-hx + 0.006, r_outer - 0.001),
        (-hx, r_outer - 0.004),
    ]
    m = len(profile_xr)
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)

    verts = []
    for ang in angles:
        ca, sa = np.cos(ang), np.sin(ang)
        for px, pr in profile_xr:
            verts.append([px, pr * ca, pr * sa])
    verts_arr = np.asarray(verts, dtype=np.float64)

    faces = []
    for i in range(n_seg):
        i_next = (i + 1) % n_seg
        base_a = i * m
        base_b = i_next * m
        for j in range(m):
            j_next = (j + 1) % m
            v00 = base_a + j
            v01 = base_a + j_next
            v10 = base_b + j
            v11 = base_b + j_next
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])

    mesh = trimesh.Trimesh(vertices=verts_arr, faces=np.asarray(faces, dtype=np.int64))
    mesh.fix_normals()
    assert mesh.is_watertight and mesh.volume > 0
    return mesh


def build_three_blade_propeller(
    r_hub: float = 0.020,
    r_tip: float = 0.068,
    n_blades: int = 3,
    pitch_deg: float = 34.0,
) -> trimesh.Trimesh:
    """生成三叶倾斜船用螺旋桨（轴线沿 X 轴，桨毂 + 导流锥帽 + 3 片扭转桨叶）。"""
    parts: list[trimesh.Trimesh] = []

    # 1. 中央圆柱桨毂（沿 X 轴）
    hub = trimesh.creation.cylinder(radius=r_hub, height=0.036, sections=24)
    rot_z_to_x = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0.0, 1.0, 0.0])
    hub.apply_transform(rot_z_to_x)
    parts.append(hub)

    # 2. 尾部流线导流锥帽（朝 -X 方向收尖）
    cone = trimesh.creation.cone(radius=r_hub, height=0.026, sections=24)
    rot_cone = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [0.0, 1.0, 0.0])
    cone.apply_transform(rot_cone)
    cone.apply_translation([-0.018, 0.0, 0.0])
    parts.append(cone)

    # 3. 三片带螺距角与叶宽展向变化的船用桨叶（沿径向 +Z 构造后绕 X 旋转 120° 阵列）
    radii = np.array([r_hub * 0.78, 0.030, 0.044, 0.058, r_tip])
    half_chords = np.array([0.0085, 0.0155, 0.0205, 0.0180, 0.0075])
    half_thicks = np.array([0.0040, 0.0032, 0.0025, 0.0020, 0.0014])
    pitches = np.deg2rad(np.array([44.0, 38.0, pitch_deg, 28.0, 22.0]))

    # 构造单片桨叶的 4 点截面环（椭圆/菱形翼型），保证严格封闭水密
    blade_verts = []
    for r, hc, ht, beta in zip(radii, half_chords, half_thicks, pitches):
        # 局部翼型在 (chord, thick) 平面，按螺距角 beta 旋转进 (x, y) 平面
        cb, sb = np.cos(beta), np.sin(beta)
        local_ring = [
            (hc, 0.0),      # 前缘
            (0.0, ht),      # 吸力面
            (-hc, 0.0),     # 后缘
            (0.0, -ht),     # 压力面
        ]
        for lc, lt in local_ring:
            px = lc * sb - lt * cb
            py = lc * cb + lt * sb
            blade_verts.append([px, py, r])

    blade_verts_arr = np.asarray(blade_verts, dtype=np.float64)
    n_sec = len(radii)
    blade_faces = []
    for s in range(n_sec - 1):
        b0 = s * 4
        b1 = (s + 1) * 4
        for k in range(4):
            kn = (k + 1) % 4
            blade_faces.append([b0 + k, b0 + kn, b1 + kn])
            blade_faces.append([b0 + k, b1 + kn, b1 + k])
    # 封闭叶根与叶梢端面
    blade_faces.append([0, 2, 1])
    blade_faces.append([0, 3, 2])
    top = (n_sec - 1) * 4
    blade_faces.append([top + 0, top + 1, top + 2])
    blade_faces.append([top + 0, top + 2, top + 3])

    base_blade = trimesh.Trimesh(vertices=blade_verts_arr, faces=np.asarray(blade_faces, dtype=np.int64))
    base_blade.fix_normals()

    for b in range(n_blades):
        blade = base_blade.copy()
        rot_b = trimesh.transformations.rotation_matrix(b * (2.0 * np.pi / n_blades), [1.0, 0.0, 0.0])
        blade.apply_transform(rot_b)
        parts.append(blade)

    prop = trimesh.util.concatenate(parts)
    prop.fix_normals()
    return prop


def generate_perforated_metal_texture(out_path: Path, size: int = 256) -> None:
    """生成带整齐圆孔阵列的拉丝金属贴图，用于船首八字导流收集板。"""
    img = Image.new("RGB", (size, size), (195, 202, 210))
    draw = ImageDraw.Draw(img)

    for y in range(0, size, 4):
        shade = 188 + ((y // 4) % 3) * 6
        draw.line([(0, y), (size, y)], fill=(shade, shade + 4, shade + 8), width=2)

    step = 28
    radius = 8
    for cy in range(step // 2, size, step):
        for cx in range(step // 2, size, step):
            draw.ellipse(
                [(cx - radius, cy - radius), (cx + radius, cy + radius)],
                fill=(32, 38, 46),
                outline=(110, 116, 124),
                width=1,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> None:
    meshes_dir = ASSETS_DIR / "meshes"
    textures_dir = ASSETS_DIR / "textures"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    textures_dir.mkdir(parents=True, exist_ok=True)

    # 1. 简化凸包碰撞体（严格 28 顶点，完美贴合钝圆船首与平直船舷，z 覆盖 6-DOF 护舷接触带）
    poly_col = pontoon_planform_2d(half_width=0.145, x_stern=-1.00, x_taper_start=0.50, x_bow=1.00, n_arc=5)
    pontoon_col = extrude_convex_prism(poly_col, z_bottom=-0.10, z_top=0.260)

    # 2. 浮筒分层外观网格
    poly_vis = pontoon_planform_2d(half_width=0.145, x_stern=-1.00, x_taper_start=0.50, x_bow=1.00, n_arc=10)
    poly_rub = pontoon_planform_2d(half_width=0.150, x_stern=-1.004, x_taper_start=0.50, x_bow=1.004, n_arc=10)

    pontoon_bottom = extrude_convex_prism(
        poly_vis,
        z_bottom=-0.10,
        z_top=0.055,
        bottom_scale_xy=(0.985, 0.90),
        bow_keel_rise=0.045,
    )
    pontoon_rubrail = extrude_convex_prism(poly_rub, z_bottom=0.052, z_top=0.090)
    pontoon_upper = extrude_convex_prism(poly_vis, z_bottom=0.088, z_top=0.255)
    pontoon_cowling = build_aft_cowling_mesh()

    # 3. 船尾电机舱罩 + 中空导流护罩 + 三叶船用螺旋桨
    outboard_cowl = build_outboard_cowl_mesh()
    thruster_nozzle = build_hollow_thruster_nozzle()
    propeller_3blade = build_three_blade_propeller()

    outputs: dict[str, trimesh.Trimesh] = {
        "pontoon_collision.stl": pontoon_col,
        "pontoon_bottom_red.stl": pontoon_bottom,
        "pontoon_rubrail_black.stl": pontoon_rubrail,
        "pontoon_upper_white.stl": pontoon_upper,
        "pontoon_aft_cowling_white.stl": pontoon_cowling,
        "outboard_cowl.stl": outboard_cowl,
        "thruster_nozzle.stl": thruster_nozzle,
        "propeller_3blade.stl": propeller_3blade,
    }

    for fname, mesh in outputs.items():
        out_file = meshes_dir / fname
        mesh.export(out_file)
        dims = mesh.bounds[1] - mesh.bounds[0]
        print(
            f"[OK] {fname:32s} | verts={len(mesh.vertices):3d} | faces={len(mesh.faces):3d} "
            f"| dims=({dims[0]:.3f}, {dims[1]:.3f}, {dims[2]:.3f}) m | watertight={mesh.is_watertight}"
        )

    tex_path = textures_dir / "perforated_metal.png"
    generate_perforated_metal_texture(tex_path)
    print(f"[OK] Generated texture: {tex_path}")


if __name__ == "__main__":
    main()
