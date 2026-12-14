"""离屏渲染 6-DOF 双体海漂垃圾清洁船的高清预览图（含船尾电机舱与三叶螺旋桨特写）。

输出 3 张 1600x900 (16:9) 高清 PNG 到指定目录：
  1. preview_01_stern_propulsion.png   — 船尾推进器总成特写（水中后侧 3/4 + 无水面遮挡精细特写）
  2. preview_02_visual_4views.png      — 清洁船完整外观四视图（正前、前侧 3/4、后侧 3/4、正俯视）
  3. preview_03_6dof_collision_pose.png — 6-DOF 模拟横摇/纵摇姿态 + 碰撞骨架叠合对照
"""

from __future__ import annotations

import argparse
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import marine_visdock


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _euler_xyz_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """将欧拉角 (roll, pitch, yaw) 转换为 MuJoCo [qw, qx, qy, qz] 单位四元数。"""
    cr, sr = np.cos(roll / 2.0), np.sin(roll / 2.0)
    cp, sp = np.cos(pitch / 2.0), np.sin(pitch / 2.0)
    cy, sy = np.cos(yaw / 2.0), np.sin(yaw / 2.0)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _make_cam(lookat: list[float], distance: float, azimuth: float, elevation: float) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def _render_panel(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    cam: mujoco.MjvCamera,
    show_visual: bool = True,
    show_collision: bool = False,
    show_sites: bool = False,
    transparent: bool = False,
) -> np.ndarray:
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = False
    opt.geomgroup[2] = show_visual
    opt.geomgroup[3] = show_collision
    opt.sitegroup[:] = False
    opt.sitegroup[4] = show_sites
    opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = transparent

    renderer.update_scene(data, camera=cam, scene_option=opt)
    return renderer.render().copy()


def _draw_label(img: Image.Image, text: str, font: ImageFont.ImageFont) -> None:
    draw = ImageDraw.Draw(img, "RGBA")
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 12, 7
    draw.rounded_rectangle(
        [(12, 12), (12 + tw + 2 * pad_x, 12 + th + 2 * pad_y)],
        radius=8,
        fill=(15, 23, 36, 205),
    )
    draw.text((12 + pad_x, 12 + pad_y - 1), text, fill=(248, 250, 252, 255), font=font)


def render_previews(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = marine_visdock.ASSETS_DIR / "usv_berthing.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    sea_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "sea_surface")

    bx, by, bz = -7.5, -2.0, 0.14
    data.qpos[:] = [bx, by, 0.0, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    font_quad = _load_font(18)
    font_half = _load_font(19)
    saved: list[Path] = []

    # ===== 图 1: 船尾电机舱与三叶螺旋桨高清特写 (1600x900, 左右并排) =====
    with mujoco.Renderer(model, height=900, width=800) as r_half:
        # 左图：正常水上后侧 3/4 视角（看得到上电机舱、立柱以及半透明水面下的双桨）
        stern_water = _render_panel(
            r_half,
            data,
            _make_cam([bx - 0.88, by, 0.10], 1.75, 28.0, -18.0),
            show_visual=True,
            show_collision=False,
        )

        # 右图：干船坞无水面遮挡特写（临时隐藏水面平面，清楚验收中空护罩、三叶铜桨、鱼雷电机舱与上电机罩）
        orig_sea_group = int(model.geom_group[sea_gid])
        model.geom_group[sea_gid] = 5  # 暂时移到隐藏组，仅用于无水遮挡检查水下螺旋桨
        stern_dry = _render_panel(
            r_half,
            data,
            _make_cam([bx - 1.04, by - 0.12, 0.05], 1.15, 24.0, -8.0),
            show_visual=True,
            show_collision=False,
        )
        model.geom_group[sea_gid] = orig_sea_group

    canvas1 = Image.new("RGB", (1600, 900), (18, 24, 34))
    c1_l = Image.fromarray(stern_water)
    c1_r = Image.fromarray(stern_dry)
    _draw_label(c1_l, "左：水上后侧特写（双尾电机舱罩 + 挂架立柱 + 半透水下双桨）", font_half)
    _draw_label(c1_r, "右：去水线结构特写（鱼雷水下电机舱 + 中空导流罩 + 3叶倾斜铜桨）", font_half)
    canvas1.paste(c1_l, (0, 0))
    canvas1.paste(c1_r, (800, 0))
    ImageDraw.Draw(canvas1).line([(800, 0), (800, 900)], fill=(230, 236, 245), width=2)
    p1 = out_dir / "preview_01_stern_propulsion.png"
    canvas1.save(p1)
    saved.append(p1)

    # ===== 图 2: 清洁船完整外观四视图 (1600x900, 2x2) =====
    with mujoco.Renderer(model, height=450, width=800) as r_quad:
        panels = [
            (
                _render_panel(r_quad, data, _make_cam([bx + 0.05, by, bz + 0.04], 2.55, 180.0, -14.0)),
                "1. 正前方视角（双钝圆浮筒 + 斜坡刮板履带 + 穿孔导流口）",
            ),
            (
                _render_panel(r_quad, data, _make_cam([bx - 0.02, by, bz + 0.04], 2.95, 142.0, -18.0)),
                "2. 前侧 3/4 视角（砖红船底 + 黑边条 + 白船身 + 船尾电机舱）",
            ),
            (
                _render_panel(r_quad, data, _make_cam([bx - 0.12, by, bz + 0.04], 2.80, 35.0, -20.0)),
                "3. 后侧 3/4 视角（尾部垃圾舱 + 双尾电机舱 + 双螺旋桨）",
            ),
            (
                _render_panel(r_quad, data, _make_cam([bx - 0.04, by, bz], 3.25, 90.0, -89.0)),
                "4. 正俯视轮廓（2.00 m × 1.08 m，含船尾双推进器总成）",
            ),
        ]

    canvas2 = Image.new("RGB", (1600, 900), (18, 24, 34))
    coords_2x2 = [(0, 0), (800, 0), (0, 450), (800, 450)]
    for (arr, title), (ox, oy) in zip(panels, coords_2x2):
        tile = Image.fromarray(arr)
        _draw_label(tile, title, font_quad)
        canvas2.paste(tile, (ox, oy))
    d2 = ImageDraw.Draw(canvas2)
    d2.line([(800, 0), (800, 900)], fill=(230, 236, 245), width=2)
    d2.line([(0, 450), (1600, 450)], fill=(230, 236, 245), width=2)
    p2 = out_dir / "preview_02_visual_4views.png"
    canvas2.save(p2)
    saved.append(p2)

    # ===== 图 3: 6-DOF 浪中横摇/纵摇示范 + 泊位碰撞壳检查 (1600x900) =====
    with mujoco.Renderer(model, height=900, width=800) as r_6dof:
        # 左图：展示 6-DOF 自由度能力（模拟波浪中垂荡 +0.05m、横摇 10°、纵摇 -6° 真实姿态）
        q_wave = _euler_xyz_to_quat(np.deg2rad(10.0), np.deg2rad(-6.0), np.deg2rad(12.0))
        data.qpos[:] = [bx, by, 0.05, q_wave[0], q_wave[1], q_wave[2], q_wave[3]]
        mujoco.mj_forward(model, data)
        wave_pose_arr = _render_panel(
            r_6dof,
            data,
            _make_cam([bx - 0.05, by, 0.18], 3.10, 148.0, -16.0),
            show_visual=True,
            show_collision=False,
        )

        # 右图：泊位内 6-DOF 碰撞层透视核验（船在泊位中心 + 护舷加厚缓冲带）
        key_berthed = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "berthed_center")
        mujoco.mj_resetDataKeyframe(model, data, key_berthed)
        mujoco.mj_forward(model, data)
        berth_col_arr = _render_panel(
            r_6dof,
            data,
            _make_cam([0.05, 0.0, 0.16], 5.6, 138.0, -38.0),
            show_visual=True,
            show_collision=True,
            show_sites=False,
            transparent=True,
        )

    canvas3 = Image.new("RGB", (1600, 900), (18, 24, 34))
    c3_l = Image.fromarray(wave_pose_arr)
    c3_r = Image.fromarray(berth_col_arr)
    _draw_label(c3_l, "左：6-DOF 姿态示范（模拟波浪垂荡 +5cm / 横摇 10° / 纵摇 6°）", font_half)
    _draw_label(c3_r, "右：泊位碰撞透视（加粗护舷缓冲带覆盖 6-DOF 上下起伏区间）", font_half)
    canvas3.paste(c3_l, (0, 0))
    canvas3.paste(c3_r, (800, 0))
    ImageDraw.Draw(canvas3).line([(800, 0), (800, 900)], fill=(230, 236, 245), width=2)
    p3 = out_dir / "preview_03_6dof_collision_pose.png"
    canvas3.save(p3)
    saved.append(p3)

    for p in saved:
        print(f"[OK] Rendered {p}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 6-DOF USV & stern propeller previews")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=marine_visdock.RUNS_DIR / "physics_checks" / "previews",
        help="Output directory for 1600x900 PNG previews",
    )
    args = parser.parse_args()
    render_previews(args.out_dir)


if __name__ == "__main__":
    main()
