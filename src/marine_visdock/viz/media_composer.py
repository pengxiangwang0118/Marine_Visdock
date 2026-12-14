"""模块五媒体合成引擎：多方法同步 3D 对比视频（MP4）与论文级 3D 关键帧序列图（PNG）。

设计准则：
  1. 100% 严守 `docs/PAPER_STYLE_GUIDE.md` 唯一方法命名与 `PUB_COLORS` 顶刊配色，绝不出现
     任何内部代号或口语简称，绝不使用柱状图；
  2. 视频导出采用 `ffmpeg` 流式管道直出 `H.264 (yuv420p, crf=18, faststart)`，原生兼容
     PowerPoint、浏览器、Windows 媒体播放器与 IEEE 补充材料投稿；
  3. 论文 3D 关键帧图采用纯白底 `#FFFFFF` 宽屏 `1×4` 紧凑单排连环排版（宽 2400 px，240 DPI），
     杜绝杂乱 `2×2` 拼盘与图内大段解释文字，适合毕业论文 Word 与答辩 PPT 直接插入。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from marine_visdock.viz.dynamic_wave_renderer import (
    DynamicWaveSceneRenderer,
    EpisodeReplay,
    SmoothChaseCamera,
    make_berth_closeup_camera,
    make_harbor_overview_camera,
)
from marine_visdock.viz.pub_style import PUB_COLORS

_FONT_BOLD_CANDIDATES = (
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("C:/Windows/Fonts/arialbd.ttf"),
)
_FONT_REG_CANDIDATES = (
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
)


def load_ui_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """加载清晰可读的中英文无衬线字体（优先微软雅黑，回退黑体/默认字体）。"""
    cands = _FONT_BOLD_CANDIDATES if bold else _FONT_REG_CANDIDATES
    for p in cands:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=int(size))
            except OSError:
                continue
    return ImageFont.load_default()


def _hex_to_rgb_tuple(hex_color: str) -> tuple[int, int, int]:
    s = hex_color.strip().lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _status_text_and_color(
    replay: EpisodeReplay,
    *,
    is_finished: bool,
    clipped_early: bool = False,
) -> tuple[str, tuple[int, int, int]]:
    """生成克制、直白、符合论文判据的状态标签与状态色。"""
    if not is_finished:
        if clipped_early and replay.event == "timeout":
            return f"未能停稳（最终 {replay.duration_s:.0f} s 超时）", (180, 115, 28)
        return "自主靠泊中", (45, 78, 112)

    if replay.success:
        if replay.peak_force_n <= 1.0:
            return f"零接触安全停稳 · {replay.duration_s:.1f} s", _hex_to_rgb_tuple(PUB_COLORS["primary"])
        if replay.safe_berthing:
            return (
                f"安全轻触停稳 · {replay.duration_s:.1f} s · {replay.peak_force_n:.0f} N",
                _hex_to_rgb_tuple(PUB_COLORS["primary"]),
            )
        return (
            f"重擦护舷停稳 · {replay.duration_s:.1f} s · {replay.peak_force_n:.0f} N",
            _hex_to_rgb_tuple(PUB_COLORS["ochre"]),
        )
    if replay.event == "fender_crash":
        return (
            f"护舷超限撞击 · {replay.duration_s:.1f} s · {replay.peak_force_n:.0f} N",
            _hex_to_rgb_tuple(PUB_COLORS["danger"]),
        )
    if replay.event == "dock_crash":
        return (
            f"硬撞混凝土码头 · {replay.duration_s:.1f} s · {replay.peak_force_n:.0f} N",
            _hex_to_rgb_tuple(PUB_COLORS["danger"]),
        )
    if replay.event == "capsize":
        return f"大倾角翻倾 · {replay.duration_s:.1f} s", _hex_to_rgb_tuple(PUB_COLORS["danger"])
    if replay.event == "oob":
        return f"漂出港区边界 · {replay.duration_s:.1f} s", _hex_to_rgb_tuple(PUB_COLORS["danger"])
    return f"超时未停稳 · {replay.duration_s:.1f} s", (166, 98, 24)


def _short_outcome_line(replay: EpisodeReplay) -> str:
    """论文静态 3D 对照图下方单行客观物理摘要。"""
    if replay.success:
        if replay.peak_force_n <= 1.0:
            return f"零接触停稳 | t={replay.duration_s:.1f} s | 峰值力 0 N | 终距 {replay.final_dist_m:.2f} m"
        if replay.safe_berthing:
            return f"安全轻触停稳 | t={replay.duration_s:.1f} s | 峰值力 {replay.peak_force_n:.0f} N | 终距 {replay.final_dist_m:.2f} m"
        return f"重擦停稳(>180 N) | t={replay.duration_s:.1f} s | 峰值力 {replay.peak_force_n:.0f} N"
    if replay.event == "fender_crash":
        return f"护舷超限撞击 | t={replay.duration_s:.1f} s | 峰值力 {replay.peak_force_n:.0f} N (>400 N)"
    if replay.event == "dock_crash":
        return f"硬撞混凝土码头 | t={replay.duration_s:.1f} s | 峰值力 {replay.peak_force_n:.0f} N"
    if replay.event == "capsize":
        return f"大倾角翻倾 | t={replay.duration_s:.1f} s | 峰值倾角 {replay.peak_tilt_deg:.1f}°"
    if replay.event == "oob":
        return f"漂出港区边界 | t={replay.duration_s:.1f} s | 终距 {replay.final_dist_m:.2f} m"
    return f"超时未停稳 | t={replay.duration_s:.1f} s | 峰值力 {replay.peak_force_n:.0f} N | 终距 {replay.final_dist_m:.2f} m"


class FFmpegVideoWriter:
    """通过管道将 RGB24 帧流式编码为高兼容 H.264 MP4 视频。"""

    def __init__(
        self,
        out_path: Path,
        width: int,
        height: int,
        *,
        fps: int = 20,
        crf: int = 18,
        preset: str = "medium",
    ) -> None:
        if width % 2 != 0 or height % 2 != 0:
            raise ValueError(f"H.264 requires even dimensions, got {width}x{height}.")
        ffmpeg_exe = shutil.which("ffmpeg")
        if not ffmpeg_exe:
            raise RuntimeError("ffmpeg executable not found in PATH.")

        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.frames_written = 0

        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(int(crf)),
            "-preset",
            str(preset),
            "-movflags",
            "+faststart",
            str(self.out_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame_rgb: np.ndarray) -> None:
        if self._proc.stdin is None:
            raise RuntimeError("FFmpeg stdin is closed.")
        arr = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        if arr.shape != (self.height, self.width, 3):
            raise ValueError(
                f"Expected frame shape {(self.height, self.width, 3)}, got {arr.shape}."
            )
        self._proc.stdin.write(arr.tobytes())
        self.frames_written += 1

    def close(self, *, suppress_errors: bool = False) -> None:
        if self._proc.poll() is None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass
            stderr_bytes = self._proc.stderr.read() if self._proc.stderr is not None else b""
            rc = self._proc.wait()
            if rc != 0 and not suppress_errors:
                msg = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg failed with exit code {rc}: {msg}")

    def __enter__(self) -> FFmpegVideoWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(suppress_errors=(exc_type is not None))


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont,
    *,
    fill: tuple[int, int, int, int],
    text_color: tuple[int, int, int, int] = (248, 250, 252, 255),
    accent_color: tuple[int, int, int] | None = None,
    pad_x: int = 12,
    pad_y: int = 6,
    radius: int = 7,
    align_right: bool = False,
) -> tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    accent_w = 10 if accent_color is not None else 0
    box_w = tw + 2 * pad_x + accent_w
    box_h = th + 2 * pad_y
    x0 = x - box_w if align_right else x
    y0 = y
    x1 = x0 + box_w
    y1 = y0 + box_h
    draw.rounded_rectangle([(x0, y0), (x1, y1)], radius=radius, fill=fill)
    if accent_color is not None:
        draw.rounded_rectangle(
            [(x0 + 5, y0 + 5), (x0 + 11, y1 - 5)],
            radius=3,
            fill=(accent_color[0], accent_color[1], accent_color[2], 255),
        )
    tx = x0 + pad_x + accent_w
    ty = y0 + pad_y - bbox[1]
    draw.text((tx, ty), text, fill=text_color, font=font)
    return (x0, y0, x1, y1)


def _draw_header_bar(
    canvas: Image.Image,
    title: str,
    subtitle: str,
    clock_text: str,
    *,
    height: int = 64,
) -> None:
    w = canvas.width
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle([(0, 0), (w, height)], fill=(15, 23, 42, 255))
    draw.line([(0, height - 1), (w, height - 1)], fill=(51, 65, 85, 255), width=2)

    f_title = load_ui_font(23, bold=True)
    f_sub = load_ui_font(17, bold=False)
    f_clk = load_ui_font(20, bold=True)

    # 左侧深钴蓝竖条 + 标题
    c_pri = _hex_to_rgb_tuple(PUB_COLORS["primary"])
    draw.rounded_rectangle([(18, 14), (24, height - 14)], radius=3, fill=(c_pri[0], c_pri[1], c_pri[2], 255))
    tb = draw.textbbox((0, 0), title, font=f_title)
    ty = (height - (tb[3] - tb[1])) // 2 - tb[1]
    draw.text((36, ty), title, fill=(248, 250, 252, 255), font=f_title)

    # 右侧统一仿真时钟胶囊
    clk_box = _draw_pill(
        draw,
        w - 18,
        13,
        clock_text,
        f_clk,
        fill=(30, 41, 59, 255),
        text_color=(241, 245, 249, 255),
        pad_x=14,
        pad_y=7,
        radius=8,
        align_right=True,
    )

    # 中右物理海况摘要
    sb = draw.textbbox((0, 0), subtitle, font=f_sub)
    sw = sb[2] - sb[0]
    sy = (height - (sb[3] - sb[1])) // 2 - sb[1]
    draw.text((clk_box[0] - sw - 22, sy), subtitle, fill=(203, 213, 225, 255), font=f_sub)


def _annotate_quad_pane(
    frame_rgb: np.ndarray,
    replay: EpisodeReplay,
    step_idx: int,
    *,
    is_finished: bool,
    clipped_early: bool,
    highlight_primary: bool,
) -> Image.Image:
    """为 2×2 四分屏中的单个方法画面叠加克制科研风角标。"""
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size

    f_method = load_ui_font(20, bold=True)
    f_status = load_ui_font(16, bold=True)
    f_telem = load_ui_font(15, bold=False)

    m_rgb = _hex_to_rgb_tuple(replay.method.color)

    # 若方法已提前终止且失败，施加极轻微暗化提示已定格，保持画面依旧清晰可见
    if is_finished and not replay.success:
        draw.rectangle([(0, 0), (w, h)], fill=(15, 23, 42, 34))

    # 左上角：唯一标准方法名称 + 论文色标
    _draw_pill(
        draw,
        14,
        12,
        replay.method.label,
        f_method,
        fill=(15, 23, 42, 212),
        accent_color=m_rgb,
        pad_x=13,
        pad_y=6,
    )

    # 右上角：简洁状态徽章
    st_text, st_rgb = _status_text_and_color(
        replay, is_finished=is_finished, clipped_early=clipped_early
    )
    _draw_pill(
        draw,
        w - 14,
        13,
        st_text,
        f_status,
        fill=(st_rgb[0], st_rgb[1], st_rgb[2], 222),
        pad_x=12,
        pad_y=6,
        align_right=True,
    )

    # 左下角：单行精简遥测（距泊位、航向偏角、迄今峰值接触力）
    k = min(step_idx, replay.num_frames - 1)
    dist_m = float(replay.dist_m[k])
    yaw_err = float(replay.yaw_err_deg[k])
    cur_f = float(max(replay.fender_force_n[k], replay.dock_force_n[k]))
    peak_so_far = float(
        max(
            float(np.max(replay.fender_force_n[: k + 1])),
            float(np.max(replay.dock_force_n[: k + 1])),
        )
    )
    telem_str = (
        f"距泊位 {dist_m:.2f} m   |   航向偏角 {yaw_err:.1f}°   |   "
        f"接触力 {cur_f:.0f} N (峰值 {peak_so_far:.0f} N)"
    )
    _draw_pill(
        draw,
        14,
        h - 44,
        telem_str,
        f_telem,
        fill=(15, 23, 42, 192),
        text_color=(236, 242, 248, 255),
        pad_x=12,
        pad_y=6,
    )

    # 对本文完整方法 AP-PPO 施加简洁深钴蓝内框强调
    if highlight_primary:
        draw.rectangle(
            [(2, 2), (w - 3, h - 3)],
            outline=(m_rgb[0], m_rgb[1], m_rgb[2], 255),
            width=4,
        )
    return img


@dataclass
class VideoArtifactInfo:
    path: Path
    width: int
    height: int
    fps: int
    num_frames: int
    duration_s: float
    size_mb: float
    preview_sheet_path: Path | None = None


def render_quad_comparison_video(
    replays: Sequence[EpisodeReplay],
    out_path: Path,
    *,
    title: str,
    fps: int = 20,
    max_sim_duration_s: float = 22.0,
    end_hold_s: float = 2.0,
    preview_sheet_path: Path | None = None,
) -> VideoArtifactInfo:
    """导出 1920×1080 2×2 四方法同起点物理同步动态波浪对比视频（.mp4）。"""
    if len(replays) != 4:
        raise ValueError(f"Quad comparison video requires exactly 4 replays, got {len(replays)}.")
    if fps != 20:
        raise ValueError(
            f"Simulation replays are sampled at 20 Hz (dt=0.05 s); fps must be 20 to keep exact wall-clock sync, got {fps}."
        )

    total_w, total_h = 1920, 1080
    header_h = 64
    pane_w = total_w // 2        # 960
    pane_h = (total_h - header_h) // 2  # 508

    # 共享参考波浪场（CRN 成对种子下 4 路海浪相位完全一致）
    shared_wave = replays[0].wave_field
    sea = replays[0].sea_meta
    subtitle = (
        f"有效波高 Hs={sea['hs_m']:.2f} m  |  海流 {sea['current_speed_mps']:.2f} m/s  |  "
        f"船体总重 {sea['total_mass_kg']:.0f} kg"
    )

    max_avail_frames = max(r.num_frames for r in replays)
    max_sim_frames = min(max_avail_frames, int(round(max_sim_duration_s * fps)) + 1)
    hold_frames = int(round(end_hold_s * fps))

    # 4 路使用完全一致的港池斜俯视主相机，方便一眼对比位置与轨迹
    cam_ov = make_harbor_overview_camera(
        lookat=(-2.35, 0.0, 0.15), distance=11.0, azimuth=36.0, elevation=-29.5
    )

    # 选取 4 个抽帧时刻用于视觉自检拼接表
    sample_indices = sorted(
        {
            0,
            max(1, max_sim_frames // 3),
            max(2, (2 * max_sim_frames) // 3),
            max_sim_frames - 1,
        }
    )
    sampled_canvases: list[Image.Image] = []

    with (
        DynamicWaveSceneRenderer(width=pane_w, height=pane_h) as renderer,
        FFmpegVideoWriter(out_path, total_w, total_h, fps=fps) as writer,
    ):
        last_canvas_arr: np.ndarray | None = None
        for step_idx in range(max_sim_frames):
            sim_t = float(step_idx) / float(fps)
            clipped_end = step_idx == (max_sim_frames - 1) and (max_sim_frames < max_avail_frames)

            canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
            _draw_header_bar(
                canvas,
                title=title,
                subtitle=subtitle,
                clock_text=f"t = {sim_t:04.1f} s",
                height=header_h,
            )

            coords = [
                (0, header_h),
                (pane_w, header_h),
                (0, header_h + pane_h),
                (pane_w, header_h + pane_h),
            ]
            for rep, (ox, oy) in zip(replays, coords):
                is_fin = step_idx >= (rep.num_frames - 1)
                k = min(step_idx, rep.num_frames - 1)
                # 若提前终止，保留该路终止瞬间的船姿与波浪状态定格画面（波面时间按该路 k 对应时刻）
                frame_t = float(rep.t[k])
                rgb = renderer.render_frame(
                    rep.qpos[k],
                    camera=cam_ov,
                    wave_field=shared_wave,
                    sim_time_s=frame_t,
                    trail_xy=rep.xy_path[: k + 1],
                    trail_color_hex=rep.method.color,
                    show_berth_guide=True,
                    berthed_ok=bool(is_fin and rep.success),
                    show_env_arrows=False,
                    thrust_lr=(float(rep.thrust_left[k]), float(rep.thrust_right[k])),
                )
                pane_img = _annotate_quad_pane(
                    rgb,
                    rep,
                    k,
                    is_finished=is_fin,
                    clipped_early=bool(clipped_end and not is_fin),
                    highlight_primary=(rep.method.key == "ap_ppo"),
                )
                canvas.paste(pane_img, (ox, oy))

            # 细洁十字分割线
            d_c = ImageDraw.Draw(canvas)
            d_c.line([(pane_w, header_h), (pane_w, total_h)], fill=(30, 41, 59), width=2)
            d_c.line([(0, header_h + pane_h), (total_w, header_h + pane_h)], fill=(30, 41, 59), width=2)

            arr = np.asarray(canvas, dtype=np.uint8)
            writer.write(arr)
            last_canvas_arr = arr
            if step_idx in sample_indices:
                sampled_canvases.append(canvas.copy())

        # 末尾停顿定格，方便观众和答辩评委看清四方法最终结局
        if last_canvas_arr is not None:
            for _ in range(hold_frames):
                writer.write(last_canvas_arr)

        n_written = writer.frames_written

    # 可选输出 2×2 抽帧验收缩略总表（1920×1080），供快速肉眼复核全片视觉
    saved_preview: Path | None = None
    if preview_sheet_path is not None and sampled_canvases:
        preview_sheet_path = Path(preview_sheet_path)
        preview_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        sheet = Image.new("RGB", (1920, 1080), (15, 23, 42))
        pos4 = [(0, 0), (960, 0), (0, 540), (960, 540)]
        for im, (px, py) in zip(sampled_canvases[:4], pos4):
            sheet.paste(im.resize((960, 540), Image.Resampling.LANCZOS), (px, py))
        sheet.save(preview_sheet_path)
        saved_preview = preview_sheet_path

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    return VideoArtifactInfo(
        path=out_path,
        width=total_w,
        height=total_h,
        fps=fps,
        num_frames=n_written,
        duration_s=n_written / float(fps),
        size_mb=round(size_mb, 2),
        preview_sheet_path=saved_preview,
    )


def render_dual_view_showcase_video(
    replay: EpisodeReplay,
    out_path: Path,
    *,
    title: str,
    fps: int = 20,
    end_hold_s: float = 2.0,
    preview_sheet_path: Path | None = None,
) -> VideoArtifactInfo:
    """导出 1920×1080 单船双视角特写视频（左：港池全局动态浪；右：平滑船尾跟随近景 + 底部精简遥测条）。"""
    if fps != 20:
        raise ValueError(
            f"Simulation replays are sampled at 20 Hz (dt=0.05 s); fps must be 20 to keep exact wall-clock sync, got {fps}."
        )
    total_w, total_h = 1920, 1080
    header_h = 68
    footer_h = 128
    pane_w = 960
    pane_h = total_h - header_h - footer_h  # 884

    sea = replay.sea_meta
    subtitle = (
        f"方法：{replay.method.label}  |  有效波高 Hs={sea['hs_m']:.2f} m  |  "
        f"海流 {sea['current_speed_mps']:.2f} m/s  |  船体总重 {sea['total_mass_kg']:.0f} kg"
    )
    cam_ov = make_harbor_overview_camera(
        lookat=(-2.25, 0.0, 0.15), distance=12.4, azimuth=36.0, elevation=-30.0
    )
    chase = SmoothChaseCamera(
        base_distance=5.0, berth_distance=4.2, elevation=-22.5, yaw_offset_deg=22.0
    )

    f_tag = load_ui_font(19, bold=True)
    f_lbl = load_ui_font(15, bold=False)
    f_val = load_ui_font(24, bold=True)
    f_st = load_ui_font(19, bold=True)

    n_sim = replay.num_frames
    hold_frames = int(round(end_hold_s * fps))
    sample_indices = sorted({0, max(1, n_sim // 3), max(2, (2 * n_sim) // 3), n_sim - 1})
    sampled_canvases: list[Image.Image] = []

    with (
        DynamicWaveSceneRenderer(width=pane_w, height=pane_h) as renderer,
        FFmpegVideoWriter(out_path, total_w, total_h, fps=fps) as writer,
    ):
        last_arr: np.ndarray | None = None
        for k in range(n_sim):
            sim_t = float(replay.t[k])
            is_fin = k == (n_sim - 1)
            cam_ch = chase.update(replay.qpos[k])

            # 左侧全局港池视角
            f_left = renderer.render_frame(
                replay.qpos[k],
                camera=cam_ov,
                wave_field=replay.wave_field,
                sim_time_s=sim_t,
                trail_xy=replay.xy_path[: k + 1],
                trail_color_hex=replay.method.color,
                show_berth_guide=True,
                berthed_ok=bool(is_fin and replay.success),
                show_env_arrows=False,
                thrust_lr=(float(replay.thrust_left[k]), float(replay.thrust_right[k])),
            )
            # 右侧平滑船尾近景跟随视角（复用同一帧波浪上传缓存）
            f_right = renderer.render_frame(
                replay.qpos[k],
                camera=cam_ch,
                wave_field=replay.wave_field,
                sim_time_s=sim_t,
                trail_xy=replay.xy_path[: k + 1],
                trail_color_hex=replay.method.color,
                show_berth_guide=True,
                berthed_ok=bool(is_fin and replay.success),
                show_env_arrows=False,
                thrust_lr=(float(replay.thrust_left[k]), float(replay.thrust_right[k])),
            )

            canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
            _draw_header_bar(
                canvas,
                title=title,
                subtitle=subtitle,
                clock_text=f"t = {sim_t:04.1f} s",
                height=header_h,
            )

            im_l = Image.fromarray(f_left)
            im_r = Image.fromarray(f_right)
            dl = ImageDraw.Draw(im_l, "RGBA")
            dr = ImageDraw.Draw(im_r, "RGBA")
            c_pri = _hex_to_rgb_tuple(replay.method.color)
            _draw_pill(dl, 16, 14, "视角一：港池全局动态波浪与 3D 航迹", f_tag, fill=(15, 23, 42, 200), accent_color=c_pri)
            _draw_pill(dr, 16, 14, "视角二：船尾平滑跟随近景（6 自由度摇荡细节）", f_tag, fill=(15, 23, 42, 200), accent_color=c_pri)

            canvas.paste(im_l, (0, header_h))
            canvas.paste(im_r, (pane_w, header_h))

            # 底部极简 5 栏科研遥测面板（纯数字+状态徽章，零花哨仪表盘/柱状图）
            fy = header_h + pane_h
            dc = ImageDraw.Draw(canvas, "RGBA")
            dc.line([(pane_w, header_h), (pane_w, fy)], fill=(30, 41, 59, 255), width=3)
            dc.rectangle([(0, fy), (total_w, total_h)], fill=(15, 23, 42, 255))
            dc.line([(0, fy), (total_w, fy)], fill=(51, 65, 85, 255), width=2)

            cur_f = float(max(replay.fender_force_n[k], replay.dock_force_n[k]))
            peak_so_far = float(
                max(
                    float(np.max(replay.fender_force_n[: k + 1])),
                    float(np.max(replay.dock_force_n[: k + 1])),
                )
            )
            st_text, st_rgb = _status_text_and_color(replay, is_finished=is_fin)

            cards = [
                ("距泊位中心", f"{replay.dist_m[k]:.2f} m", (241, 245, 249)),
                ("航向偏角", f"{replay.yaw_err_deg[k]:.1f}°", (241, 245, 249)),
                ("实时横摇 / 纵摇", f"{replay.roll_deg[k]:+.1f}° / {replay.pitch_deg[k]:+.1f}°", (186, 230, 253)),
                ("左右桨真实推力", f"{replay.thrust_left[k]:+.0f} / {replay.thrust_right[k]:+.0f} N", (241, 245, 249)),
                (
                    "瞬时 / 峰值接触力",
                    f"{cur_f:.0f} / {peak_so_far:.0f} N",
                    _hex_to_rgb_tuple(PUB_COLORS["danger"]) if peak_so_far > 180.0 else (134, 239, 172),
                ),
            ]
            col_w = 304
            start_x = 24
            for i, (lbl, val, v_rgb) in enumerate(cards):
                cx0 = start_x + i * col_w
                if i > 0:
                    dc.line([(cx0 - 12, fy + 22), (cx0 - 12, total_h - 22)], fill=(51, 65, 85, 220), width=1)
                dc.text((cx0, fy + 22), lbl, fill=(148, 163, 184, 255), font=f_lbl)
                dc.text((cx0, fy + 52), val, fill=(v_rgb[0], v_rgb[1], v_rgb[2], 255), font=f_val)

            # 最右侧状态徽章
            _draw_pill(
                dc,
                total_w - 24,
                fy + 40,
                st_text,
                f_st,
                fill=(st_rgb[0], st_rgb[1], st_rgb[2], 235),
                pad_x=18,
                pad_y=10,
                radius=9,
                align_right=True,
            )

            arr = np.asarray(canvas, dtype=np.uint8)
            writer.write(arr)
            last_arr = arr
            if k in sample_indices:
                sampled_canvases.append(canvas.copy())

        if last_arr is not None:
            for _ in range(hold_frames):
                writer.write(last_arr)
        n_written = writer.frames_written

    saved_preview: Path | None = None
    if preview_sheet_path is not None and sampled_canvases:
        preview_sheet_path = Path(preview_sheet_path)
        preview_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        sheet = Image.new("RGB", (1920, 1080), (15, 23, 42))
        pos4 = [(0, 0), (960, 0), (0, 540), (960, 540)]
        for im, (px, py) in zip(sampled_canvases[:4], pos4):
            sheet.paste(im.resize((960, 540), Image.Resampling.LANCZOS), (px, py))
        sheet.save(preview_sheet_path)
        saved_preview = preview_sheet_path

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    return VideoArtifactInfo(
        path=out_path,
        width=total_w,
        height=total_h,
        fps=fps,
        num_frames=n_written,
        duration_s=n_written / float(fps),
        size_mb=round(size_mb, 2),
        preview_sheet_path=saved_preview,
    )


def render_keyframe_sequence_figure(
    replay: EpisodeReplay,
    out_path: Path,
    *,
    stage_fractions: Sequence[float] = (0.0, 0.34, 0.68, 1.0),
    stage_titles: Sequence[str] = (
        "初始迎浪对准",
        "抗流切入坞口",
        "近坞收油制动",
        "泊位居中停稳",
    ),
    dpi: int = 240,
) -> Path:
    """导出纯白底论文级 `1×4` 3D 抗浪自主靠泊关键帧序列图（宽 2400 px，240 DPI）。"""
    if len(stage_fractions) != 4 or len(stage_titles) != 4:
        raise ValueError("Expected exactly 4 stages for 1x4 keyframe sequence figure.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 纯白出版底版：2400 × 622，4 帧 564 × 496 等宽横排，留白呼吸克制
    canvas_w = 2400
    margin_x = 36
    gap_x = 24
    panel_w = (canvas_w - 2 * margin_x - 3 * gap_x) // 4  # 564
    panel_h = 496
    top_pad = 64
    bot_pad = 62
    canvas_h = top_pad + panel_h + bot_pad  # 622

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_tag = load_ui_font(22, bold=True)
    f_cap = load_ui_font(18, bold=False)

    # 前两帧用完整港池全景看清起步全船身与进坞航迹，后两帧柔和拉近呈现精停姿态与波浪细节
    cam_far = make_harbor_overview_camera(
        lookat=(-2.85, 0.0, 0.15), distance=12.4, azimuth=36.0, elevation=-30.0
    )
    cam_near = make_berth_closeup_camera(
        lookat=(-0.85, 0.0, 0.18), distance=7.2, azimuth=34.0, elevation=-26.0
    )
    tags = ("(a)", "(b)", "(c)", "(d)")
    pri_rgb = _hex_to_rgb_tuple(replay.method.color)

    n_last = replay.num_frames - 1
    with DynamicWaveSceneRenderer(width=panel_w, height=panel_h) as renderer:
        for i, (frac, st_title) in enumerate(zip(stage_fractions, stage_titles)):
            k = int(round(float(np.clip(frac, 0.0, 1.0)) * n_last))
            sim_t = float(replay.t[k])
            cam = cam_far if i < 2 else cam_near
            rgb = renderer.render_frame(
                replay.qpos[k],
                camera=cam,
                wave_field=replay.wave_field,
                sim_time_s=sim_t,
                trail_xy=replay.xy_path[: k + 1],
                trail_color_hex=replay.method.color,
                show_berth_guide=True,
                berthed_ok=bool(i == 3 and replay.success),
                show_env_arrows=False,
                thrust_lr=(float(replay.thrust_left[k]), float(replay.thrust_right[k])),
            )
            ox = margin_x + i * (panel_w + gap_x)
            oy = top_pad

            # 顶部极简左对齐顶刊子图标题
            hdr = f"{tags[i]}  t = {sim_t:.1f} s  {st_title}"
            draw.text((ox + 2, 20), hdr, fill=(17, 24, 39), font=f_tag)

            # 贴图 + 克制细边框（末帧精停加粗钴蓝强调）
            canvas.paste(Image.fromarray(rgb), (ox, oy))
            if i == 3 and replay.success:
                draw.rectangle([(ox, oy), (ox + panel_w - 1, oy + panel_h - 1)], outline=pri_rgb, width=3)
            else:
                draw.rectangle([(ox, oy), (ox + panel_w - 1, oy + panel_h - 1)], outline=(203, 213, 225), width=2)

            # 底部单行客观物理量（无多余段落文字）
            tilt = max(abs(float(replay.roll_deg[k])), abs(float(replay.pitch_deg[k])))
            peak_f = float(
                max(
                    float(np.max(replay.fender_force_n[: k + 1])),
                    float(np.max(replay.dock_force_n[: k + 1])),
                )
            )
            cap = (
                f"距泊位 {replay.dist_m[k]:.2f} m | 偏角 {replay.yaw_err_deg[k]:.1f}° | "
                f"倾角 {tilt:.1f}° | 峰值力 {peak_f:.0f} N"
            )
            draw.text((ox + 2, oy + panel_h + 16), cap, fill=(55, 65, 81), font=f_cap)

    canvas.save(out_path, dpi=(dpi, dpi))
    return out_path


def render_method_comparison_figure(
    replays: Sequence[EpisodeReplay],
    out_path: Path,
    *,
    dpi: int = 240,
) -> Path:
    """导出纯白底论文级 `1×4` 四方法同海浪终态 3D 对照图（宽 2400 px，240 DPI）。"""
    if len(replays) != 4:
        raise ValueError(f"Expected exactly 4 replays for 1x4 comparison figure, got {len(replays)}.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    canvas_w = 2400
    margin_x = 36
    gap_x = 24
    panel_w = (canvas_w - 2 * margin_x - 3 * gap_x) // 4  # 564
    panel_h = 496
    top_pad = 72
    bot_pad = 64
    canvas_h = top_pad + panel_h + bot_pad  # 632

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_tag = load_ui_font(23, bold=True)
    f_cap = load_ui_font(18, bold=False)

    # 聚焦泊位入口与护舷区域，使四方法最终撞击偏斜与居中零接触停稳的姿态差异清晰放大可见
    cam_ov = make_berth_closeup_camera(
        lookat=(-0.90, 0.0, 0.16), distance=7.2, azimuth=34.0, elevation=-27.5
    )
    tags = ("(a)", "(b)", "(c)", "(d)")

    with DynamicWaveSceneRenderer(width=panel_w, height=panel_h) as renderer:
        for i, rep in enumerate(replays):
            k = rep.num_frames - 1
            sim_t = float(rep.t[k])
            rgb = renderer.render_frame(
                rep.qpos[k],
                camera=cam_ov,
                wave_field=rep.wave_field,
                sim_time_s=sim_t,
                trail_xy=rep.xy_path,
                trail_color_hex=rep.method.color,
                show_berth_guide=True,
                berthed_ok=bool(rep.success),
                show_env_arrows=False,
                thrust_lr=(float(rep.thrust_left[k]), float(rep.thrust_right[k])),
            )
            ox = margin_x + i * (panel_w + gap_x)
            oy = top_pad
            m_rgb = _hex_to_rgb_tuple(rep.method.color)

            # 顶部细色条 + 唯一标准方法名
            draw.rectangle([(ox, 16), (ox + panel_w - 1, 22)], fill=m_rgb)
            draw.text((ox + 2, 30), f"{tags[i]}  {rep.method.label}", fill=(17, 24, 39), font=f_tag)

            canvas.paste(Image.fromarray(rgb), (ox, oy))
            if rep.method.key == "ap_ppo":
                draw.rectangle([(ox, oy), (ox + panel_w - 1, oy + panel_h - 1)], outline=m_rgb, width=3)
            else:
                draw.rectangle([(ox, oy), (ox + panel_w - 1, oy + panel_h - 1)], outline=(203, 213, 225), width=2)

            cap_color = (27, 94, 158) if (rep.success and rep.safe_berthing) else (153, 27, 27) if not rep.success else (146, 64, 14)
            draw.text((ox + 2, oy + panel_h + 16), _short_outcome_line(rep), fill=cap_color, font=f_cap)

    canvas.save(out_path, dpi=(dpi, dpi))
    return out_path
