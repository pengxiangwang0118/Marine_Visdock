"""模块五 Blender 4.5 真实物理光追海水全流程编排脚本（四独立板块同起点对比视频 + 论文 3D 关键帧图）。

严格满足：
  1. 四个板块各自拥有完全独立的单个 U 型泊位与 100% 精确同相位的真实海浪（零空间波相偏移）；
  2. 全部画面采用本机 Blender 4.5 Cycles OptiX (RTX 4050) 真实折射/倒影海水渲染（零胶状感、零方片海边）；
  3. 自动跳过已提前停稳/撞毁板块的冗余重渲，用持久化显存连渲大幅提速；
  4. 严格复用 `docs/PAPER_STYLE_GUIDE.md` 唯一标准方法命名与 `PUB_COLORS` 学术配色，产物写入 `runs/videos/blender/`
     并同步精选至 `paper/media/blender/`。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from marine_visdock import ASSETS_DIR, PROJECT_ROOT, RUNS_DIR
from marine_visdock.eval.benchmark import (
    ABLATION_COMPARISON_KEYS,
    DEFAULT_MODULE4_METHODS,
    DEFAULT_MODULE4_SCENARIOS,
    MAIN_COMPARISON_KEYS,
    MethodSpec,
    ScenarioSpec,
)
from marine_visdock.viz.dynamic_wave_renderer import (
    EpisodeReplay,
    SmoothChaseCamera,
    rollout_episode_replay,
)
from marine_visdock.viz.media_composer import (
    FFmpegVideoWriter,
    _annotate_quad_pane,
    _draw_header_bar,
    _draw_pill,
    _hex_to_rgb_tuple,
    _short_outcome_line,
    _status_text_and_color,
    load_ui_font,
)
from marine_visdock.viz.ocean_shader import camera_world_position

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe")
BLENDER_KERNEL = PROJECT_ROOT / "scripts" / "blender_render_frames.py"


def _wave_field_to_dict(wf: Any) -> dict[str, Any]:
    if wf is None or not wf.active:
        return {"active": False}
    return {
        "active": True,
        "amplitudes": wf.amplitudes.tolist(),
        "wavenumbers": wf.wavenumbers.tolist(),
        "cos_dirs": wf.cos_dirs.tolist(),
        "sin_dirs": wf.sin_dirs.tolist(),
        "omegas": wf.omegas.tolist(),
        "phases": wf.phases.tolist(),
    }


def _resolve_blender_exe(blender_exe: Path | None = None) -> Path:
    if blender_exe is not None:
        return Path(blender_exe)
    if BLENDER_EXE.is_file():
        return BLENDER_EXE
    found = shutil.which("blender")
    if found:
        return Path(found)
    return BLENDER_EXE


def _run_blender_job(job_spec: dict[str, Any], work_dir: Path, name: str, blender_exe: Path | None = None) -> None:
    exe = _resolve_blender_exe(blender_exe)
    if not exe.is_file():
        raise FileNotFoundError(f"Blender 4.5 not found at {exe}; pass --blender-exe or add blender to PATH.")
    work_dir.mkdir(parents=True, exist_ok=True)
    job_json = work_dir / f"{name}_job.json"
    job_json.write_text(json.dumps(job_spec), encoding="utf-8")

    cmd = [
        str(exe),
        "--background",
        "--python",
        str(BLENDER_KERNEL),
        "--",
        "--job-json",
        str(job_json),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    assert proc.stdout is not None
    for line in proc.stdout:
        if any(tag in line for tag in ("[BLENDER PROGRESS]", "[BLENDER JOB DONE]", "Error", "Traceback")):
            print("  " + line.rstrip(), flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Blender job '{name}' failed with exit code {rc}")


def render_blender_figures(
    ap_ext_replay: EpisodeReplay,
    replays_ood_main: Sequence[EpisodeReplay],
    out_dir: Path,
    paper_media_dir: Path,
    work_dir: Path,
    *,
    samples: int = 56,
) -> list[dict[str, Any]]:
    """用 Blender 4.5 Cycles 高采样渲染 2 张纯白底 2400 px 论文 1×4 3D 关键帧图。"""
    panel_w, panel_h = 564, 496
    # 按 2× 超采样 1128×992 渲染后 Lanczos 缩至 564×496，印刷级极锐抗锯齿
    rw, rh = panel_w * 2, panel_h * 2
    fig_dir = work_dir / "fig_frames"
    fig_dir.mkdir(parents=True, exist_ok=True)

    wave_bank = {
        "ext_46075": _wave_field_to_dict(ap_ext_replay.wave_field),
        "ood_47075": _wave_field_to_dict(replays_ood_main[0].wave_field),
    }

    frames: list[dict[str, Any]] = []
    # 1. AP-PPO 四阶段 3D 抗浪靠泊关键帧（4 级极端浪流 46075）
    stage_fracs = (0.0, 0.34, 0.68, 1.0)
    stage_titles = ("初始迎浪对准", "抗流切入坞口", "近坞收油制动", "泊位居中停稳")
    kf_meta = []
    n_last = ap_ext_replay.num_frames - 1
    for i, frac in enumerate(stage_fracs):
        k = int(round(frac * n_last))
        p_out = fig_dir / f"kf_{i}.png"
        # 前两帧广角看全船身与进坞大局，后两帧优雅拉近展示精停与波浪倒影
        if i < 2:
            cam_loc, cam_tgt, lens = [-11.4, -7.8, 6.2], [-2.5, 0.0, 0.15], 34.0
        else:
            cam_loc, cam_tgt, lens = [-6.8, -4.6, 3.3], [-0.5, 0.0, 0.18], 36.0
        frames.append(
            {
                "out_path": str(p_out),
                "wave_id": "ext_46075",
                "sim_time_s": float(ap_ext_replay.t[k]),
                "accent_hex": ap_ext_replay.method.color,
                "qpos": ap_ext_replay.qpos[k].tolist(),
                "thrust_lr": [float(ap_ext_replay.thrust_left[k]), float(ap_ext_replay.thrust_right[k])],
                "trail_xy": ap_ext_replay.xy_path[: k + 1].tolist() if k >= 2 else None,
                "cam_loc": cam_loc,
                "cam_target": cam_tgt,
                "lens_mm": lens,
            }
        )
        kf_meta.append((i, k, p_out, stage_titles[i]))

    # 2. 90 kg OOD 退化船（种子 47075）四方法同视角 3D 终态对照
    cmp_meta = []
    for i, rep in enumerate(replays_ood_main):
        k = rep.num_frames - 1
        p_out = fig_dir / f"cmp_{i}.png"
        frames.append(
            {
                "out_path": str(p_out),
                "wave_id": "ood_47075",
                "sim_time_s": float(rep.t[k]),
                "accent_hex": rep.method.color,
                "qpos": rep.qpos[k].tolist(),
                "thrust_lr": [float(rep.thrust_left[k]), float(rep.thrust_right[k])],
                "trail_xy": rep.xy_path.tolist(),
                "cam_loc": [-7.0, -4.9, 3.6],
                "cam_target": [-0.6, 0.0, 0.16],
                "lens_mm": 36.0,
            }
        )
        cmp_meta.append((i, rep, p_out))

    print(f"[FIGURES] Rendering {len(frames)} Cycles OptiX ultra-crisp frames ({rw}x{rh}, {samples} spp)...")
    _run_blender_job(
        {
            "assets_dir": str(ASSETS_DIR),
            "width": rw,
            "height": rh,
            "samples": samples,
            "wave_bank": wave_bank,
            "frames": frames,
            "skip_existing": False,
        },
        work_dir,
        "paper_figures",
    )

    # 拼装图 1：AP-PPO 四阶段 1×4 论文关键帧图
    canvas_w, margin_x, gap_x = 2400, 36, 24
    top_pad, bot_pad = 64, 62
    c1 = Image.new("RGB", (canvas_w, top_pad + panel_h + bot_pad), (255, 255, 255))
    d1 = ImageDraw.Draw(c1)
    f_tag = load_ui_font(22, bold=True)
    f_cap = load_ui_font(18, bold=False)
    tags = ("(a)", "(b)", "(c)", "(d)")
    pri_rgb = _hex_to_rgb_tuple(ap_ext_replay.method.color)

    for i, k, p_out, st_title in kf_meta:
        im = Image.open(p_out).convert("RGB").resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        ox, oy = margin_x + i * (panel_w + gap_x), top_pad
        sim_t = float(ap_ext_replay.t[k])
        d1.text((ox + 2, 20), f"{tags[i]}  t = {sim_t:.1f} s  {st_title}", fill=(17, 24, 39), font=f_tag)
        c1.paste(im, (ox, oy))
        if i == 3 and ap_ext_replay.success:
            d1.rectangle([(ox, oy), (ox + panel_w - 1, oy + panel_h - 1)], outline=pri_rgb, width=3)
        else:
            d1.rectangle([(ox, oy), (ox + panel_w - 1, oy + panel_h - 1)], outline=(203, 213, 225), width=2)
        tilt = max(abs(float(ap_ext_replay.roll_deg[k])), abs(float(ap_ext_replay.pitch_deg[k])))
        pf = float(max(float(np.max(ap_ext_replay.fender_force_n[: k + 1])), float(np.max(ap_ext_replay.dock_force_n[: k + 1]))))
        cap = f"距泊位 {ap_ext_replay.dist_m[k]:.2f} m | 偏角 {ap_ext_replay.yaw_err_deg[k]:.1f}° | 倾角 {tilt:.1f}° | 峰值力 {pf:.0f} N"
        d1.text((ox + 2, oy + panel_h + 16), cap, fill=(55, 65, 81), font=f_cap)

    fig1_path = out_dir / "fig_3d_keyframes_ap_ppo.png"
    c1.save(fig1_path, dpi=(240, 240))

    # 拼装图 2：90 kg OOD 退化船四方法终态 1×4 论文对照图
    top_pad2, bot_pad2 = 72, 64
    c2 = Image.new("RGB", (canvas_w, top_pad2 + panel_h + bot_pad2), (255, 255, 255))
    d2 = ImageDraw.Draw(c2)
    f_tag2 = load_ui_font(23, bold=True)
    for i, rep, p_out in cmp_meta:
        im = Image.open(p_out).convert("RGB").resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        ox, oy = margin_x + i * (panel_w + gap_x), top_pad2
        m_rgb = _hex_to_rgb_tuple(rep.method.color)
        d2.rectangle([(ox, 16), (ox + panel_w - 1, 22)], fill=m_rgb)
        d2.text((ox + 2, 30), f"{tags[i]}  {rep.method.label}", fill=(17, 24, 39), font=f_tag2)
        c2.paste(im, (ox, oy))
        if rep.method.key == "ap_ppo":
            d2.rectangle([(ox, oy), (ox + panel_w - 1, oy + panel_h - 1)], outline=m_rgb, width=3)
        else:
            d2.rectangle([(ox, oy), (ox + panel_w - 1, oy + panel_h - 1)], outline=(203, 213, 225), width=2)
        cap_color = (27, 94, 158) if (rep.success and rep.safe_berthing) else (153, 27, 27) if not rep.success else (146, 64, 14)
        d2.text((ox + 2, oy + panel_h + 16), _short_outcome_line(rep), fill=cap_color, font=f_cap)

    fig2_path = out_dir / "fig_3d_compare_ood_final.png"
    c2.save(fig2_path, dpi=(240, 240))

    out_meta = []
    for fp in (fig1_path, fig2_path):
        dst = paper_media_dir / fp.name
        shutil.copy2(fp, dst)
        out_meta.append(
            {
                "name": fp.name,
                "runs_path": str(fp.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "paper_path": str(dst.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "size_kb": round(fp.stat().st_size / 1024.0, 1),
            }
        )
        print(f"  [FIG OK] {fp.name} ({fp.stat().st_size / 1024.0:.1f} KB) -> paper/media/")
    return out_meta


def render_blender_quad_video(
    replays: Sequence[EpisodeReplay],
    out_path: Path,
    preview_sheet_path: Path,
    work_dir: Path,
    *,
    job_name: str,
    title: str,
    fps: int = 20,
    max_sim_duration_s: float = 22.0,
    end_hold_s: float = 2.0,
    samples: int = 18,
) -> dict[str, Any]:
    """渲染 1920×1080 2×2 四独立板块 Cycles OptiX 真实海水同起点对比视频（自动跳过已结束帧重复渲染）。"""
    if fps != 20:
        raise ValueError(f"Simulation replays are sampled at 20 Hz (dt=0.05 s); fps must be 20, got {fps}.")
    total_w, total_h, header_h = 1920, 1080, 64
    pane_w, pane_h = 960, (total_h - header_h) // 2  # 960x508

    max_avail = max(r.num_frames for r in replays)
    max_sim_frames = min(max_avail, int(round(max_sim_duration_s * fps)) + 1)
    hold_frames = int(round(end_hold_s * fps))

    frame_dir = work_dir / f"{job_name}_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    wave_bank = {"shared": _wave_field_to_dict(replays[0].wave_field)}

    # 统一港池斜俯视真实海洋视角（四板块相机完全一致，兼顾起点到泊位全过程与波面折射倒影）
    cam_loc = [-10.8, -7.2, 5.4]
    cam_tgt = [-2.0, 0.0, 0.15]
    lens = 34.0

    # 按时间步分组构建唯一需要渲染的帧清单（提前停稳/撞击的方法绝不重复渲染！）
    blender_frames: list[dict[str, Any]] = []
    pane_paths: list[list[Path]] = [[] for _ in range(4)]

    for m_i, rep in enumerate(replays):
        active_limit = min(max_sim_frames, rep.num_frames)
        for k in range(active_limit):
            p_out = frame_dir / f"m{m_i}_f{k:04d}.png"
            pane_paths[m_i].append(p_out)
            blender_frames.append(
                {
                    "out_path": str(p_out),
                    "wave_id": "shared",
                    "sim_time_s": float(rep.t[k]),
                    "accent_hex": rep.method.color,
                    "qpos": rep.qpos[k].tolist(),
                    "thrust_lr": [float(rep.thrust_left[k]), float(rep.thrust_right[k])],
                    "trail_xy": rep.xy_path[: k + 1].tolist() if k >= 2 else None,
                    "cam_loc": cam_loc,
                    "cam_target": cam_tgt,
                    "lens_mm": lens,
                }
            )

    # 按 sim_time_s 排序，让相同海浪时刻的 4 个方法相邻连续渲染，直接命中海面网格更新缓存！
    blender_frames.sort(key=lambda item: item["sim_time_s"])
    print(f"[{job_name}] Rendering {len(blender_frames)} unique Cycles OptiX panes ({pane_w}x{pane_h}, {samples} spp)...")
    _run_blender_job(
        {
            "assets_dir": str(ASSETS_DIR),
            "width": pane_w,
            "height": pane_h,
            "samples": samples,
            "wave_bank": wave_bank,
            "frames": blender_frames,
            "skip_existing": True,
        },
        work_dir,
        job_name,
    )

    # 合成 1920×1080 2×2 视频 + 4 帧抽查总表
    sea = replays[0].sea_meta
    subtitle = (
        f"有效波高 Hs={sea['hs_m']:.2f} m  |  海流 {sea['current_speed_mps']:.2f} m/s  |  "
        f"船体总重 {sea['total_mass_kg']:.0f} kg"
    )
    sample_indices = sorted({0, max(1, max_sim_frames // 3), max(2, (2 * max_sim_frames) // 3), max_sim_frames - 1})
    sampled_canvases: list[Image.Image] = []
    coords = [(0, header_h), (pane_w, header_h), (0, header_h + pane_h), (pane_w, header_h + pane_h)]

    with FFmpegVideoWriter(out_path, total_w, total_h, fps=fps) as writer:
        last_arr: np.ndarray | None = None
        for step_idx in range(max_sim_frames):
            sim_t = float(step_idx) / float(fps)
            clipped_end = step_idx == (max_sim_frames - 1) and (max_sim_frames < max_avail)

            canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
            _draw_header_bar(canvas, title=title, subtitle=subtitle, clock_text=f"t = {sim_t:04.1f} s", height=header_h)

            for m_i, (rep, (ox, oy)) in enumerate(zip(replays, coords)):
                is_fin = step_idx >= (rep.num_frames - 1)
                k = min(step_idx, rep.num_frames - 1)
                with Image.open(pane_paths[m_i][k]) as raw_im:
                    raw_rgb = np.asarray(raw_im.convert("RGB"), dtype=np.uint8)
                pane_img = _annotate_quad_pane(
                    raw_rgb,
                    rep,
                    k,
                    is_finished=is_fin,
                    clipped_early=bool(clipped_end and not is_fin),
                    highlight_primary=(rep.method.key == "ap_ppo"),
                )
                canvas.paste(pane_img, (ox, oy))

            dc = ImageDraw.Draw(canvas)
            dc.line([(pane_w, header_h), (pane_w, total_h)], fill=(30, 41, 59), width=2)
            dc.line([(0, header_h + pane_h), (total_w, header_h + pane_h)], fill=(30, 41, 59), width=2)

            arr = np.asarray(canvas, dtype=np.uint8)
            writer.write(arr)
            last_arr = arr
            if step_idx in sample_indices:
                sampled_canvases.append(canvas.copy())

        if last_arr is not None:
            for _ in range(hold_frames):
                writer.write(last_arr)
        n_written = writer.frames_written

    preview_sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (1920, 1080), (15, 23, 42))
    for im, (px, py) in zip(sampled_canvases[:4], ((0, 0), (960, 0), (0, 540), (960, 540))):
        sheet.paste(im.resize((960, 540), Image.Resampling.LANCZOS), (px, py))
    sheet.save(preview_sheet_path)

    size_mb = round(out_path.stat().st_size / (1024.0 * 1024.0), 2)
    print(f"  [MP4 OK] {out_path.name}: 1920x1080@{fps}fps, {n_written/fps:.1f}s, {size_mb:.2f} MB")
    return {
        "name": out_path.name,
        "resolution": "1920x1080",
        "fps": fps,
        "frames": n_written,
        "duration_s": round(n_written / float(fps), 2),
        "size_mb": size_mb,
        "preview_path": str(preview_sheet_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }


def render_blender_dual_view_video(
    replay: EpisodeReplay,
    out_path: Path,
    preview_sheet_path: Path,
    work_dir: Path,
    *,
    job_name: str,
    title: str,
    fps: int = 20,
    end_hold_s: float = 2.0,
    samples: int = 20,
) -> dict[str, Any]:
    """渲染 1920×1080 AP-PPO 单泊位双视角真实海水近景特写视频（左：全景；右：船尾平滑跟随近景）。"""
    if fps != 20:
        raise ValueError(f"Simulation replays are sampled at 20 Hz (dt=0.05 s); fps must be 20, got {fps}.")
    total_w, total_h = 1920, 1080
    header_h, footer_h = 68, 128
    pane_w, pane_h = 960, total_h - header_h - footer_h  # 960x884

    n_sim = replay.num_frames
    hold_frames = int(round(end_hold_s * fps))
    frame_dir = work_dir / f"{job_name}_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    wave_bank = {"shared": _wave_field_to_dict(replay.wave_field)}

    chase = SmoothChaseCamera(base_distance=5.2, berth_distance=4.3, elevation=-22.5, yaw_offset_deg=22.0)
    blender_frames: list[dict[str, Any]] = []
    left_paths: list[Path] = []
    right_paths: list[Path] = []

    for k in range(n_sim):
        p_l = frame_dir / f"L_{k:04d}.png"
        p_r = frame_dir / f"R_{k:04d}.png"
        left_paths.append(p_l)
        right_paths.append(p_r)

        cam_ch = chase.update(replay.qpos[k])
        ch_loc = camera_world_position(cam_ch).tolist()
        ch_tgt = [float(v) for v in cam_ch.lookat]

        sim_t = float(replay.t[k])
        qp = replay.qpos[k].tolist()
        tlr = [float(replay.thrust_left[k]), float(replay.thrust_right[k])]

        # 同一时刻左右视角紧邻渲染，复用海面顶点更新缓存
        blender_frames.append(
            {
                "out_path": str(p_l),
                "wave_id": "shared",
                "sim_time_s": sim_t,
                "accent_hex": replay.method.color,
                "qpos": qp,
                "thrust_lr": tlr,
                "trail_xy": replay.xy_path[: k + 1].tolist() if k >= 2 else None,
                "cam_loc": [-11.5, -7.8, 6.0],
                "cam_target": [-2.0, 0.0, 0.15],
                "lens_mm": 34.0,
            }
        )
        blender_frames.append(
            {
                "out_path": str(p_r),
                "wave_id": "shared",
                "sim_time_s": sim_t,
                "accent_hex": replay.method.color,
                "qpos": qp,
                "thrust_lr": tlr,
                "trail_xy": replay.xy_path[: k + 1].tolist() if k >= 2 else None,  # 驱动真实 V 型扩散水波与双桨白沫
                "cam_loc": ch_loc,
                "cam_target": ch_tgt,
                "lens_mm": 36.0,
            }
        )

    print(f"[{job_name}] Rendering {len(blender_frames)} Cycles OptiX frames ({pane_w}x{pane_h}, {samples} spp)...")
    _run_blender_job(
        {
            "assets_dir": str(ASSETS_DIR),
            "width": pane_w,
            "height": pane_h,
            "samples": samples,
            "wave_bank": wave_bank,
            "frames": blender_frames,
            "skip_existing": True,
        },
        work_dir,
        job_name,
    )

    sea = replay.sea_meta
    subtitle = (
        f"方法：{replay.method.label}  |  有效波高 Hs={sea['hs_m']:.2f} m  |  "
        f"海流 {sea['current_speed_mps']:.2f} m/s  |  船体总重 {sea['total_mass_kg']:.0f} kg"
    )
    f_tag = load_ui_font(19, bold=True)
    f_lbl = load_ui_font(15, bold=False)
    f_val = load_ui_font(24, bold=True)
    f_st = load_ui_font(19, bold=True)
    c_pri = _hex_to_rgb_tuple(replay.method.color)

    sample_indices = sorted({0, max(1, n_sim // 3), max(2, (2 * n_sim) // 3), n_sim - 1})
    sampled_canvases: list[Image.Image] = []

    with FFmpegVideoWriter(out_path, total_w, total_h, fps=fps) as writer:
        last_arr: np.ndarray | None = None
        for k in range(n_sim):
            sim_t = float(replay.t[k])
            is_fin = k == (n_sim - 1)
            canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
            _draw_header_bar(canvas, title=title, subtitle=subtitle, clock_text=f"t = {sim_t:04.1f} s", height=header_h)

            with Image.open(left_paths[k]) as im_l_raw, Image.open(right_paths[k]) as im_r_raw:
                im_l = im_l_raw.convert("RGB")
                im_r = im_r_raw.convert("RGB")
            _draw_pill(ImageDraw.Draw(im_l, "RGBA"), 16, 14, "视角一：单泊位全景与动态波浪", f_tag, fill=(15, 23, 42, 200), accent_color=c_pri)
            _draw_pill(ImageDraw.Draw(im_r, "RGBA"), 16, 14, "视角二：船尾平滑跟随近景（6 自由度摇荡细节）", f_tag, fill=(15, 23, 42, 200), accent_color=c_pri)
            canvas.paste(im_l, (0, header_h))
            canvas.paste(im_r, (pane_w, header_h))

            fy = header_h + pane_h
            dc = ImageDraw.Draw(canvas, "RGBA")
            dc.line([(pane_w, header_h), (pane_w, fy)], fill=(30, 41, 59, 255), width=3)
            dc.rectangle([(0, fy), (total_w, total_h)], fill=(15, 23, 42, 255))
            dc.line([(0, fy), (total_w, fy)], fill=(51, 65, 85, 255), width=2)

            cur_f = float(max(replay.fender_force_n[k], replay.dock_force_n[k]))
            peak_so_far = float(max(float(np.max(replay.fender_force_n[: k + 1])), float(np.max(replay.dock_force_n[: k + 1]))))
            st_text, st_rgb = _status_text_and_color(replay, is_finished=is_fin)
            cards = [
                ("距泊位中心", f"{replay.dist_m[k]:.2f} m", (241, 245, 249)),
                ("航向偏角", f"{replay.yaw_err_deg[k]:.1f}°", (241, 245, 249)),
                ("实时横摇 / 纵摇", f"{replay.roll_deg[k]:+.1f}° / {replay.pitch_deg[k]:+.1f}°", (186, 230, 253)),
                ("左右桨真实推力", f"{replay.thrust_left[k]:+.0f} / {replay.thrust_right[k]:+.0f} N", (241, 245, 249)),
                (
                    "瞬时 / 峰值接触力",
                    f"{cur_f:.0f} / {peak_so_far:.0f} N",
                    (196, 62, 56) if peak_so_far > 180.0 else (134, 239, 172),
                ),
            ]
            for i, (lbl, val, v_rgb) in enumerate(cards):
                cx0 = 24 + i * 304
                if i > 0:
                    dc.line([(cx0 - 12, fy + 22), (cx0 - 12, total_h - 22)], fill=(51, 65, 85, 220), width=1)
                dc.text((cx0, fy + 22), lbl, fill=(148, 163, 184, 255), font=f_lbl)
                dc.text((cx0, fy + 52), val, fill=(v_rgb[0], v_rgb[1], v_rgb[2], 255), font=f_val)
            _draw_pill(dc, total_w - 24, fy + 40, st_text, f_st, fill=(st_rgb[0], st_rgb[1], st_rgb[2], 235), pad_x=18, pad_y=10, radius=9, align_right=True)

            arr = np.asarray(canvas, dtype=np.uint8)
            writer.write(arr)
            last_arr = arr
            if k in sample_indices:
                sampled_canvases.append(canvas.copy())

        if last_arr is not None:
            for _ in range(hold_frames):
                writer.write(last_arr)
        n_written = writer.frames_written

    preview_sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (1920, 1080), (15, 23, 42))
    for im, (px, py) in zip(sampled_canvases[:4], ((0, 0), (960, 0), (0, 540), (960, 540))):
        sheet.paste(im.resize((960, 540), Image.Resampling.LANCZOS), (px, py))
    sheet.save(preview_sheet_path)

    size_mb = round(out_path.stat().st_size / (1024.0 * 1024.0), 2)
    print(f"  [MP4 OK] {out_path.name}: 1920x1080@{fps}fps, {n_written/fps:.1f}s, {size_mb:.2f} MB")
    return {
        "name": out_path.name,
        "resolution": "1920x1080",
        "fps": fps,
        "frames": n_written,
        "duration_s": round(n_written / float(fps), 2),
        "size_mb": size_mb,
        "preview_path": str(preview_sheet_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Module 5 media with Blender 4.5 Cycles OptiX.")
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR / "videos" / "blender")
    parser.add_argument("--paper-media-dir", type=Path, default=PROJECT_ROOT / "paper" / "media" / "blender")
    parser.add_argument("--work-dir", type=Path, default=RUNS_DIR / "videos" / "_blender_cache")
    parser.add_argument("--only", nargs="*", default=["figures", "V1", "V2", "V3", "V4"])
    parser.add_argument("--video-samples", type=int, default=16)
    parser.add_argument("--figure-samples", type=int, default=56)
    parser.add_argument("--blender-exe", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()
    if args.blender_exe is not None:
        global BLENDER_EXE
        BLENDER_EXE = args.blender_exe

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.paper_media_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = args.out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    targets = set(args.only)

    mm = {m.key: m for m in DEFAULT_MODULE4_METHODS}
    ss = {s.key: s for s in DEFAULT_MODULE4_SCENARIOS}
    main_methods = [mm[k] for k in MAIN_COMPARISON_KEYS]
    abl_methods = [mm[k] for k in ABLATION_COMPARISON_KEYS]

    print("[INIT] Rolling out deterministic paired 6-DOF replays (zero-privileged seed=42)...")
    replays_ood_main = [rollout_episode_replay(m, ss["ood_degraded_plant"], seed=47075) for m in main_methods]
    replays_ext_main = [rollout_episode_replay(m, ss["extreme_ood"], seed=46075) for m in main_methods]
    replays_ood_abl = [rollout_episode_replay(m, ss["ood_degraded_plant"], seed=47022) for m in abl_methods]
    ap_ext = replays_ext_main[-1]

    manifest_path = args.out_dir / "module5_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"videos": [], "figures": []}
    manifest["render_engine"] = "Blender 4.5.10 LTS Cycles OptiX (RTX 4050)"
    manifest["fps"] = int(args.fps)

    if "figures" in targets:
        figs = render_blender_figures(
            ap_ext,
            replays_ood_main,
            args.out_dir,
            args.paper_media_dir,
            args.work_dir,
            samples=args.figure_samples,
        )
        manifest["figures"] = figs

    video_specs = [
        ("V1", "video_01_ood_degraded_main.mp4", "quad", replays_ood_main, "90 kg 超载退化船 + 2 级中浪（超分布工况）· 主对比四方法同起点靠泊", 30.5),
        ("V2", "video_02_extreme_ood_main.mp4", "quad", replays_ext_main, "4 级极端浪流（超分布海况）· 主对比四方法同起点抗浪靠泊", 22.0),
        ("V3", "video_03_ood_degraded_ablation.mp4", "quad", replays_ood_abl, "90 kg 超载退化船 + 2 级中浪（超分布工况）· 消融四方法同起点靠泊", 22.0),
        ("V4", "video_04_ap_ppo_dual_view_showcase.mp4", "dual", ap_ext, "AP-PPO 4 级极端浪流自主靠泊 · 单泊位全景与船尾近景双视角特写", 22.0),
    ]
    vid_by_tag = {v.get("tag"): v for v in manifest.get("videos", []) if isinstance(v, dict) and v.get("tag")}
    for tag, fname, kind, payload, title, dur_cap in video_specs:
        if tag not in targets:
            continue
        vpath = args.out_dir / fname
        pv = preview_dir / f"{Path(fname).stem}_check.png"
        if kind == "quad":
            info = render_blender_quad_video(
                payload,
                vpath,
                pv,
                args.work_dir,
                job_name=tag,
                title=title,
                fps=args.fps,
                max_sim_duration_s=dur_cap,
                samples=args.video_samples,
            )
        else:
            info = render_blender_dual_view_video(
                payload,
                vpath,
                pv,
                args.work_dir,
                job_name=tag,
                title=title,
                fps=args.fps,
                samples=args.video_samples,
            )
        dst = args.paper_media_dir / fname
        shutil.copy2(vpath, dst)
        info["tag"] = tag
        info["runs_path"] = str(vpath.relative_to(PROJECT_ROOT)).replace("\\", "/")
        info["paper_path"] = str(dst.relative_to(PROJECT_ROOT)).replace("\\", "/")
        vid_by_tag[tag] = info

    manifest["videos"] = [vid_by_tag[t] for t in ("V1", "V2", "V3", "V4") if t in vid_by_tag]
    manifest["elapsed_last_run_s"] = round(time.perf_counter() - t0, 1)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.keep_cache and args.work_dir.exists() and targets.issuperset({"figures", "V1", "V2", "V3", "V4"}):
        shutil.rmtree(args.work_dir, ignore_errors=True)
    print(f"[ALL DONE] Completed {sorted(targets)} in {manifest['elapsed_last_run_s']:.1f} s -> {manifest_path}")


if __name__ == "__main__":
    main()
