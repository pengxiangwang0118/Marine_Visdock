"""模块五批量渲染入口：生成 3D 动态波浪对比视频（.mp4）与论文级 3D 靠泊关键帧序列图（.png）。

默认交付套件（基于已审定 seed=42 零特权部署模型）：
  1. `video_01_ood_degraded_main.mp4`        — 90 kg 极限退化船 + 2 级中浪（种子 47075）主对比四分屏
  2. `video_02_extreme_ood_main.mp4`         — 4 级极端浪流 OOD 海况（种子 46075）主对比四分屏
  3. `video_03_ood_degraded_ablation.mp4`    — 90 kg 极限退化船（种子 47022）消融四分屏对比
  4. `video_04_ap_ppo_dual_view_showcase.mp4`— AP-PPO 在 4 级极端浪流（种子 46075）下的双视角近景特写
  5. `fig_3d_keyframes_ap_ppo.png`           — AP-PPO 四阶段 3D 抗浪自主靠泊关键帧连环图（1×4，2400 px）
  6. `fig_3d_compare_ood_final.png`          — 90 kg 极限退化船四方法同海浪 3D 终态对照图（1×4，2400 px）

所有原始产物写入 `runs/videos/`，同步精选副本至 `paper/media/`，并导出 `module5_manifest.json` 留档。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
from typing import Any

from marine_visdock import PROJECT_ROOT, RUNS_DIR
from marine_visdock.eval.benchmark import (
    ABLATION_COMPARISON_KEYS,
    DEFAULT_MODULE4_METHODS,
    DEFAULT_MODULE4_SCENARIOS,
    MAIN_COMPARISON_KEYS,
    MethodSpec,
    ScenarioSpec,
)
from marine_visdock.viz.dynamic_wave_renderer import EpisodeReplay, rollout_episode_replay
from marine_visdock.viz.media_composer import (
    render_dual_view_showcase_video,
    render_keyframe_sequence_figure,
    render_method_comparison_figure,
    render_quad_comparison_video,
)


def _method_map() -> dict[str, MethodSpec]:
    return {m.key: m for m in DEFAULT_MODULE4_METHODS}


def _scenario_map() -> dict[str, ScenarioSpec]:
    return {s.key: s for s in DEFAULT_MODULE4_SCENARIOS}


def _replay_summary(rep: EpisodeReplay) -> dict[str, Any]:
    return {
        "method": rep.method.key,
        "label": rep.method.label,
        "scenario": rep.scenario.key,
        "seed": rep.seed,
        "event": rep.event,
        "success": rep.success,
        "safe_berthing": rep.safe_berthing,
        "duration_s": round(rep.duration_s, 2),
        "peak_force_n": round(rep.peak_force_n, 1),
        "peak_tilt_deg": round(rep.peak_tilt_deg, 1),
        "final_dist_m": round(rep.final_dist_m, 3),
        "final_yaw_deg": round(rep.final_yaw_deg, 1),
    }


def run_module5_suite(
    out_dir: Path,
    paper_media_dir: Path,
    *,
    fps: int = 20,
    max_quad_duration_s: float = 22.0,
    skip_videos: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    paper_media_dir.mkdir(parents=True, exist_ok=True)

    methods = _method_map()
    scenarios = _scenario_map()

    main_methods = [methods[k] for k in MAIN_COMPARISON_KEYS]
    ablation_methods = [methods[k] for k in ABLATION_COMPARISON_KEYS]
    sc_ood = scenarios["ood_degraded_plant"]
    sc_ext = scenarios["extreme_ood"]

    print("[1/5] Rolling out deterministic paired 6-DOF replays (zero-privileged seed=42)...")
    replays_ood_main = [rollout_episode_replay(m, sc_ood, seed=47075) for m in main_methods]
    replays_ext_main = [rollout_episode_replay(m, sc_ext, seed=46075) for m in main_methods]
    replays_ood_abl = [rollout_episode_replay(m, sc_ood, seed=47022) for m in ablation_methods]
    ap_ext_replay = replays_ext_main[-1]

    manifest: dict[str, Any] = {
        "fps": int(fps),
        "max_quad_duration_s": float(max_quad_duration_s),
        "replays": {
            "ood_degraded_main_47075": [_replay_summary(r) for r in replays_ood_main],
            "extreme_ood_main_46075": [_replay_summary(r) for r in replays_ext_main],
            "ood_degraded_ablation_47022": [_replay_summary(r) for r in replays_ood_abl],
        },
        "videos": [],
        "figures": [],
    }

    # --- 论文 3D 高清关键帧序列图（同步写入 runs/videos/ 与 paper/media/） ---
    print("[2/5] Rendering publication-grade 1x4 3D keyframe figures...")
    fig1_path = out_dir / "fig_3d_keyframes_ap_ppo.png"
    render_keyframe_sequence_figure(
        ap_ext_replay,
        fig1_path,
        stage_fractions=(0.0, 0.34, 0.68, 1.0),
        stage_titles=("初始迎浪对准", "抗流切入坞口", "近坞收油制动", "泊位居中停稳"),
    )
    fig2_path = out_dir / "fig_3d_compare_ood_final.png"
    render_method_comparison_figure(replays_ood_main, fig2_path)

    for fp in (fig1_path, fig2_path):
        dst = paper_media_dir / fp.name
        shutil.copy2(fp, dst)
        manifest["figures"].append(
            {
                "name": fp.name,
                "runs_path": str(fp.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "paper_path": str(dst.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "size_kb": round(fp.stat().st_size / 1024.0, 1),
            }
        )
        print(f"  [FIG] {fp.name} ({fp.stat().st_size / 1024.0:.1f} KB) -> synced to paper/media/")

    if not skip_videos:
        video_jobs = [
            (
                "V1",
                "video_01_ood_degraded_main.mp4",
                "quad",
                replays_ood_main,
                "90 kg 超载退化船 + 2 级中浪（超分布工况）· 主对比四方法同起点靠泊",
                max(max_quad_duration_s, 30.5),
            ),
            (
                "V2",
                "video_02_extreme_ood_main.mp4",
                "quad",
                replays_ext_main,
                "4 级极端浪流（超分布海况）· 主对比四方法同起点抗浪靠泊",
                max_quad_duration_s,
            ),
            (
                "V3",
                "video_03_ood_degraded_ablation.mp4",
                "quad",
                replays_ood_abl,
                "90 kg 超载退化船 + 2 级中浪（超分布工况）· 消融四方法同起点靠泊",
                max_quad_duration_s,
            ),
            (
                "V4",
                "video_04_ap_ppo_dual_view_showcase.mp4",
                "dual",
                ap_ext_replay,
                "AP-PPO 4 级极端浪流自主靠泊 · 港池全局与船尾近景双视角特写",
                max_quad_duration_s,
            ),
        ]

        for idx, (tag, fname, kind, payload, title, dur_cap) in enumerate(video_jobs, start=3):
            print(f"[{idx}/6] Rendering {tag} ({fname})...")
            vpath = out_dir / fname
            pv_path = preview_dir / f"{Path(fname).stem}_check.png"
            if kind == "quad":
                info = render_quad_comparison_video(
                    payload,
                    vpath,
                    title=title,
                    fps=fps,
                    max_sim_duration_s=dur_cap,
                    preview_sheet_path=pv_path,
                )
            else:
                info = render_dual_view_showcase_video(
                    payload,
                    vpath,
                    title=title,
                    fps=fps,
                    preview_sheet_path=pv_path,
                )
            dst = paper_media_dir / fname
            shutil.copy2(vpath, dst)
            manifest["videos"].append(
                {
                    "tag": tag,
                    "name": fname,
                    "runs_path": str(vpath.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "paper_path": str(dst.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "preview_path": str(pv_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "resolution": f"{info.width}x{info.height}",
                    "fps": info.fps,
                    "frames": info.num_frames,
                    "duration_s": round(info.duration_s, 2),
                    "size_mb": info.size_mb,
                }
            )
            print(
                f"  [MP4] {fname}: {info.width}x{info.height}@{info.fps}fps, "
                f"{info.duration_s:.1f}s, {info.size_mb:.2f} MB -> synced to {paper_media_dir.relative_to(PROJECT_ROOT).as_posix()}/"
            )

    manifest["elapsed_s"] = round(time.perf_counter() - t0, 1)
    manifest_path = out_dir / "module5_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[DONE] Module 5 media suite completed in {manifest['elapsed_s']:.1f} s -> {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Module 5 3D dynamic wave berthing videos and paper keyframe figures."
    )
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR / "videos" / "mujoco")
    parser.add_argument("--paper-media-dir", type=Path, default=PROJECT_ROOT / "paper" / "media" / "mujoco")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--max-quad-duration", type=float, default=22.0)
    parser.add_argument("--skip-videos", action="store_true")
    args = parser.parse_args()
    run_module5_suite(
        out_dir=args.out_dir,
        paper_media_dir=args.paper_media_dir,
        fps=args.fps,
        max_quad_duration_s=args.max_quad_duration,
        skip_videos=args.skip_videos,
    )


if __name__ == "__main__":
    main()
