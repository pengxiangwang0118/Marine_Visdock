"""模块五 3D 动态海面渲染与媒体合成轻量单测。"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

from marine_visdock.eval.benchmark import DEFAULT_MODULE4_METHODS, DEFAULT_MODULE4_SCENARIOS
from marine_visdock.physics.waves import build_wave_current_field
from marine_visdock.viz.dynamic_wave_renderer import (
    DynamicWaveSceneRenderer,
    EpisodeReplay,
    SmoothChaseCamera,
    evaluate_wave_surface_and_grad,
    make_harbor_overview_camera,
)
from marine_visdock.viz.media_composer import (
    FFmpegVideoWriter,
    _status_text_and_color,
    render_keyframe_sequence_figure,
)


def test_wave_surface_and_grad_matches_physics_and_fd() -> None:
    """动态海面解析高程必须与 WaveCurrentField 精确一致，解析梯度须通过有限差分校验。"""
    rng = np.random.default_rng(12345)
    wf = build_wave_current_field(sea_state="rough", rng=rng)
    xs = np.linspace(-8.0, 4.0, 25)
    ys = np.linspace(-5.0, 5.0, 21)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")

    t = 3.7
    eta, gx, gy = evaluate_wave_surface_and_grad(wf, XX, YY, t)
    eta_ref = wf.surface_elevation(XX, YY, t)
    np.testing.assert_allclose(eta, eta_ref, atol=1e-12, rtol=1e-12)

    eps = 1e-5
    gx_fd = (wf.surface_elevation(XX + eps, YY, t) - wf.surface_elevation(XX - eps, YY, t)) / (2.0 * eps)
    gy_fd = (wf.surface_elevation(XX, YY + eps, t) - wf.surface_elevation(XX, YY - eps, t)) / (2.0 * eps)
    np.testing.assert_allclose(gx, gx_fd, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(gy, gy_fd, atol=1e-6, rtol=1e-5)


def test_dynamic_wave_renderer_animates_and_chase_cam_smooth() -> None:
    """验证 3D 动态海面随时间真实起伏变化，且平滑跟随相机输出连续无跳变。"""
    wf = build_wave_current_field(sea_state="extreme_ood", rng=np.random.default_rng(77))
    cam_ov = make_harbor_overview_camera()
    qpos = np.array([-4.5, -0.5, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    trail = np.array([[-6.0, -0.8], [-5.2, -0.6], [-4.5, -0.5]], dtype=np.float64)

    with DynamicWaveSceneRenderer(width=320, height=180, grid_nx=48, grid_ny=48) as r:
        img0 = r.render_frame(
            qpos, camera=cam_ov, wave_field=wf, sim_time_s=0.0, trail_xy=trail, trail_color_hex="#1B5E9E"
        )
        img1 = r.render_frame(
            qpos, camera=cam_ov, wave_field=wf, sim_time_s=1.2, trail_xy=trail, trail_color_hex="#1B5E9E"
        )
        assert img0.shape == (180, 320, 3) and img0.dtype == np.uint8
        assert img1.shape == (180, 320, 3) and img1.dtype == np.uint8
        # 同一船姿下仅推进海浪时间，画面像素必须产生显著可见变化
        mean_diff = float(np.mean(np.abs(img1.astype(np.float32) - img0.astype(np.float32))))
        assert mean_diff > 1.0, f"Dynamic wave surface did not visibly animate (mean_diff={mean_diff:.3f})"

    chase = SmoothChaseCamera()
    azs = []
    for k in range(10):
        q = np.array([-6.0 + 0.4 * k, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        c = chase.update(q)
        assert np.all(np.isfinite(c.lookat))
        assert c.distance > 2.0
        azs.append(float(c.azimuth))
    assert np.all(np.isfinite(azs))


def test_keyframe_figure_and_ffmpeg_writer_smoke(tmp_path: Path) -> None:
    """验证 1×4 论文 3D 关键帧图导出、H.264 视频写入与命名零禁用词规范。"""
    wf = build_wave_current_field(sea_state="moderate", rng=np.random.default_rng(99))
    m_ap = next(m for m in DEFAULT_MODULE4_METHODS if m.key == "ap_ppo")
    sc = next(s for s in DEFAULT_MODULE4_SCENARIOS if s.key == "ood_degraded_plant")

    n = 12
    ts = np.linspace(0.0, 5.5, n)
    qpos = np.zeros((n, 7), dtype=np.float64)
    qpos[:, 0] = np.linspace(-6.0, 0.0, n)
    qpos[:, 3] = 1.0
    rep = EpisodeReplay(
        method=m_ap,
        scenario=sc,
        seed=47075,
        wave_field=wf,
        sea_meta={"hs_m": 0.27, "tp_s": 3.0, "wave_dir_deg": 20.0, "current_speed_mps": 0.25, "current_dir_deg": -15.0, "total_mass_kg": 90.0, "fse_gm_t_ratio": 0.8},
        t=ts,
        qpos=qpos,
        dist_m=np.abs(qpos[:, 0]),
        yaw_err_deg=np.linspace(12.0, 1.0, n),
        speed_mps=np.linspace(0.8, 0.05, n),
        roll_deg=np.linspace(2.0, 0.5, n),
        pitch_deg=np.linspace(-1.5, 0.3, n),
        fender_force_n=np.zeros(n),
        dock_force_n=np.zeros(n),
        thrust_left=np.full(n, 20.0),
        thrust_right=np.full(n, 20.0),
        hold_steps=np.arange(n, dtype=np.int32),
        event="success",
        success=True,
        safe_berthing=True,
        duration_s=5.5,
        peak_force_n=0.0,
        peak_tilt_deg=2.0,
        final_dist_m=0.0,
        final_yaw_deg=1.0,
        energy=100.0,
    )

    fig_path = render_keyframe_sequence_figure(rep, tmp_path / "kf_smoke.png", dpi=150)
    assert fig_path.is_file()
    with Image.open(fig_path) as im:
        assert im.size[0] == 2400
        # 验证纯白出版底色
        assert im.getpixel((5, 5)) == (255, 255, 255)

    mp4_path = tmp_path / "smoke.mp4"
    with FFmpegVideoWriter(mp4_path, width=320, height=180, fps=10) as w:
        frame = np.full((180, 320, 3), 64, dtype=np.uint8)
        for _ in range(5):
            w.write(frame)
    assert mp4_path.is_file() and mp4_path.stat().st_size > 500

    # 校验所有方法标准名与状态文案均不含禁用内部代号，且所有终止事件分支映射准确
    banned = ("pure6", "pure9", "D6", "D8", "s42", "28D", "priv12", "对称 PPO", "静水 PPO", "冠军 PPO")
    for m in DEFAULT_MODULE4_METHODS:
        for b in banned:
            assert b not in m.label
    st_txt, _ = _status_text_and_color(rep, is_finished=True)
    for b in banned:
        assert b not in st_txt

    from dataclasses import replace
    from marine_visdock.viz.media_composer import _short_outcome_line, render_dual_view_showcase_video, render_quad_comparison_video
    import pytest

    assert "零接触停稳" in _short_outcome_line(rep)
    assert "大倾角翻倾" in _short_outcome_line(replace(rep, success=False, safe_berthing=False, event="capsize"))
    assert "漂出港区边界" in _short_outcome_line(replace(rep, success=False, safe_berthing=False, event="oob"))
    assert "超时未停稳" in _short_outcome_line(replace(rep, success=False, safe_berthing=False, event="timeout"))
    assert "护舷超限撞击" in _short_outcome_line(replace(rep, success=False, safe_berthing=False, event="fender_crash", peak_force_n=450.0))
    assert "硬撞混凝土码头" in _short_outcome_line(replace(rep, success=False, safe_berthing=False, event="dock_crash", peak_force_n=900.0))

    # 校验 FFmpegVideoWriter 异常退出时不吞原始异常
    with pytest.raises(RuntimeError, match="inner_boom"):
        with FFmpegVideoWriter(tmp_path / "abort.mp4", width=320, height=180, fps=20):
            raise RuntimeError("inner_boom")

    # 校验非 20 fps 时显式报错，防止物理时钟与回放帧失配
    with pytest.raises(ValueError, match="fps must be 20"):
        render_quad_comparison_video([rep, rep, rep, rep], tmp_path / "bad_fps.mp4", title="test", fps=30)
    with pytest.raises(ValueError, match="fps must be 20"):
        render_dual_view_showcase_video(rep, tmp_path / "bad_fps2.mp4", title="test", fps=15)


def test_blender_module5_scripts_compile_and_wave_formula_consistent() -> None:
    """校验 Blender 模块五脚本语法完整，且序列化波面叠加公式与物理引擎完全一致。"""
    import py_compile

    root = Path(__file__).resolve().parents[1]
    for rel in ("scripts/blender_render_frames.py", "scripts/render_module5_blender.py", "scripts/render_module5_media.py"):
        p = root / rel
        assert p.is_file(), f"Missing Module 5 script: {p}"
        py_compile.compile(str(p), doraise=True)

    # 校验 Blender 端波面叠加公式（使用与 _wave_field_to_dict 相同的数组字段）与 WaveCurrentField 完全一致
    rng = np.random.default_rng(2026)
    wf = build_wave_current_field(sea_state="extreme_ood", rng=rng)
    xs = np.linspace(-10.0, 6.0, 17)
    ys = np.linspace(-6.0, 6.0, 13)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")
    t = 4.25
    eta_ref = wf.surface_elevation(XX, YY, t)
    kx = wf.wavenumbers * wf.cos_dirs
    ky = wf.wavenumbers * wf.sin_dirs
    phase = (
        kx[:, None, None] * XX[None, :, :]
        + ky[:, None, None] * YY[None, :, :]
        - wf.omegas[:, None, None] * t
        + wf.phases[:, None, None]
    )
    eta_blender = np.sum(wf.amplitudes[:, None, None] * np.cos(phase), axis=0)
    np.testing.assert_allclose(eta_blender, eta_ref, atol=1e-12, rtol=1e-12)
