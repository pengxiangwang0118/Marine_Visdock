"""6-DOF 无人船靠泊策略批量评估、轨迹绘图、3D 关键帧连环画与 MP4 演示视频生成脚本。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from marine_visdock.algos import load_standalone_actor
from marine_visdock.envs import USVBerthingEnv

# 配置 Matplotlib 简体中文字体与负号显示
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FONT_PATHS = [
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
]


def load_pil_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in FONT_PATHS:
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def rollout_episode(
    env: USVBerthingEnv,
    actor: Any,
    seed: int,
    options: dict[str, Any] | None = None,
    record_frames: bool = False,
    frame_size: tuple[int, int] = (960, 540),
    device: str = "cpu",
) -> dict[str, Any]:
    """用独立部署态 Actor 跑完一整个 6-DOF 回合并记录全过程物理轨迹与可选 3D 帧。"""
    obs, info = env.reset(seed=seed, options=options)

    renderer: mujoco.Renderer | None = None
    opt: mujoco.MjvOption | None = None
    cam: mujoco.MjvCamera | None = None
    if record_frames:
        renderer = mujoco.Renderer(env.model, height=frame_size[1], width=frame_size[0])
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 0
        opt.geomgroup[2] = 1
        opt.sitegroup[:] = 0
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [-2.0, 0.2, 0.2]
        cam.distance = 10.8
        cam.azimuth = 132.0
        cam.elevation = -31.0

    def _capture() -> np.ndarray:
        assert renderer is not None and opt is not None and cam is not None
        renderer.update_scene(env.data, camera=cam, scene_option=opt)
        return renderer.render().copy()

    st = env._last_state
    assert st is not None
    traj: dict[str, list[Any]] = {
        "t": [0.0],
        "x": [float(st.pos_world[0])],
        "y": [float(st.pos_world[1])],
        "z": [float(st.pos_world[2])],
        "roll_deg": [float(np.rad2deg(st.euler_rpy[0]))],
        "pitch_deg": [float(np.rad2deg(st.euler_rpy[1]))],
        "yaw_rad": [float(st.euler_rpy[2])],
        "yaw_deg": [float(np.rad2deg(st.euler_rpy[2]))],
        "u": [float(st.vel_body[0])],
        "v": [float(st.vel_body[1])],
        "speed": [float(st.speed_horizontal)],
        "r_deg": [float(np.rad2deg(st.vel_body[5]))],
        "t_left": [0.0],
        "t_right": [0.0],
        "dist": [float(info["dist_m"])],
        "fender_n": [0.0],
        "dock_n": [0.0],
        "hold_steps": [0],
    }
    frames: list[np.ndarray] = [_capture()] if record_frames else []

    ep_return = 0.0
    terminated = False
    truncated = False
    while not (terminated or truncated):
        act = actor.act_deterministic(obs, device=device)
        obs, reward, terminated, truncated, info = env.step(act)
        ep_return += float(reward)
        st = env._last_state
        assert st is not None

        traj["t"].append(float(info["sim_time_s"]))
        traj["x"].append(float(st.pos_world[0]))
        traj["y"].append(float(st.pos_world[1]))
        traj["z"].append(float(st.pos_world[2]))
        traj["roll_deg"].append(float(np.rad2deg(st.euler_rpy[0])))
        traj["pitch_deg"].append(float(np.rad2deg(st.euler_rpy[1])))
        traj["yaw_rad"].append(float(st.euler_rpy[2]))
        traj["yaw_deg"].append(float(np.rad2deg(st.euler_rpy[2])))
        traj["u"].append(float(st.vel_body[0]))
        traj["v"].append(float(st.vel_body[1]))
        traj["speed"].append(float(st.speed_horizontal))
        traj["r_deg"].append(float(np.rad2deg(st.vel_body[5])))
        traj["t_left"].append(float(st.thrust_actual[0]))
        traj["t_right"].append(float(st.thrust_actual[1]))
        traj["dist"].append(float(info["dist_m"]))
        traj["fender_n"].append(float(info["fender_force_n"]))
        traj["dock_n"].append(float(info["dock_force_n"]))
        traj["hold_steps"].append(int(info["hold_steps"]))
        if record_frames:
            frames.append(_capture())

    if renderer is not None:
        renderer.close()

    return {
        "event": str(info["event"]),
        "is_success": bool(info["is_success"]),
        "ep_return": ep_return,
        "duration_s": float(info["sim_time_s"]),
        "steps": int(info["step"]),
        "terminal_dist_m": float(info["dist_m"]),
        "terminal_yaw_err_deg": float(info["yaw_err_deg"]),
        "terminal_speed_mps": float(info["speed_mps"]),
        "max_fender_force_n": float(info["max_fender_force_ep_n"]),
        "max_dock_force_n": float(info["max_dock_force_ep_n"]),
        "energy_acc": float(info["energy_acc"]),
        "smooth_acc": float(info["smooth_acc"]),
        "traj": traj,
        "frames": frames,
    }


def draw_berth_geometry(ax: plt.Axes) -> None:
    """在平面图上按真实米制坐标绘制 U 型混凝土码头、橡胶护舷与绿色泊位框。"""
    # 混凝土三面码头（对齐 usv_berthing.xml）
    ax.add_patch(
        patches.Rectangle((1.60, -2.45), 0.90, 4.90, facecolor="#8d949e", edgecolor="#48505a", lw=1.2, zorder=2)
    )
    ax.add_patch(
        patches.Rectangle((-1.60, 1.25), 3.20, 1.20, facecolor="#8d949e", edgecolor="#48505a", lw=1.2, zorder=2)
    )
    ax.add_patch(
        patches.Rectangle((-1.60, -2.45), 3.20, 1.20, facecolor="#8d949e", edgecolor="#48505a", lw=1.2, zorder=2)
    )
    # 橙黄色橡胶护舷
    ax.add_patch(
        patches.FancyBboxPatch(
            (1.40, -1.10), 0.24, 2.20, boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor="#f08c18", edgecolor="#9c5400", lw=1.0, zorder=3
        )
    )
    ax.add_patch(
        patches.FancyBboxPatch(
            (-1.45, 1.06), 2.83, 0.24, boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor="#f08c18", edgecolor="#9c5400", lw=1.0, zorder=3
        )
    )
    ax.add_patch(
        patches.FancyBboxPatch(
            (-1.45, -1.30), 2.83, 0.24, boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor="#f08c18", edgecolor="#9c5400", lw=1.0, zorder=3
        )
    )
    for sy in (1.26, -1.26):
        ax.add_patch(patches.Circle((-1.58, sy), 0.15, facecolor="#f08c18", edgecolor="#9c5400", lw=1.0, zorder=3))
    # 目标绿色泊位框 (2.4 m x 1.6 m) 与中心星标
    ax.add_patch(
        patches.Rectangle(
            (-1.20, -0.80), 2.40, 1.60,
            facecolor="#24c76a", alpha=0.22, edgecolor="#11994c", lw=1.6, ls="--", zorder=1
        )
    )
    ax.scatter([0.0], [0.0], marker="*", s=180, color="#0c8c42", edgecolor="white", lw=0.8, zorder=6, label="目标泊位中心 (0,0)")


def draw_catamaran_outline(
    ax: plt.Axes, x: float, y: float, yaw: float, color: str, alpha: float = 0.75, lw: float = 1.2
) -> None:
    """在平面图上按真实 2.0m x 1.08m 尺寸绘制双体船俯视轮廓（含船头尖向指示）。"""
    # 简化多边形表达双体轮廓 + 船头指向标
    pts_local = np.array(
        [
            [-1.00, -0.54],
            [0.65, -0.54],
            [1.00, -0.40],
            [1.00, -0.25],
            [0.65, -0.25],
            [0.65, 0.25],
            [1.00, 0.25],
            [1.00, 0.40],
            [0.65, 0.54],
            [-1.00, 0.54],
        ]
    )
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    pts_w = (pts_local @ rot.T) + np.array([x, y])
    poly = patches.Polygon(pts_w, closed=True, facecolor=color, edgecolor="#1b2631", alpha=alpha, lw=lw, zorder=5)
    ax.add_patch(poly)


def plot_training_and_trajectories(
    train_summary: dict[str, Any],
    showcase_runs: list[tuple[str, dict[str, Any]]],
    featured_run: dict[str, Any],
    eval_stats: dict[str, Any],
    out_path: Path,
) -> None:
    """生成 16:9 高清 1600x900 综合分析图：训练收敛曲线 + 推力/航速时历 + 6 工况平面轨迹。"""
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="#f8fafc")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.30)

    # ---------- 左上：训练收敛曲线（回报 & 成功率 + 课程晋级竖线） ----------
    ax_tr = fig.add_subplot(gs[0, 0])
    hist = train_summary["history"]
    steps_k = np.array([h["global_step"] / 1000.0 for h in hist])
    rets = np.array([h["mean_return"] for h in hist])
    srs = np.array([h["success_rate"] * 100.0 for h in hist])
    stages = [h["stage"] for h in hist]

    l1 = ax_tr.plot(steps_k, rets, color="#1f6feb", lw=2.2, label="近40局平均回报")
    ax_tr.set_xlabel("训练总步数 (千步, k steps)", fontsize=10.5)
    ax_tr.set_ylabel("回合平均回报", color="#1f6feb", fontsize=10.5)
    ax_tr.tick_params(axis="y", labelcolor="#1f6feb")
    ax_tr.grid(True, ls="--", alpha=0.35)

    ax_sr = ax_tr.twinx()
    l2 = ax_sr.plot(steps_k, srs, color="#139a43", lw=2.2, label="近40局靠泊成功率 (%)")
    ax_sr.set_ylabel("靠泊成功率 (%)", color="#139a43", fontsize=10.5)
    ax_sr.tick_params(axis="y", labelcolor="#139a43")
    ax_sr.set_ylim(-5, 108)

    # 标出课程晋级时刻
    for idx in range(1, len(stages)):
        if stages[idx] != stages[idx - 1]:
            ax_tr.axvline(steps_k[idx], color="#d97706", ls="--", lw=1.6)
            ax_tr.text(
                steps_k[idx] + 4.0,
                max(rets) * 0.85,
                f"课程晋级 -> {stages[idx]}",
                color="#b45309",
                fontsize=9.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fffbeb", ec="#f59e0b", alpha=0.92),
            )

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax_tr.legend(lines, labels, loc="lower right", fontsize=9.5, framealpha=0.92)
    ax_tr.set_title("1. 静水 6-DOF PPO 训练收敛与课程自动晋级曲线", fontsize=12, fontweight="bold", pad=8)

    # ---------- 左下：典型侧向大偏角入坞的双桨推力、航速与倾角时历 ----------
    ax_ts = fig.add_subplot(gs[1, 0])
    tr = featured_run["traj"]
    t_arr = np.asarray(tr["t"])
    ax_ts.plot(t_arr, tr["t_left"], color="#2563eb", lw=1.9, label="左桨实际推力 (N)")
    ax_ts.plot(t_arr, tr["t_right"], color="#ea580c", lw=1.9, label="右桨实际推力 (N)")
    ax_ts.axhline(0.0, color="#64748b", lw=0.8, ls=":")
    ax_ts.set_xlabel("靠泊时间 t (s)", fontsize=10.5)
    ax_ts.set_ylabel("双桨推力 (N)", fontsize=10.5)
    ax_ts.set_ylim(-80, 135)
    ax_ts.grid(True, ls="--", alpha=0.35)

    ax_sp = ax_ts.twinx()
    ax_sp.plot(t_arr, tr["speed"], color="#0f766e", lw=2.0, ls="-.", label="水平航速 (m/s)")
    ax_sp.plot(t_arr, tr["dist"], color="#7c3aed", lw=1.6, ls="--", label="距泊位距离 (m)")
    ax_sp.set_ylabel("航速 (m/s) / 距离 (m)", color="#0f766e", fontsize=10.5)
    ax_sp.tick_params(axis="y", labelcolor="#0f766e")

    h1, lb1 = ax_ts.get_legend_handles_labels()
    h2, lb2 = ax_sp.get_legend_handles_labels()
    ax_ts.legend(h1 + h2, lb1 + lb2, loc="upper right", fontsize=8.8, ncol=2, framealpha=0.92)
    ax_ts.set_title(
        f"2. 典型侧向偏角入坞控桨与减速曲线（耗时 {featured_run['duration_s']:.1f}s，终差 {featured_run['terminal_dist_m']*100:.1f}cm）",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )

    # ---------- 右侧整列：6 组多姿态 6-DOF 自主靠泊平面轨迹图 ----------
    ax_map = fig.add_subplot(gs[:, 1])
    ax_map.set_facecolor("#e6f2fa")
    draw_berth_geometry(ax_map)

    palette = ["#2563eb", "#dc2626", "#7c3aed", "#0891b2", "#ca8a04", "#059669"]
    for idx, (name, run) in enumerate(showcase_runs):
        col = palette[idx % len(palette)]
        rt = run["traj"]
        xs, ys, yaws = rt["x"], rt["y"], rt["yaw_rad"]
        status = "成功" if run["is_success"] else run["event"]
        lbl = f"{name} [{status}, {run['duration_s']:.1f}s, {run['terminal_dist_m']*100:.0f}cm/{run['terminal_yaw_err_deg']:.1f}°]"
        ax_map.plot(xs, ys, color=col, lw=2.3, alpha=0.92, label=lbl, zorder=4)
        # 起点船体姿态与终点船体姿态
        draw_catamaran_outline(ax_map, xs[0], ys[0], yaws[0], color=col, alpha=0.35, lw=1.0)
        if idx == 0:
            # 为第一条重点展示曲线添加沿程虚影，直观展示摆正入坞动作
            for k in np.linspace(1, len(xs) - 2, 4, dtype=int):
                draw_catamaran_outline(ax_map, xs[k], ys[k], yaws[k], color=col, alpha=0.22, lw=0.8)
            draw_catamaran_outline(ax_map, xs[-1], ys[-1], yaws[-1], color="#16a34a", alpha=0.65, lw=1.4)

    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlim(-8.6, 3.0)
    ax_map.set_ylim(-5.0, 5.4)
    ax_map.set_xlabel("港区纵向 X (m) —— 船头最终朝 +X 进坞", fontsize=11)
    ax_map.set_ylabel("港区横向 Y (m)", fontsize=11)
    ax_map.grid(True, ls=":", color="#94a3b8", alpha=0.45)
    ax_map.legend(loc="lower left", fontsize=8.6, framealpha=0.95, title="6 组典型起始位姿实测轨迹", title_fontsize=9.4)

    summary_txt = (
        f"50 局随机测试统计 ({eval_stats['stage']})\n"
        f"• 成功率: {eval_stats['success_rate']*100:.1f}%  |  撞击率: {eval_stats['crash_rate']*100:.1f}%\n"
        f"• 成功局平均终差: {eval_stats['mean_success_dist_cm']:.1f} cm, {eval_stats['mean_success_yaw_deg']:.1f}°\n"
        f"• 护舷力均值: {eval_stats['mean_max_fender_n']:.1f} N (混凝土撞击 {eval_stats['hard_dock_hit_episodes']} 局)\n"
        f"• 成功局平均靠泊耗时: {eval_stats['mean_success_duration_s']:.1f} s"
    )
    ax_map.text(
        -8.35,
        5.15,
        summary_txt,
        va="top",
        ha="left",
        fontsize=9.3,
        bbox=dict(boxstyle="round,pad=0.42", fc="white", ec="#0284c7", lw=1.3, alpha=0.95),
        zorder=8,
    )
    ax_map.set_title("3. 6-DOF 双体清洁船多姿态静水自主靠泊平面轨迹实测", fontsize=12.5, fontweight="bold", pad=8)

    fig.suptitle(
        "模块二阶段验收：静水 6-DOF 无人船 PPO 基线训练收敛与自主靠泊轨迹实测",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.915, bottom=0.075)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def render_3d_filmstrip(featured_run: dict[str, Any], out_path: Path, hold_duration_s: float = 1.5) -> None:
    """将重点靠泊回合的 6 个关键时刻拼成 1600x900 宽屏 2x3 实景连环画（带清晰中文 HUD）。"""
    frames = featured_run["frames"]
    tr = featured_run["traj"]
    n = len(frames)
    assert n >= 6

    # 选取 6 个有代表性的阶段帧：起点、转向、临口、入坞、减速对正、停稳成功
    indices = [
        0,
        int(0.18 * (n - 1)),
        int(0.38 * (n - 1)),
        int(0.58 * (n - 1)),
        int(0.80 * (n - 1)),
        n - 1,
    ]
    stage_names = [
        "① 港外侧向大偏角出发",
        "② 双桨差速转向对准泊口",
        "③ 平稳对口滑入 U 型泊位",
        "④ 倒车制动减速纠偏",
        "⑤ 进入泊位中心精停保持",
        f"⑥ 连续停稳 {hold_duration_s:.1f}s 靠泊成功",
    ]

    canvas_w, canvas_h = 1600, 900
    header_h = 54
    pad = 12
    cell_w = (canvas_w - 4 * pad) // 3
    cell_h = (canvas_h - header_h - 3 * pad) // 2

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 24, 34))
    draw = ImageDraw.Draw(canvas)
    title_font = load_pil_font(24)
    label_font = load_pil_font(17)
    hud_font = load_pil_font(14)

    title_str = (
        f"6-DOF 无人清洁船自主靠泊 3D 实景关键帧序列"
        f"（起点 x={tr['x'][0]:.1f}m, y={tr['y'][0]:+.1f}m, 偏航 {tr['yaw_deg'][0]:+.0f}° → 停稳终差 {featured_run['terminal_dist_m']*100:.1f}cm）"
    )
    draw.text((pad + 4, 12), title_str, fill=(242, 246, 252), font=title_font)

    for slot, (idx, st_name) in enumerate(zip(indices, stage_names)):
        r = slot // 3
        c = slot % 3
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)

        img = Image.fromarray(frames[idx]).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        canvas.paste(img, (x0, y0))

        # 顶部半透明标题条 + 底部实时物理 HUD 条
        overlay = Image.new("RGBA", (cell_w, cell_h), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        odraw.rectangle([(0, 0), (cell_w, 32)], fill=(12, 20, 32, 195))
        odraw.rectangle([(0, cell_h - 30), (cell_w, cell_h)], fill=(12, 20, 32, 195))
        odraw.text((10, 6), st_name, fill=(250, 250, 255, 255), font=label_font)
        hud_txt = (
            f"t={tr['t'][idx]:4.1f}s | 距心 {tr['dist'][idx]:4.2f}m | "
            f"偏航 {tr['yaw_deg'][idx]:+5.1f}° | 航速 {tr['speed'][idx]:4.2f}m/s | "
            f"护舷力 {tr['fender_n'][idx]:4.1f}N"
        )
        odraw.text((10, cell_h - 24), hud_txt, fill=(147, 235, 188, 255), font=hud_font)

        tile = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
        canvas.paste(tile, (x0, y0))
        draw.rectangle([(x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1)], outline=(70, 95, 125), width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def export_mp4_video(featured_run: dict[str, Any], out_mp4: Path, fps: int = 20) -> bool:
    """用 ffmpeg 将 3D 帧序列编码为 H.264 MP4 演示视频（附实时物理 HUD）。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    frames = featured_run["frames"]
    tr = featured_run["traj"]
    h, w, _ = frames[0].shape
    font = load_pil_font(20)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    for idx, frame in enumerate(frames):
        img = Image.fromarray(frame).convert("RGBA")
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        od.rectangle([(0, h - 42), (w, h)], fill=(12, 20, 32, 195))
        txt = (
            f"6-DOF 无人清洁船自主靠泊 | t={tr['t'][idx]:4.1f}s | 距离={tr['dist'][idx]:4.2f}m | "
            f"偏航={tr['yaw_deg'][idx]:+5.1f}° | 航速={tr['speed'][idx]:4.2f}m/s | "
            f"推力=[{tr['t_left'][idx]:+5.1f}, {tr['t_right'][idx]:+5.1f}]N | 护舷力={tr['fender_n'][idx]:4.1f}N"
        )
        od.text((16, h - 34), txt, fill=(236, 248, 255, 255), font=font)
        comp = Image.alpha_composite(img, ov).convert("RGB")
        proc.stdin.write(comp.tobytes())
    proc.stdin.close()
    return proc.wait() == 0


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate and visualize trained 6-DOF berthing actor.")
    p.add_argument("--run-dir", type=str, default="runs/calm_ppo_baseline")
    p.add_argument("--actor-file", type=str, default="best_actor.pt")
    p.add_argument("--stage", type=str, default="calm_std")
    p.add_argument("--n-eval", type=int, default=50)
    p.add_argument("--artifact-dir", type=str, default="")
    p.add_argument("--prev-summary", type=str, default="")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    actor_path = run_dir / args.actor_file
    summary_path = run_dir / "train_summary.json"
    actor, meta = load_standalone_actor(actor_path, device="cpu")
    with summary_path.open("r", encoding="utf-8") as f:
        train_summary = json.load(f)

    if args.prev_summary:
        with Path(args.prev_summary).open("r", encoding="utf-8") as f:
            prev_summary = json.load(f)
        prev_hist = list(prev_summary.get("history", []))
        offset = int(prev_hist[-1]["global_step"]) if prev_hist else 0
        stitched = prev_hist + [
            {**rec, "global_step": int(rec["global_step"]) + offset}
            for rec in train_summary.get("history", [])
        ]
        train_summary = {**train_summary, "history": stitched}

    # 1. 批量 50 局随机测试（部署态纯 Actor，完全脱离 Critic）
    env = USVBerthingEnv(curriculum_stage=args.stage)
    try:
        results = []
        for i in range(args.n_eval):
            res = rollout_episode(env, actor, seed=1000 + i, record_frames=False)
            results.append(res)

        succ_runs = [r for r in results if r["is_success"]]
        crash_runs = [r for r in results if r["event"] in ("dock_crash", "fender_crash", "capsize")]
        timeout_runs = [r for r in results if r["event"] == "timeout"]
        hard_dock_hits = sum(1 for r in results if r["max_dock_force_n"] > 1.0)

        eval_stats = {
            "stage": args.stage,
            "n_episodes": len(results),
            "actor_meta": meta,
            "success_rate": len(succ_runs) / len(results),
            "crash_rate": len(crash_runs) / len(results),
            "timeout_rate": len(timeout_runs) / len(results),
            "hard_dock_hit_episodes": hard_dock_hits,
            "mean_return": float(np.mean([r["ep_return"] for r in results])),
            "mean_terminal_dist_cm": float(np.mean([r["terminal_dist_m"] * 100.0 for r in results])),
            "mean_terminal_yaw_deg": float(np.mean([r["terminal_yaw_err_deg"] for r in results])),
            "mean_success_dist_cm": float(
                np.mean([r["terminal_dist_m"] * 100.0 for r in succ_runs]) if succ_runs else 0.0
            ),
            "mean_success_yaw_deg": float(
                np.mean([r["terminal_yaw_err_deg"] for r in succ_runs]) if succ_runs else 0.0
            ),
            "mean_success_duration_s": float(
                np.mean([r["duration_s"] for r in succ_runs]) if succ_runs else 0.0
            ),
            "mean_max_fender_n": float(np.mean([r["max_fender_force_n"] for r in results])),
            "p95_max_fender_n": float(np.percentile([r["max_fender_force_n"] for r in results], 95)),
            "mean_energy": float(np.mean([r["energy_acc"] for r in results])),
            "mean_smoothness": float(np.mean([r["smooth_acc"] for r in results])),
        }
        with (run_dir / f"eval_{args.stage}.json").open("w", encoding="utf-8") as f:
            json.dump(eval_stats, f, ensure_ascii=False, indent=2)

        # 2. 运行 6 组典型起始位姿用于可视化展示（含左舷、右舷、大偏角）
        canonical_cases = [
            ("左舷大偏角 (-6.2, +2.4, -35°)", {"init_pos": (-6.2, 2.4, 0.0), "init_yaw": np.deg2rad(-35.0), "init_vel_body": np.zeros(6)}),
            ("右舷大偏角 (-6.2, -2.4, +40°)", {"init_pos": (-6.2, -2.4, 0.0), "init_yaw": np.deg2rad(40.0), "init_vel_body": np.zeros(6)}),
            ("左侧逆角 (-5.0, +2.8, +55°)", {"init_pos": (-5.0, 2.8, 0.0), "init_yaw": np.deg2rad(55.0), "init_vel_body": np.zeros(6)}),
            ("右侧逆角 (-5.0, -2.8, -55°)", {"init_pos": (-5.0, -2.8, 0.0), "init_yaw": np.deg2rad(-55.0), "init_vel_body": np.zeros(6)}),
            ("远距偏航 (-7.2, +1.0, -65°)", {"init_pos": (-7.2, 1.0, 0.0), "init_yaw": np.deg2rad(-65.0), "init_vel_body": np.zeros(6)}),
            ("正对微偏 (-5.8, -0.5, +15°)", {"init_pos": (-5.8, -0.5, 0.0), "init_yaw": np.deg2rad(15.0), "init_vel_body": np.zeros(6)}),
        ]
        showcase_runs: list[tuple[str, dict[str, Any]]] = []
        for idx, (label, opts) in enumerate(canonical_cases):
            # 第 1 个典型场景同时录制 3D 高清帧用于连环画与 MP4
            r = rollout_episode(
                env, actor, seed=2000 + idx, options=opts, record_frames=(idx == 0), frame_size=(960, 540)
            )
            showcase_runs.append((label, r))

        featured_run = showcase_runs[0][1]
        hold_duration_s = float(env.hold_duration_s)
    finally:
        env.close()

    # 3. 绘图、生成 3D 连环画与 MP4 演示视频
    fig1_path = run_dir / "calm_ppo_training_and_trajectories.png"
    fig2_path = run_dir / "calm_ppo_berthing_filmstrip_3d.png"
    mp4_path = run_dir / "berthing_demo_calm.mp4"

    plot_training_and_trajectories(train_summary, showcase_runs, featured_run, eval_stats, fig1_path)
    render_3d_filmstrip(featured_run, fig2_path, hold_duration_s=hold_duration_s)
    mp4_ok = export_mp4_video(featured_run, mp4_path, fps=20)

    if args.artifact_dir:
        art = Path(args.artifact_dir)
        art.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fig1_path, art / fig1_path.name)
        shutil.copy2(fig2_path, art / fig2_path.name)

    print(json.dumps(eval_stats, ensure_ascii=False, indent=2))
    print(f"[FIG1] {fig1_path.resolve()}")
    print(f"[FIG2] {fig2_path.resolve()}")
    print(f"[MP4 ] {mp4_path.resolve()} (ok={mp4_ok})")


if __name__ == "__main__":
    main()
