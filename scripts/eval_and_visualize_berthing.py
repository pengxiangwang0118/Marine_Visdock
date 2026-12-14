"""6-DOF 无人船靠泊策略批量评估、顶刊轨迹图、3D 论文连环画与 MP4 演示视频生成脚本。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from marine_visdock.algos import load_standalone_actor
from marine_visdock.envs import USVBerthingEnv
from marine_visdock.viz import (
    PUB_COLORS,
    apply_pub_style,
    draw_catamaran_hull,
    draw_harbor_plan,
    set_panel_title,
    style_ax,
    style_twin_ax,
)

FONT_BOLD_PATHS = [
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
]
FONT_REG_PATHS = [
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
]


def load_pil_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = FONT_BOLD_PATHS if bold else FONT_REG_PATHS
    for p in paths:
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def _ema(arr: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float64)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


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


def plot_training_and_trajectories(
    train_summary: dict[str, Any],
    showcase_runs: list[tuple[str, dict[str, Any]]],
    featured_run: dict[str, Any],
    eval_stats: dict[str, Any],
    out_path: Path,
) -> None:
    """生成顶刊规范 16:9 (2400×1350, 150 DPI, 纯白底) 综合图：收敛曲线 + 控桨时历 + 平面轨迹。"""
    apply_pub_style()
    fig = plt.figure(figsize=(16.0, 9.0), dpi=150, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.02, 1.15], height_ratios=[1.0, 1.0], wspace=0.25, hspace=0.33)

    # ---------- (a) 左上：静水 PPO 训练收敛与课程晋级 ----------
    ax_tr = fig.add_subplot(gs[0, 0])
    style_ax(ax_tr, twin_right=True)
    hist = train_summary["history"]
    steps_k = np.array([h["global_step"] / 1000.0 for h in hist], dtype=np.float64)
    rets = np.array([h["mean_return"] for h in hist], dtype=np.float64)
    srs = np.array([h["success_rate"] * 100.0 for h in hist], dtype=np.float64)
    stages = [h["stage"] for h in hist]

    ax_tr.plot(steps_k, rets, color=PUB_COLORS["navy"], alpha=0.20, lw=0.9)
    l1 = ax_tr.plot(steps_k, _ema(rets, 0.22), color=PUB_COLORS["navy"], lw=2.0, label="近 40 局平均回报")
    ax_tr.set_xlabel(r"训练总步数 ($\times 10^3$ steps)")
    ax_tr.set_ylabel("回合平均回报", color=PUB_COLORS["navy"])
    ax_tr.tick_params(axis="y", colors=PUB_COLORS["navy"])

    ax_sr = ax_tr.twinx()
    style_twin_ax(ax_sr, PUB_COLORS["teal"])
    ax_sr.plot(steps_k, srs, color=PUB_COLORS["teal"], alpha=0.20, lw=0.9)
    l2 = ax_sr.plot(steps_k, _ema(srs, 0.22), color=PUB_COLORS["teal"], lw=2.0, ls="--", label="近 40 局靠泊成功率 (%)")
    ax_sr.set_ylabel("靠泊成功率 (%)")
    ax_sr.set_ylim(-5.0, 108.0)

    for idx in range(1, len(stages)):
        if stages[idx] != stages[idx - 1]:
            ax_tr.axvline(steps_k[idx], color=PUB_COLORS["ochre"], ls="--", lw=1.25)
            ax_tr.text(
                steps_k[idx] + 14.0,
                float(np.max(rets)) * 0.90,
                f"晋级至 {stages[idx]}",
                color=PUB_COLORS["ochre"],
                fontsize=8.6,
                va="top",
            )

    lines = l1 + l2
    ax_tr.legend(lines, [ln.get_label() for ln in lines], loc="lower right", frameon=True)
    set_panel_title(ax_tr, "(a)", "静水 6-DOF PPO 课程训练收敛曲线")

    # ---------- (b) 左下：典型侧向偏角入坞双桨推力与运动学时历 ----------
    ax_ts = fig.add_subplot(gs[1, 0])
    style_ax(ax_ts, twin_right=True)
    tr = featured_run["traj"]
    t_arr = np.asarray(tr["t"])
    ax_ts.axhline(0.0, color=PUB_COLORS["muted"], lw=0.75)
    l_tl = ax_ts.plot(t_arr, tr["t_left"], color=PUB_COLORS["navy"], lw=1.9, label="左桨推力 $T_L$ (N)")
    l_tr = ax_ts.plot(t_arr, tr["t_right"], color=PUB_COLORS["ochre"], lw=1.9, label="右桨推力 $T_R$ (N)")
    ax_ts.set_xlabel("靠泊时间 $t$ (s)")
    ax_ts.set_ylabel("实际推进器推力 $T$ (N)")
    ax_ts.set_xlim(0.0, float(t_arr[-1]) * 1.02)
    ax_ts.set_ylim(-75.0, 145.0)

    ax_sp = ax_ts.twinx()
    style_twin_ax(ax_sp, PUB_COLORS["teal"])
    l_sp = ax_sp.plot(t_arr, tr["speed"], color=PUB_COLORS["teal"], lw=1.8, ls="-.", label="水平航速 $U$ (m/s)")
    l_ds = ax_sp.plot(t_arr, tr["dist"], color=PUB_COLORS["plum"], lw=1.6, ls="--", label="距泊位中心 $d$ (m)")
    ax_sp.set_ylabel("航速 $U$ (m/s) / 距离 $d$ (m)")

    lines = l_tl + l_tr + l_sp + l_ds
    ax_ts.legend(lines, [ln.get_label() for ln in lines], loc="upper right", ncol=2, frameon=True, fontsize=8.1)
    set_panel_title(
        ax_ts,
        "(b)",
        rf"典型侧向入坞推力与制动曲线 ($t={featured_run['duration_s']:.1f}\ \mathrm{{s}},\ d={featured_run['terminal_dist_m']*100:.1f}\ \mathrm{{cm}}$)",
    )

    # ---------- (c) 右侧整列：工程海图风格多姿态静水靠泊平面轨迹 ----------
    ax_map = fig.add_subplot(gs[:, 1])
    draw_harbor_plan(ax_map, show_origin_label=True)

    palette = [
        PUB_COLORS["navy"],
        PUB_COLORS["crimson"],
        PUB_COLORS["plum"],
        PUB_COLORS["steel"],
        PUB_COLORS["ochre"],
        PUB_COLORS["teal"],
    ]
    lstyles = ["-", "-", "--", "--", "-.", "-."]
    ev_cn = {"success": "停稳", "dock_crash": "撞墙", "fender_crash": "撞护舷", "timeout": "超时"}
    for idx, (name, run) in enumerate(showcase_runs):
        col = palette[idx % len(palette)]
        rt = run["traj"]
        xs, ys, yaws = rt["x"], rt["y"], rt["yaw_rad"]
        st_str = ev_cn.get(run["event"], run["event"])
        lbl = f"{name} [{st_str}, {run['duration_s']:.1f} s, {run['terminal_dist_m']*100:.0f} cm]"
        ax_map.plot(xs, ys, color=col, ls=lstyles[idx], lw=2.0, alpha=0.92, label=lbl, zorder=4)
        ax_map.scatter(xs[0], ys[0], color=col, s=30, zorder=6)
        ax_map.scatter(xs[-1], ys[-1], facecolor="#FFFFFF", edgecolor=col, s=42, lw=1.5, zorder=7)
        if idx == 0:
            # 仅对主展示轨迹绘制沿程真尺度双体船残影，保证图面通透无遮挡
            for k in np.linspace(0, len(xs) - 1, 5, dtype=int):
                a_hull = 0.45 if k == len(xs) - 1 else 0.16
                c_hull = PUB_COLORS["teal"] if k == len(xs) - 1 else col
                draw_catamaran_hull(ax_map, xs[k], ys[k], yaws[k], color=c_hull, alpha=a_hull, lw=0.85, zorder=5)

    # 克制无花哨底框的批量实测统计摘要
    summary_txt = (
        f"批量盲测统计 ({eval_stats['stage']}, $N={eval_stats['n_episodes']}$)\n"
        f"成功率 {eval_stats['success_rate']*100:.1f}%  |  撞击率 {eval_stats['crash_rate']*100:.1f}%\n"
        f"成功局终差 {eval_stats['mean_success_dist_cm']:.1f} cm / {eval_stats['mean_success_yaw_deg']:.1f}°  |  耗时 {eval_stats['mean_success_duration_s']:.1f} s"
    )
    ax_map.text(
        -8.35,
        4.85,
        summary_txt,
        va="top",
        ha="left",
        fontsize=8.4,
        color="#1F2937",
        bbox=dict(boxstyle="square,pad=0.38", fc="#FFFFFF", ec="#D1D5DB", lw=0.75, alpha=0.94),
        zorder=8,
    )

    style_ax(ax_map, box=True)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlim(-8.6, 2.85)
    ax_map.set_ylim(-5.65, 5.15)
    ax_map.set_xlabel(r"港区纵向 $X$ (m)")
    ax_map.set_ylabel(r"港区横向 $Y$ (m)")
    ax_map.legend(loc="lower left", fontsize=7.9, frameon=True)
    set_panel_title(ax_map, "(c)", "多初始位姿 6-DOF 双体清洁船静水自主靠泊轨迹")

    fig.subplots_adjust(left=0.055, right=0.975, top=0.945, bottom=0.075)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_3d_filmstrip(featured_run: dict[str, Any], out_path: Path, hold_duration_s: float = 1.5) -> None:
    """生成论文出版风格（纯白底、细边框、(a)~(f) 左上标号）16:9 2×3 3D 靠泊序列图（2400×1350）。"""
    frames = featured_run["frames"]
    tr = featured_run["traj"]
    n = len(frames)
    assert n >= 6

    indices = [
        0,
        int(0.18 * (n - 1)),
        int(0.38 * (n - 1)),
        int(0.58 * (n - 1)),
        int(0.80 * (n - 1)),
        n - 1,
    ]
    stage_tags = [
        ("(a)", "港外大偏角起航"),
        ("(b)", "双桨差速转向对口"),
        ("(c)", "对正中轴滑入泊口"),
        ("(d)", "倒车制动减速纠偏"),
        ("(e)", "泊位中心精停保持"),
        ("(f)", f"连续停稳 {hold_duration_s:.1f} s 完成"),
    ]

    canvas_w, canvas_h = 2400, 1350
    margin_x = 36
    margin_y = 26
    gap_x = 24
    gap_y = 22
    top_cap_h = 36
    bot_cap_h = 34

    cell_w = (canvas_w - 2 * margin_x - 2 * gap_x) // 3
    img_h = (canvas_h - 2 * margin_y - gap_y - 2 * (top_cap_h + bot_cap_h)) // 2

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    tag_font = load_pil_font(23, bold=True)
    sub_font = load_pil_font(22, bold=False)
    hud_font = load_pil_font(19, bold=False)

    for slot, (idx, (tag, desc)) in enumerate(zip(indices, stage_tags)):
        r = slot // 3
        c = slot % 3
        x0 = margin_x + c * (cell_w + gap_x)
        y_top = margin_y + r * (top_cap_h + img_h + bot_cap_h + gap_y)
        y_img = y_top + top_cap_h

        # 顶刊纯白左上标题行：(a) 阶段描述  t = ... s
        draw.text((x0, y_top + 2), tag, fill=(17, 24, 39), font=tag_font)
        draw.text((x0 + 42, y_top + 3), f"{desc}  (t = {tr['t'][idx]:.1f} s)", fill=(31, 41, 55), font=sub_font)

        # 3D 渲染画面 + 细灰色学术边框
        img = Image.fromarray(frames[idx]).resize((cell_w, img_h), Image.Resampling.LANCZOS)
        canvas.paste(img, (x0, y_img))
        draw.rectangle([(x0, y_img), (x0 + cell_w - 1, y_img + img_h - 1)], outline=(203, 213, 225), width=2)

        # 底部纯白单行物理遥测注脚
        hud_txt = (
            f"d = {tr['dist'][idx]:.2f} m   |   ψ = {tr['yaw_deg'][idx]:+.1f}°   |   "
            f"U = {tr['speed'][idx]:.2f} m/s   |   F_fender = {tr['fender_n'][idx]:.1f} N"
        )
        draw.text((x0 + 4, y_img + img_h + 6), hud_txt, fill=(75, 85, 99), font=hud_font)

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
        ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    for idx, frame in enumerate(frames):
        img = Image.fromarray(frame).convert("RGBA")
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        od.rectangle([(0, h - 40), (w, h)], fill=(17, 24, 39, 185))
        txt = (
            f"6-DOF USV Berthing | t={tr['t'][idx]:4.1f}s | d={tr['dist'][idx]:4.2f}m | "
            f"ψ={tr['yaw_deg'][idx]:+5.1f}° | U={tr['speed'][idx]:4.2f}m/s | "
            f"T=[{tr['t_left'][idx]:+5.1f}, {tr['t_right'][idx]:+5.1f}]N | F_fender={tr['fender_n'][idx]:4.1f}N"
        )
        od.text((16, h - 32), txt, fill=(241, 245, 249, 255), font=font)
        comp = Image.alpha_composite(img, ov).convert("RGB")
        proc.stdin.write(comp.tobytes())
    proc.stdin.close()
    return proc.wait() == 0


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate and visualize trained 6-DOF berthing actor.")
    p.add_argument("--run-dir", type=str, default="runs/models/seed42/ppo_calm")
    p.add_argument("--actor-file", type=str, default="best_actor.pt")
    p.add_argument("--stage", type=str, default="calm_std")
    p.add_argument("--sea-state", type=str, default="")
    p.add_argument("--domain-rand", action="store_true")
    p.add_argument("--sensor-noise", action="store_true")
    p.add_argument("--history-len", type=int, default=0, help="0 表示按权重 obs_dim/meta 自动推断")
    p.add_argument("--n-eval", type=int, default=50)
    p.add_argument("--reuse-eval", action="store_true")
    p.add_argument("--skip-mp4", action="store_true")
    p.add_argument("--artifact-dir", type=str, default="")
    p.add_argument("--prev-summary", type=str, default="")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    actor_path = run_dir / args.actor_file
    summary_path = run_dir / "train_summary.json"
    eval_json_path = run_dir / f"eval_{args.stage}.json"
    actor, meta = load_standalone_actor(actor_path, device="cpu")
    with summary_path.open("r", encoding="utf-8") as f:
        train_summary = json.load(f)

    if args.history_len > 0:
        history_len = int(args.history_len)
        include_ideal_thrust = (actor.obs_dim // max(history_len, 1)) == 19
    elif "history_len" in meta:
        history_len = int(meta["history_len"])
        include_ideal_thrust = bool(meta.get("include_ideal_thrust_obs", False))
    elif actor.obs_dim % 17 == 0:
        history_len = actor.obs_dim // 17
        include_ideal_thrust = False
    elif actor.obs_dim % 19 == 0:
        history_len = actor.obs_dim // 19
        include_ideal_thrust = True
    else:
        raise ValueError(f"Unsupported actor.obs_dim={actor.obs_dim}; specify --history-len explicitly.")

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

    env = USVBerthingEnv(
        curriculum_stage=args.stage,
        sea_state=args.sea_state if args.sea_state else None,
        history_len=history_len,
        domain_randomization=args.domain_rand,
        sensor_noise=args.sensor_noise,
        include_ideal_thrust_obs=include_ideal_thrust,
    )
    try:
        if args.reuse_eval and eval_json_path.exists():
            with eval_json_path.open("r", encoding="utf-8") as f:
                eval_stats = json.load(f)
        else:
            results = [rollout_episode(env, actor, seed=1000 + i, record_frames=False) for i in range(args.n_eval)]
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
                "mean_success_dist_cm": float(np.mean([r["terminal_dist_m"] * 100.0 for r in succ_runs]) if succ_runs else 0.0),
                "mean_success_yaw_deg": float(np.mean([r["terminal_yaw_err_deg"] for r in succ_runs]) if succ_runs else 0.0),
                "mean_success_duration_s": float(np.mean([r["duration_s"] for r in succ_runs]) if succ_runs else 0.0),
                "mean_max_fender_n": float(np.mean([r["max_fender_force_n"] for r in results])),
                "p95_max_fender_n": float(np.percentile([r["max_fender_force_n"] for r in results], 95)),
                "mean_energy": float(np.mean([r["energy_acc"] for r in results])),
                "mean_smoothness": float(np.mean([r["smooth_acc"] for r in results])),
            }
            with eval_json_path.open("w", encoding="utf-8") as f:
                json.dump(eval_stats, f, ensure_ascii=False, indent=2)

        canonical_cases = [
            ("左舷偏角 (-6.2, +2.4, -35°)", {"init_pos": (-6.2, 2.4, 0.0), "init_yaw": np.deg2rad(-35.0), "init_vel_body": np.zeros(6)}),
            ("右舷偏角 (-6.2, -2.4, +40°)", {"init_pos": (-6.2, -2.4, 0.0), "init_yaw": np.deg2rad(40.0), "init_vel_body": np.zeros(6)}),
            ("左侧逆角 (-5.0, +2.8, +55°)", {"init_pos": (-5.0, 2.8, 0.0), "init_yaw": np.deg2rad(55.0), "init_vel_body": np.zeros(6)}),
            ("右侧逆角 (-5.0, -2.8, -55°)", {"init_pos": (-5.0, -2.8, 0.0), "init_yaw": np.deg2rad(-55.0), "init_vel_body": np.zeros(6)}),
            ("远距偏航 (-7.2, +1.0, -65°)", {"init_pos": (-7.2, 1.0, 0.0), "init_yaw": np.deg2rad(-65.0), "init_vel_body": np.zeros(6)}),
            ("正对微偏 (-5.8, -0.5, +15°)", {"init_pos": (-5.8, -0.5, 0.0), "init_yaw": np.deg2rad(15.0), "init_vel_body": np.zeros(6)}),
        ]
        showcase_runs: list[tuple[str, dict[str, Any]]] = []
        for idx, (label, opts) in enumerate(canonical_cases):
            r = rollout_episode(
                env, actor, seed=2000 + idx, options=opts, record_frames=(idx == 0), frame_size=(960, 540)
            )
            showcase_runs.append((label, r))

        featured_run = showcase_runs[0][1]
        hold_duration_s = float(env.hold_duration_s)
    finally:
        env.close()

    fig1_path = run_dir / "calm_ppo_training_and_trajectories.png"
    fig2_path = run_dir / "calm_ppo_berthing_filmstrip_3d.png"
    mp4_path = run_dir / "berthing_demo_calm.mp4"

    plot_training_and_trajectories(train_summary, showcase_runs, featured_run, eval_stats, fig1_path)
    render_3d_filmstrip(featured_run, fig2_path, hold_duration_s=hold_duration_s)
    mp4_ok = True if args.skip_mp4 else export_mp4_video(featured_run, mp4_path, fps=20)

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
