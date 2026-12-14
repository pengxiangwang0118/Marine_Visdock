"""模块一开环物理试驾验收脚本（6-DOF Fossen 浮力 + 水动力 + 推进器滞后 + 护舷轻触）。

输出 IEEE T-RO / Ocean Engineering 顶刊规范 16:9 高清图（2400×1350, 150 DPI, 纯白底）：
  (a) 静水直航满推加速与停桨滑行衰减（含推进器 0.1 s 一阶滞后）；
  (b) 双桨差速原地回转响应；
  (c) 6-DOF 垂荡/横摇/纵摇静水自由衰减；
  (d) 低速轻触弹性橡胶护舷法向接触力与横摇耦合响应。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import marine_visdock
from marine_visdock.physics import Fossen6DOFHydrodynamics, build_otter_params, read_berth_contacts
from marine_visdock.viz import (
    PUB_COLORS,
    apply_pub_style,
    set_panel_title,
    style_ax,
    style_twin_ax,
)

ARTIFACT_DIR = Path(
    r"C:\Users\wangp\.gemini\antigravity\brain\0d2f9055-efce-4ba6-b670-226e0b3a7fd7"
)


def run_open_loop_trials(out_path: Path, copy_artifact: bool = False) -> dict[str, float]:
    apply_pub_style()
    xml_path = str(marine_visdock.ASSETS_DIR / "usv_berthing.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    params = build_otter_params(randomize=False)
    hydro = Fossen6DOFHydrodynamics(params)
    hydro.sync_to_mujoco(model)
    dt = float(model.opt.timestep)

    # ===== 试驾 1：静水直航加速 (0~6 s 满前推) + 停桨滑行 (6~12 s 零推力) =====
    hydro.reset(model, data, pos_xyz=(-20.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0))
    n1 = 1200
    t1 = np.arange(n1) * dt
    u1, thrust_cmd1, thrust_act1, pitch1 = np.zeros(n1), np.zeros(n1), np.zeros(n1), np.zeros(n1)
    for k in range(n1):
        cmd_val = params.max_forward_thrust if k < 600 else 0.0
        st = hydro.step(model, data, np.array([cmd_val, cmd_val]))
        u1[k] = st.vel_body[0]
        thrust_cmd1[k] = cmd_val
        thrust_act1[k] = st.thrust_actual[0]
        pitch1[k] = np.rad2deg(st.euler_rpy[1])

    # ===== 试驾 2：原地差速转向（左 -45 N, 右 +45 N 持续 5 s） =====
    hydro.reset(model, data, pos_xyz=(-8.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0))
    n2 = 500
    t2 = np.arange(n2) * dt
    yaw_deg2, r_deg2 = np.zeros(n2), np.zeros(n2)
    for k in range(n2):
        st = hydro.step(model, data, np.array([-45.0, 45.0]))
        yaw_deg2[k] = np.rad2deg(st.euler_rpy[2])
        r_deg2[k] = np.rad2deg(st.vel_body[5])

    # ===== 试驾 3：6-DOF 垂荡 (+12 cm) + 横摇 (+15°) + 纵摇 (-6°) 自由衰减 =====
    hydro.reset(
        model,
        data,
        pos_xyz=(-8.0, 0.0, 0.12),
        rpy=(np.deg2rad(15.0), np.deg2rad(-6.0), 0.0),
    )
    n3 = 400
    t3 = np.arange(n3) * dt
    z_cm3, roll_deg3, pitch_deg3 = np.zeros(n3), np.zeros(n3), np.zeros(n3)
    for k in range(n3):
        st = hydro.step(model, data, np.zeros(2))
        z_cm3[k] = st.pos_world[2] * 100.0
        roll_deg3[k] = np.rad2deg(st.euler_rpy[0])
        pitch_deg3[k] = np.rad2deg(st.euler_rpy[1])

    # ===== 试驾 4：从无接触自由水域低速轻触左侧橡胶护舷 =====
    hydro.reset(model, data, pos_xyz=(-0.65, 0.22, 0.0), rpy=(0.0, 0.0, np.deg2rad(12.0)))
    assert data.ncon == 0, "Trial 4 must start contact-free"
    n4 = 500
    t4 = np.arange(n4) * dt
    f_fender4, f_dock4, y_pos4, roll_deg4 = np.zeros(n4), np.zeros(n4), np.zeros(n4), np.zeros(n4)
    for k in range(n4):
        cmd = np.array([5.0, 9.5]) if k < 380 else np.zeros(2)
        st = hydro.step(model, data, cmd)
        con = read_berth_contacts(model, data)
        f_fender4[k] = con.fender_normal_force
        f_dock4[k] = con.dock_normal_force
        y_pos4[k] = st.pos_world[1]
        roll_deg4[k] = np.rad2deg(st.euler_rpy[0])

    # ===== 绘制顶刊规范 16:9 (2400×1350, 150 DPI) 2×2 学术图 =====
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.0), dpi=150, facecolor="#FFFFFF")

    # (a) 直航满推加速与停桨滑行
    ax = axes[0, 0]
    style_ax(ax, twin_right=True)
    l1 = ax.plot(t1, u1, color=PUB_COLORS["navy"], lw=2.1, label="纵荡航速 $u$ (m/s)")
    ax.axvline(6.0, color=PUB_COLORS["muted"], ls="--", lw=1.0)
    ax.text(6.48, float(u1.max()) * 0.96, r"$t = 6\ \mathrm{s}$ 停桨滑行", fontsize=8.8, color="#374151", va="top")
    ax.set_xlabel("时间 $t$ (s)")
    ax.set_ylabel("纵荡航速 $u$ (m/s)", color=PUB_COLORS["navy"])
    ax.tick_params(axis="y", colors=PUB_COLORS["navy"])
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(-0.08, float(u1.max()) * 1.14)

    ax_r = ax.twinx()
    style_twin_ax(ax_r, PUB_COLORS["ochre"])
    l2 = ax_r.plot(t1, thrust_cmd1, color=PUB_COLORS["muted"], ls=":", lw=1.35, label="指令推力 $T_{\\mathrm{cmd}}$ (N)")
    l3 = ax_r.plot(t1, thrust_act1, color=PUB_COLORS["ochre"], lw=1.8, alpha=0.92, label="实际推力 $T$ (含 0.1 s 滞后)")
    ax_r.set_ylabel("单桨推力 $T$ (N)")
    ax_r.set_ylim(-5.0, 138.0)

    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", frameon=True)
    set_panel_title(ax, "(a)", "静水直航满推加速与停桨滑行响应")

    # (b) 原地差速转向
    ax = axes[0, 1]
    style_ax(ax, twin_right=True)
    l1 = ax.plot(t2, r_deg2, color=PUB_COLORS["teal"], lw=2.1, label="艏摇角速度 $r$ (°/s)")
    ax.set_xlabel("时间 $t$ (s)")
    ax.set_ylabel("艏摇角速度 $r$ (°/s)", color=PUB_COLORS["teal"])
    ax.tick_params(axis="y", colors=PUB_COLORS["teal"])
    ax.set_xlim(0.0, 5.0)
    ax.set_ylim(-0.6, float(r_deg2.max()) * 1.16)

    ax_r = ax.twinx()
    style_twin_ax(ax_r, PUB_COLORS["steel"])
    yaw_unwrapped = np.rad2deg(np.unwrap(np.deg2rad(yaw_deg2)))
    l2 = ax_r.plot(t2, yaw_unwrapped, color=PUB_COLORS["steel"], lw=1.9, ls="--", label="累计航向角 $\\psi$ (°)")
    ax_r.set_ylabel("累计航向角 $\\psi$ (°)")
    ax_r.set_ylim(-3.0, float(yaw_unwrapped.max()) * 1.16)

    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower right", frameon=True)
    set_panel_title(ax, "(b)", r"双桨差速原地回转响应 ($T_L = -45\ \mathrm{N},\ T_R = +45\ \mathrm{N}$)")

    # (c) 6-DOF 静水浮力与稳性自由衰减
    ax = axes[1, 0]
    style_ax(ax, twin_right=True)
    ax.axhline(0.0, color=PUB_COLORS["muted"], lw=0.75, ls="-")
    l1 = ax.plot(t3, roll_deg3, color=PUB_COLORS["crimson"], lw=2.0, label="横摇角 $\\varphi$ (°)")
    l2 = ax.plot(t3, pitch_deg3, color=PUB_COLORS["ochre"], lw=1.9, ls="--", label="纵摇角 $\\theta$ (°)")
    ax.set_xlabel("时间 $t$ (s)")
    ax.set_ylabel("横摇 / 纵摇倾角 (°)")
    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(-7.8, 17.2)

    ax_r = ax.twinx()
    style_twin_ax(ax_r, PUB_COLORS["steel"])
    l3 = ax_r.plot(t3, z_cm3, color=PUB_COLORS["steel"], lw=1.85, ls="-.", label="垂荡位移 $z$ (cm)")
    ax_r.set_ylabel("垂荡位移 $z$ (cm)")
    ax_r.set_ylim(-4.8, 13.8)

    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", frameon=True)
    set_panel_title(ax, "(c)", r"6-DOF 静水自由衰减 ($z_0=+12\ \mathrm{cm},\ \varphi_0=15^\circ,\ \theta_0=-6^\circ$)")

    # (d) 低速轻触左侧橡胶护舷接触力与姿态耦合
    ax = axes[1, 1]
    style_ax(ax, twin_right=True)
    l1 = ax.plot(t4, f_fender4, color=PUB_COLORS["ochre"], lw=2.1, label="橡胶护舷法向缓冲力 $F_{\\mathrm{fender}}$ (N)")
    l2 = ax.plot(t4, f_dock4, color=PUB_COLORS["navy"], lw=1.4, ls="--", label="混凝土码头接触力 $F_{\\mathrm{dock}}$ (N)")
    ax.axhline(params.safe_contact_force_n, color=PUB_COLORS["teal"], ls=":", lw=1.2)
    ax.text(
        4.92,
        params.safe_contact_force_n + 3.5,
        f"安全轻触上限 ({params.safe_contact_force_n:.0f} N)",
        fontsize=8.3,
        color=PUB_COLORS["teal"],
        ha="right",
        va="bottom",
    )
    # 标出接触峰值（置于紫线下方空白区，零遮挡）
    pk_idx = int(np.argmax(f_fender4))
    ax.scatter([t4[pk_idx]], [f_fender4[pk_idx]], color=PUB_COLORS["ochre"], s=32, zorder=5)
    ax.annotate(
        f"峰值 {f_fender4[pk_idx]:.1f} N",
        xy=(t4[pk_idx], f_fender4[pk_idx]),
        xytext=(t4[pk_idx] - 1.15, 42.0),
        fontsize=8.5,
        color="#374151",
        arrowprops=dict(arrowstyle="-|>", color=PUB_COLORS["slate"], lw=0.85),
    )
    ax.set_xlabel("时间 $t$ (s)")
    ax.set_ylabel("法向接触力 $F_n$ (N)")
    ax.set_xlim(0.0, 5.0)
    ax.set_ylim(-6.0, 172.0)

    ax_r = ax.twinx()
    style_twin_ax(ax_r, PUB_COLORS["plum"])
    l3 = ax_r.plot(t4, roll_deg4, color=PUB_COLORS["plum"], lw=1.6, alpha=0.88, label="轻触期横摇角 $\\varphi$ (°)")
    ax_r.set_ylabel("横摇角 $\\varphi$ (°)")
    ax_r.set_ylim(-1.2, 1.2)

    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left", frameon=True)
    set_panel_title(ax, "(d)", "低速轻触弹性橡胶护舷接触力与横摇耦合响应")

    fig.subplots_adjust(left=0.055, right=0.945, top=0.945, bottom=0.075, wspace=0.25, hspace=0.31)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    if copy_artifact:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, ARTIFACT_DIR / out_path.name)

    summary = {
        "max_cruise_speed_mps": float(u1.max()),
        "coast_end_speed_mps": float(u1[-1]),
        "max_full_throttle_pitch_deg": float(np.max(np.abs(pitch1))),
        "steady_turn_rate_dps": float(r_deg2[-1]),
        "decay_final_z_cm": float(z_cm3[-1]),
        "decay_final_roll_deg": float(roll_deg3[-1]),
        "fender_peak_force_n": float(f_fender4.max()),
        "dock_peak_force_n": float(f_dock4.max()),
        "fender_touch_max_roll_deg": float(np.max(np.abs(roll_deg4))),
    }
    print("=== Open-Loop 6-DOF Sea Trial Summary ===")
    for k, v in summary.items():
        print(f"  {k:30s}: {v:.4f}")
    print(f"[OK] Saved publication plot: {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-DOF Fossen open-loop sea trials")
    parser.add_argument(
        "--out",
        type=Path,
        default=marine_visdock.RUNS_DIR / "physics_checks" / "previews" / "open_loop_6dof_validation.png",
        help="Output PNG path",
    )
    parser.add_argument("--copy-artifact", action="store_true")
    args = parser.parse_args()
    run_open_loop_trials(args.out, copy_artifact=args.copy_artifact)


if __name__ == "__main__":
    main()
