"""模块一开环物理试驾验收脚本（6-DOF Fossen 浮力 + 水动力 + 推进器滞后 + 护舷轻触）。

执行 4 项经典海事开环试驾实验，输出 1600x900 (16:9) 高清验收总图：
  1. 静水直航全速加速 + 停桨滑行衰减（核对 Otter 航速响应与推进器 0.1 s 一阶滞后）
  2. 原地差速掉头回转（核对双桨差速转向角速度与回转稳定性）
  3. 6-DOF 垂荡/横摇/纵摇自由衰减试验（核对静水浮力回复与不翻船特性）
  4. 低速轻触左侧橡胶护舷试验（核对弹性缓冲法向撞击力与零混凝土穿模）
"""

from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import marine_visdock
from marine_visdock.physics import Fossen6DOFHydrodynamics, build_otter_params, read_berth_contacts


def _configure_matplotlib_chinese() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def run_open_loop_trials(out_path: Path) -> dict[str, float]:
    _configure_matplotlib_chinese()
    xml_path = str(marine_visdock.ASSETS_DIR / "usv_berthing.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    params = build_otter_params(randomize=False)
    hydro = Fossen6DOFHydrodynamics(params)
    hydro.sync_to_mujoco(model)
    dt = float(model.opt.timestep)

    # ===== 试驾 1：静水直航加速 (0~6s 满前推) + 停桨滑行 (6~12s 零推力) =====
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

    # ===== 试驾 2：原地差速转向（左 -45N, 右 +45N 持续 5s） =====
    hydro.reset(model, data, pos_xyz=(-8.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0))
    n2 = 500
    t2 = np.arange(n2) * dt
    yaw_deg2, r_deg2 = np.zeros(n2), np.zeros(n2)
    for k in range(n2):
        st = hydro.step(model, data, np.array([-45.0, 45.0]))
        yaw_deg2[k] = np.rad2deg(st.euler_rpy[2])
        r_deg2[k] = np.rad2deg(st.vel_body[5])

    # ===== 试驾 3：6-DOF 垂荡 (+12cm) + 横摇 (+15°) + 纵摇 (-6°) 自由衰减 =====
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

    # ===== 绘制 1600x900 (16:9) 学术规范 2x2 物理验收总图 =====
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.0), dpi=100, facecolor="#F8FAFC")
    fig.suptitle(
        "模块一 6-DOF Fossen 无人船物理仿真底座开环试驾验收曲线（基准载荷 65 kg）",
        fontsize=15,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )

    # Panel 1: 直航加速与停桨滑行
    ax = axes[0, 0]
    ax.set_facecolor("#FFFFFF")
    l1 = ax.plot(t1, u1, color="#0284C7", lw=2.4, label="纵荡航速 u (m/s)")
    ax.axvline(6.0, color="#64748B", ls="--", lw=1.2, alpha=0.8)
    ax.text(
        6.35,
        float(u1.max()) * 0.88,
        "t=6s 停桨滑行",
        fontsize=9.5,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F1F5F9", "edgecolor": "#CBD5E1"},
    )
    ax.set_title("1. 静水直航全速加速与停桨滑行", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("航速 u (m/s)", color="#0284C7")
    ax.grid(True, ls=":", alpha=0.55)
    ax_r = ax.twinx()
    l2 = ax_r.plot(t1, thrust_cmd1, color="#94A3B8", ls=":", lw=1.5, label="单桨指令推力 (N)")
    l3 = ax_r.plot(t1, thrust_act1, color="#EA580C", lw=1.8, alpha=0.85, label="实际推力（含 0.1s 滞后）")
    ax_r.set_ylabel("单桨推力 (N)", color="#EA580C")
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.8, framealpha=0.92)

    # Panel 2: 原地差速掉头
    ax = axes[0, 1]
    ax.set_facecolor("#FFFFFF")
    l1 = ax.plot(t2, r_deg2, color="#7C3AED", lw=2.3, label="艏摇角速度 r (°/s)")
    ax.set_title("2. 原地差速转向（左桨 -45 N / 右桨 +45 N）", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("转首角速度 (°/s)", color="#7C3AED")
    ax.grid(True, ls=":", alpha=0.55)
    ax_r = ax.twinx()
    l2 = ax_r.plot(t2, np.rad2deg(np.unwrap(np.deg2rad(yaw_deg2))), color="#059669", lw=2.0, ls="--", label="累计转角 ψ (°)")
    ax_r.set_ylabel("累计航向角 (°)", color="#059669")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower right", fontsize=9.0, framealpha=0.92)

    # Panel 3: 6-DOF 垂荡/横摇/纵摇自由衰减
    ax = axes[1, 0]
    ax.set_facecolor("#FFFFFF")
    ax.plot(t3, roll_deg3, color="#DC2626", lw=2.2, label="横摇角 Roll (°)")
    ax.plot(t3, pitch_deg3, color="#D97706", lw=2.0, label="纵摇角 Pitch (°)")
    ax.axhline(0.0, color="#94A3B8", lw=1.0)
    ax.set_title("3. 6-DOF 静水浮力回复与摇荡自由衰减（初始 z=+12cm, Roll=15°, Pitch=-6°）", fontsize=11.0, fontweight="bold", pad=8)
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("姿态角 (°)")
    ax.grid(True, ls=":", alpha=0.55)
    ax_r = ax.twinx()
    l_z = ax_r.plot(t3, z_cm3, color="#0284C7", lw=2.0, ls="-.", label="垂荡高度 z (cm)")
    ax_r.set_ylabel("垂荡高度 (cm)", color="#0284C7")
    h1, lab1 = ax.get_legend_handles_labels()
    h2, lab2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, lab1 + lab2, loc="upper right", fontsize=9.0, framealpha=0.92)

    # Panel 4: 低速轻触左侧橡胶护舷
    ax = axes[1, 1]
    ax.set_facecolor("#FFFFFF")
    ax.plot(t4, f_fender4, color="#EA580C", lw=2.3, label="橡胶护舷法向缓冲力 (N)")
    ax.plot(t4, f_dock4, color="#1E293B", lw=1.8, ls="--", label="混凝土码头撞击力 (N)（应为 0）")
    ax.axhline(params.safe_contact_force_n, color="#16A34A", ls=":", lw=1.5, label=f"安全轻触上限 ({params.safe_contact_force_n:.0f} N)")
    ax.set_title("4. 低速轻触左侧橡胶护舷接触力与姿态响应（自由水域进近）", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("法向接触力 (N)")
    ax.set_ylim(-5.0, max(175.0, float(f_fender4.max()) * 1.25))
    ax.grid(True, ls=":", alpha=0.55)
    ax_r = ax.twinx()
    ax_r.plot(t4, roll_deg4, color="#6366F1", lw=1.6, alpha=0.8, label="碰触时横摇角 (°)")
    ax_r.set_ylabel("横摇角 (°)", color="#6366F1")
    ax_r.set_ylim(-6.0, 6.0)
    h1, lab1 = ax.get_legend_handles_labels()
    h2, lab2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, lab1 + lab2, loc="upper right", fontsize=8.6, framealpha=0.92)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.945))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)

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
    print(f"[OK] Saved verification plot: {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-DOF Fossen open-loop sea trials")
    parser.add_argument(
        "--out",
        type=Path,
        default=marine_visdock.RUNS_DIR / "previews" / "open_loop_6dof_validation.png",
        help="Output PNG path",
    )
    args = parser.parse_args()
    run_open_loop_trials(args.out)


if __name__ == "__main__":
    main()
