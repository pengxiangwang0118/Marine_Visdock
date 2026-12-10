"""MuJoCo 护舷与码头碰撞力读取接口。

区分两种本质不同的接触事件：
  1. 弹性橡胶护舷接触（fender_*_col）：允许低速安全轻触贴靠，定量约束法向撞击力；
  2. 混凝土码头刚体撞击（dock_*_col）：视为异常碰撞，强化学习中给予严厉惩罚或终止。
"""

from __future__ import annotations

from dataclasses import dataclass
import mujoco
import numpy as np


@dataclass
class ContactSummary:
    """单步仿真中船体与泊位结构之间的接触力汇总。"""

    fender_normal_force: float
    dock_normal_force: float
    max_normal_force: float
    fender_contact_count: int
    dock_contact_count: int
    contact_geoms: tuple[str, ...]

    @property
    def is_fender_touch(self) -> bool:
        return self.fender_contact_count > 0

    @property
    def is_hard_dock_hit(self) -> bool:
        return self.dock_contact_count > 0


def read_berth_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> ContactSummary:
    """遍历当前时刻全部 MuJoCo 接触点，分别统计橡胶护舷与混凝土码头的法向撞击力 (N)。"""
    fender_force_sum = 0.0
    dock_force_sum = 0.0
    max_single_force = 0.0
    fender_count = 0
    dock_count = 0
    touched: list[str] = []

    force6 = np.zeros(6, dtype=np.float64)
    for idx in range(data.ncon):
        con = data.contact[idx]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""

        # 只关注涉及无人船碰撞体的接触
        is_usv = any(
            name in ("left_pontoon_col", "right_pontoon_col", "central_chassis_col")
            for name in (g1, g2)
        )
        if not is_usv:
            continue

        other = g2 if g1 in ("left_pontoon_col", "right_pontoon_col", "central_chassis_col") else g1
        mujoco.mj_contactForce(model, data, idx, force6)
        fn = float(abs(force6[0]))  # 接触坐标系下第 0 分量为法向压紧力 (N)
        max_single_force = max(max_single_force, fn)
        touched.append(other)

        if other.startswith("fender_"):
            fender_force_sum += fn
            fender_count += 1
        elif other.startswith("dock_"):
            dock_force_sum += fn
            dock_count += 1

    return ContactSummary(
        fender_normal_force=fender_force_sum,
        dock_normal_force=dock_force_sum,
        max_normal_force=max_single_force,
        fender_contact_count=fender_count,
        dock_contact_count=dock_count,
        contact_geoms=tuple(touched),
    )
