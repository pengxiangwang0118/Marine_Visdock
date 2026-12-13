"""验证 6-DOF 正式训练场景 assets/usv_berthing.xml 与 configs/otter_physics.yaml 的物理与工程规范。"""

from pathlib import Path
import mujoco
import numpy as np
import yaml

import marine_visdock


XML_PATH = marine_visdock.ASSETS_DIR / "usv_berthing.xml"
CFG_PATH = marine_visdock.CONFIGS_DIR / "otter_physics.yaml"


def test_formal_xml_and_yaml_exist() -> None:
    assert XML_PATH.is_file(), f"Missing {XML_PATH}"
    assert CFG_PATH.is_file(), f"Missing {CFG_PATH}"


def test_formal_xml_is_6dof_freejoint_with_two_thrusters() -> None:
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    # 6-DOF freejoint: nq = 7 (x,y,z + quaternion), nv = 6 (vx,vy,vz + wx,wy,wz)
    assert model.nq == 7
    assert model.nv == 6
    assert model.nu == 2

    # 6 自由度关节阻尼全部归零，由 Python Fossen 6-DOF 水动力模块统一注入
    np.testing.assert_allclose(model.dof_damping, np.zeros(6), atol=1e-9)

    actuator_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    assert actuator_names == ["left_thruster", "right_thruster"]


def test_stern_propellers_and_motor_pods_present() -> None:
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    required_geoms = [
        "left_motor_cowl_vis",
        "right_motor_cowl_vis",
        "left_motor_pod_vis",
        "right_motor_pod_vis",
        "left_nozzle_vis",
        "right_nozzle_vis",
        "left_propeller_vis",
        "right_propeller_vis",
    ]
    for gname in required_geoms:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        assert gid >= 0, f"Missing stern propulsion visual geom: {gname}"
        assert int(model.geom_group[gid]) == 2
        assert int(model.geom_contype[gid]) == 0
        assert int(model.geom_conaffinity[gid]) == 0


def test_visual_and_collision_groups_strictly_separated() -> None:
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))

    vis_count = 0
    col_count = 0
    for gid in range(model.ngeom):
        grp = int(model.geom_group[gid])
        contype = int(model.geom_contype[gid])
        conaff = int(model.geom_conaffinity[gid])
        alpha = float(model.geom_rgba[gid, 3])

        if grp == 2:
            assert contype == 0 and conaff == 0, f"Visual geom {gid} must not collide"
            vis_count += 1
        elif grp == 3:
            assert contype == 1 and conaff == 1, f"Collision geom {gid} must collide"
            assert alpha > 0.2, f"Collision geom {gid} must have visible semi-transparent alpha"
            col_count += 1

    assert vis_count >= 45
    assert col_count >= 11

    usv_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "otter_usv")
    assert np.isclose(model.body_mass[usv_body_id], 55.0, atol=1e-6)


def test_berthed_center_clearance_and_fender_contact_in_6dof() -> None:
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)

    # 1. 停在泊位中心时应当无碰撞
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "berthed_center")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0, f"Unexpected contact at berthed_center: ncon={data.ncon}"

    # 2. 向左舷平移靠近左侧护舷（带微小 6-DOF 垂荡 z=+0.05），应可靠触发弹性接触
    data.qpos[:] = [0.0, 0.56, 0.05, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    assert data.ncon > 0, "Expected hull-to-fender contact near left pier"

    contact_pairs = []
    for i in range(data.ncon):
        c = data.contact[i]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
        contact_pairs.append({g1, g2})
    assert any("left_pontoon_col" in p and "fender_left_side_col" in p for p in contact_pairs), contact_pairs


def test_physics_yaml_consistent_with_6dof_xml() -> None:
    with Path(CFG_PATH).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    assert cfg["metadata"]["dof_mode"] == "6-DOF"
    assert np.isclose(model.opt.timestep, cfg["simulation"]["timestep"])
    assert np.isclose(model.actuator_ctrlrange[0, 0], cfg["thrusters"]["max_reverse_thrust"], atol=0.05)
    assert np.isclose(model.actuator_ctrlrange[0, 1], cfg["thrusters"]["max_forward_thrust"], atol=0.05)
    assert "hydrostatics" in cfg
    assert "z_wdot_ratio" in cfg["added_mass"]


def test_fender_bottom_coverage_blocks_wave_trough_concrete_leak() -> None:
    """验证修复后的垂向橡胶护板覆盖至 z=-0.05 m，波谷下沉叠加横摇时必先碰护舷而不漏撞混凝土。"""
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)

    # 1. 保持原静水居中净空（|Y|=1.06 m，直船半宽 0.54 m -> 净空 0.52 m）
    data.qpos[:] = [0.0, 0.51, 0.0, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    assert data.ncon == 0, f"Berth clearance narrowed unexpectedly at y=0.51: ncon={data.ncon}"

    # 2. 波谷吃水下沉 z ∈ {-0.17, -0.20, -0.25} m 与横摇 roll ∈ {0°, ±15°} 下向侧壁推进，首触必为橡胶护舷
    for z_val in (-0.17, -0.20, -0.25):
        for roll_deg in (0.0, 15.0, -15.0):
            half = np.deg2rad(roll_deg) * 0.5
            quat = [float(np.cos(half)), float(np.sin(half)), 0.0, 0.0]
            for sign in (1.0, -1.0):
                first_geoms: set[str] = set()
                for y_mag in np.linspace(0.45, 0.90, 91):
                    data.qpos[:] = [0.0, sign * float(y_mag), z_val, *quat]
                    mujoco.mj_forward(model, data)
                    if data.ncon > 0:
                        for idx in range(data.ncon):
                            c = data.contact[idx]
                            g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
                            g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
                            first_geoms.update((g1, g2))
                        break
                assert any(g.startswith("fender_") for g in first_geoms), (
                    f"Expected fender first at z={z_val}, roll={roll_deg}, sign={sign}, got {first_geoms}"
                )
                assert not any(g.startswith("dock_") for g in first_geoms), (
                    f"Bare concrete hit before fender at z={z_val}, roll={roll_deg}, sign={sign}: {first_geoms}"
                )

    # 3. 波谷下沉 z=-0.25 m 向端头墙推进，首触必为 fender_end_col
    first_end: set[str] = set()
    for x_val in np.linspace(0.30, 0.70, 81):
        data.qpos[:] = [float(x_val), 0.0, -0.25, 1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(model, data)
        if data.ncon > 0:
            for idx in range(data.ncon):
                c = data.contact[idx]
                g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
                g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
                first_end.update((g1, g2))
            break
    assert "fender_end_col" in first_end and not any(g.startswith("dock_") for g in first_end), first_end
