"""Blender 4.5 Cycles OptiX 独立单泊位 3D 真实海水帧序列渲染内核。

由 `scripts/render_module5_blender.py` 通过 `blender --background --python` 调用：
  - 每次渲染单个与 `assets/usv_berthing.xml` 1:1 完全一致的独立 U 型泊位 + 1 艘原版 STL 双体清洁船；
  - 整片海洋由单一 1300 m × 1300 m 自适应平滑封闭水体构成（Cycles OptiX 真实介电折射 IOR=1.333 +
    Beer-Lambert 体积吸收 + 双频 4D 程序化风浪微纹 + Nishita 物理天空），彻底消除胶状感与方片边缘；
  - 开启 `use_persistent_data = True` 保持全部静态网格与 OptiX BVH 常驻 RTX 4050 显存，逐帧仅更新
    海面顶点、船体 6-DOF 位姿、双桨旋转与可选细洁 3D 航迹丝带，实现高速高质量成片渲染。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import bpy
import bmesh
from mathutils import Euler, Quaternion, Vector
import numpy as np


def _hex_to_linear_rgba(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    s = hex_color.strip().lstrip("#")
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0

    def _s2l(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (_s2l(r), _s2l(g), _s2l(b), float(alpha))


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _configure_cycles_optix(width: int, height: int, samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            found = False
            for d in prefs.devices:
                if d.type == backend:
                    d.use = True
                    found = True
                else:
                    d.use = False
            if found:
                break
        except Exception:
            continue

    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.035
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPTIX"
    except Exception:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.volume_bounces = 1
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False

    # 关键性能开关：静态网格、着色器与 OptiX BVH 常驻显存，多帧连渲提速显著
    scene.render.use_persistent_data = True
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.55


def _setup_nishita_sky() -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("HarborSkyWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = True
    sky.sun_size = math.radians(0.85)
    sky.sun_intensity = 1.15
    sky.sun_elevation = math.radians(27.0)
    sky.sun_rotation = math.radians(140.0)
    sky.altitude = 10.0
    sky.air_density = 1.25
    sky.dust_density = 1.70
    sky.ozone_density = 1.20
    bg.inputs["Strength"].default_value = 0.42

    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _make_pbr_mat(
    name: str,
    rgba_linear: tuple[float, float, float, float],
    *,
    roughness: float = 0.35,
    metallic: float = 0.0,
    coat_weight: float = 0.0,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba_linear
    bsdf.inputs["Roughness"].default_value = float(roughness)
    bsdf.inputs["Metallic"].default_value = float(metallic)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    if emission_strength > 0.0 and "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = rgba_linear
        bsdf.inputs["Emission Strength"].default_value = float(emission_strength)
    return mat


def _make_concrete_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="HarborConcrete")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    n_fine = nt.nodes.new("ShaderNodeTexNoise")
    n_fine.inputs["Scale"].default_value = 8.5
    n_fine.inputs["Detail"].default_value = 8.0
    n_fine.inputs["Roughness"].default_value = 0.65

    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 0.65
    n_macro.inputs["Detail"].default_value = 4.0

    mix_n = nt.nodes.new("ShaderNodeMix")
    mix_n.data_type = "FLOAT"
    mix_n.inputs["Factor"].default_value = 0.45

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    map_wet = nt.nodes.new("ShaderNodeMapRange")
    map_wet.inputs["From Min"].default_value = -0.05
    map_wet.inputs["From Max"].default_value = 0.34
    map_wet.clamp = True

    ramp_dry = nt.nodes.new("ShaderNodeValToRGB")
    ramp_dry.color_ramp.elements[0].position = 0.22
    ramp_dry.color_ramp.elements[0].color = (0.14, 0.155, 0.17, 1.0)
    ramp_dry.color_ramp.elements[1].position = 0.80
    ramp_dry.color_ramp.elements[1].color = (0.25, 0.265, 0.28, 1.0)

    mix_wet = nt.nodes.new("ShaderNodeMix")
    mix_wet.data_type = "RGBA"
    mix_wet.inputs[6].default_value = (0.06, 0.075, 0.085, 1.0)

    map_rough = nt.nodes.new("ShaderNodeMapRange")
    map_rough.inputs["To Min"].default_value = 0.32
    map_rough.inputs["To Max"].default_value = 0.82

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.015

    nt.links.new(tc.outputs["Object"], n_fine.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], n_macro.inputs["Vector"])
    nt.links.new(n_fine.outputs["Fac"], mix_n.inputs[2])
    nt.links.new(n_macro.outputs["Fac"], mix_n.inputs[3])
    nt.links.new(mix_n.outputs[0], ramp_dry.inputs["Fac"])
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], map_wet.inputs["Value"])
    nt.links.new(map_wet.outputs["Result"], mix_wet.inputs["Factor"])
    nt.links.new(ramp_dry.outputs["Color"], mix_wet.inputs[7])
    nt.links.new(mix_wet.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(map_wet.outputs["Result"], map_rough.inputs["Value"])
    nt.links.new(map_rough.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(n_fine.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_real_ocean_mat() -> tuple[bpy.types.Material, list[bpy.types.ShaderNode]]:
    mat = bpy.data.materials.new(name="RealOceanWater")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.98, 1.0, 1.0, 1.0)
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Roughness"].default_value = 0.016
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.55

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    mapping1 = nt.nodes.new("ShaderNodeMapping")
    mapping1.inputs["Scale"].default_value = (1.0, 1.32, 1.0)

    n_mid = nt.nodes.new("ShaderNodeTexNoise")
    n_mid.noise_dimensions = "4D"
    n_mid.inputs["Scale"].default_value = 0.82
    n_mid.inputs["Detail"].default_value = 7.0
    n_mid.inputs["Roughness"].default_value = 0.56

    n_fine = nt.nodes.new("ShaderNodeTexNoise")
    n_fine.noise_dimensions = "4D"
    n_fine.inputs["Scale"].default_value = 3.20
    n_fine.inputs["Detail"].default_value = 9.0
    n_fine.inputs["Roughness"].default_value = 0.58

    b_mid = nt.nodes.new("ShaderNodeBump")
    b_mid.inputs["Strength"].default_value = 0.29
    b_mid.inputs["Distance"].default_value = 0.10

    b_fine = nt.nodes.new("ShaderNodeBump")
    b_fine.inputs["Strength"].default_value = 0.17
    b_fine.inputs["Distance"].default_value = 0.032

    nt.links.new(geom.outputs["Position"], mapping1.inputs["Vector"])
    nt.links.new(mapping1.outputs["Vector"], n_mid.inputs["Vector"])
    nt.links.new(mapping1.outputs["Vector"], n_fine.inputs["Vector"])
    nt.links.new(n_mid.outputs["Fac"], b_mid.inputs["Height"])
    nt.links.new(b_mid.outputs["Normal"], b_fine.inputs["Normal"])
    nt.links.new(n_fine.outputs["Fac"], b_fine.inputs["Height"])
    nt.links.new(b_fine.outputs["Normal"], bsdf.inputs["Normal"])

    # 读取写入海面网格顶点的物理尾流白沫属性 "wake_foam"，用高频 4D 气泡噪点打散成自然水花泡沫
    attr_foam = nt.nodes.new("ShaderNodeAttribute")
    attr_foam.attribute_name = "wake_foam"

    n_foam = nt.nodes.new("ShaderNodeTexNoise")
    n_foam.noise_dimensions = "4D"
    n_foam.inputs["Scale"].default_value = 9.5
    n_foam.inputs["Detail"].default_value = 10.0
    n_foam.inputs["Roughness"].default_value = 0.68
    nt.links.new(geom.outputs["Position"], n_foam.inputs["Vector"])

    # 泡沫强度 = wake_foam * 高对比气泡噪点（仅限双桨后方细碎纯净白泡，绝不发灰脏水）
    math_mul = nt.nodes.new("ShaderNodeMath")
    math_mul.operation = "MULTIPLY"
    ramp_bubble = nt.nodes.new("ShaderNodeValToRGB")
    ramp_bubble.color_ramp.elements[0].position = 0.44
    ramp_bubble.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp_bubble.color_ramp.elements[1].position = 0.78
    ramp_bubble.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(n_foam.outputs["Fac"], ramp_bubble.inputs["Fac"])
    nt.links.new(attr_foam.outputs["Fac"], math_mul.inputs[0])
    nt.links.new(ramp_bubble.outputs["Color"], math_mul.inputs[1])

    clamp_foam = nt.nodes.new("ShaderNodeClamp")
    clamp_foam.inputs["Min"].default_value = 0.0
    clamp_foam.inputs["Max"].default_value = 0.68
    nt.links.new(math_mul.outputs["Value"], clamp_foam.inputs["Value"])

    # 纯净日光微亮白水泡 BSDF（杜绝暗影下发灰发泥）
    foam_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    foam_bsdf.inputs["Base Color"].default_value = (0.96, 0.99, 1.0, 1.0)
    foam_bsdf.inputs["Roughness"].default_value = 0.32
    if "Emission Color" in foam_bsdf.inputs:
        foam_bsdf.inputs["Emission Color"].default_value = (0.92, 0.97, 1.0, 1.0)
        foam_bsdf.inputs["Emission Strength"].default_value = 0.14
    if "Specular IOR Level" in foam_bsdf.inputs:
        foam_bsdf.inputs["Specular IOR Level"].default_value = 0.45

    mix_surface = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(clamp_foam.outputs["Result"], mix_surface.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_surface.inputs[1])
    nt.links.new(foam_bsdf.outputs["BSDF"], mix_surface.inputs[2])
    nt.links.new(mix_surface.outputs["Shader"], out.inputs["Surface"])

    vol_abs = nt.nodes.new("ShaderNodeVolumeAbsorption")
    vol_abs.inputs["Color"].default_value = (0.34, 0.80, 0.88, 1.0)
    vol_abs.inputs["Density"].default_value = 0.42

    vol_sct = nt.nodes.new("ShaderNodeVolumeScatter")
    vol_sct.inputs["Color"].default_value = (0.06, 0.34, 0.46, 1.0)
    vol_sct.inputs["Density"].default_value = 0.14
    vol_sct.inputs["Anisotropy"].default_value = 0.62

    add_vol = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(vol_abs.outputs["Volume"], add_vol.inputs[0])
    nt.links.new(vol_sct.outputs["Volume"], add_vol.inputs[1])
    nt.links.new(add_vol.outputs["Shader"], out.inputs["Volume"])
    return mat, [n_mid, n_fine, mapping1, n_foam]


def _add_box(
    name: str,
    center: tuple[float, float, float],
    half_size: tuple[float, float, float],
    mat: bpy.types.Material,
    *,
    parent: bpy.types.Object | None = None,
    bevel: float = 0.0,
    euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.scale(bm, vec=Vector(half_size), verts=bm.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(center)
    obj.rotation_euler = Euler(euler, "XYZ")
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def _add_cyl(
    name: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    radius: float,
    mat: bpy.types.Material,
    *,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    v0, v1 = Vector(p0), Vector(p1)
    diff = v1 - v0
    length = diff.length
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=20, radius1=radius, radius2=radius, depth=max(length, 1e-4)
    )
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    obj.location = 0.5 * (v0 + v1)
    if length > 1e-6:
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(diff.normalized())
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def _add_sphere(
    name: str,
    center: tuple[float, float, float],
    radius: float,
    mat: bpy.types.Material,
    *,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(center)
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def _load_stl_mesh(stl_path: Path, name: str) -> bpy.types.Mesh:
    import struct

    data = stl_path.read_bytes()
    n_tris = struct.unpack("<I", data[80:84])[0] if len(data) >= 84 else -1
    if len(data) < 84 or len(data) != 84 + 50 * n_tris:
        bpy.ops.wm.stl_import(filepath=str(stl_path))
        obj = bpy.context.active_object
        mesh = obj.data
        mesh.name = name
        bpy.data.objects.remove(obj, do_unlink=True)
        return mesh

    raw = np.frombuffer(
        data[84:],
        dtype=np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]),
    )
    verts = raw["v"].reshape(-1, 3)
    _, uniq_idx, inv_idx = np.unique(np.round(verts, 5), axis=0, return_index=True, return_inverse=True)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts[uniq_idx].tolist(), [], inv_idx.reshape(-1, 3).tolist())
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    return mesh


def _eval_wave_scalar(wave_comps: dict[str, Any] | None, x: float, y: float, t: float) -> float:
    if not wave_comps or not wave_comps.get("active", False):
        return 0.0
    amps = np.asarray(wave_comps["amplitudes"], dtype=np.float64)
    ks = np.asarray(wave_comps["wavenumbers"], dtype=np.float64)
    cdirs = np.asarray(wave_comps["cos_dirs"], dtype=np.float64)
    sdirs = np.asarray(wave_comps["sin_dirs"], dtype=np.float64)
    omegas = np.asarray(wave_comps["omegas"], dtype=np.float64)
    phases = np.asarray(wave_comps["phases"], dtype=np.float64)
    th = ks * (x * cdirs + y * sdirs) - omegas * float(t) + phases
    return float(np.sum(amps * np.cos(th)))


def _eval_wave_array(wave_comps: dict[str, Any] | None, xs: np.ndarray, ys: np.ndarray, t: float) -> np.ndarray:
    if not wave_comps or not wave_comps.get("active", False):
        return np.zeros_like(xs, dtype=np.float64)
    amps = np.asarray(wave_comps["amplitudes"], dtype=np.float64)
    ks = np.asarray(wave_comps["wavenumbers"], dtype=np.float64)
    cdirs = np.asarray(wave_comps["cos_dirs"], dtype=np.float64)
    sdirs = np.asarray(wave_comps["sin_dirs"], dtype=np.float64)
    omegas = np.asarray(wave_comps["omegas"], dtype=np.float64)
    phases = np.asarray(wave_comps["phases"], dtype=np.float64)
    eta = np.zeros_like(xs, dtype=np.float64)
    tf = float(t)
    for i in range(amps.size):
        th = ks[i] * (xs * cdirs[i] + ys * sdirs[i]) - omegas[i] * tf + phases[i]
        eta += amps[i] * np.cos(th)
    return eta


class SingleDockRealOceanScene:
    """单泊位 + 单船 + 1300 m 无缝物理光追动态海水持久化场景（供视频连渲与论文关键帧共享）。"""

    def __init__(self, assets_dir: Path, width: int, height: int, samples: int) -> None:
        self.assets_dir = Path(assets_dir)
        _clear_scene()
        _configure_cycles_optix(width=width, height=height, samples=samples)
        _setup_nishita_sky()

        # 1. 独立 U 型码头（100% 对齐 assets/usv_berthing.xml，深入水下避免悬空）
        mat_conc = _make_concrete_mat()
        mat_fender = _make_pbr_mat("RubberFender", _hex_to_linear_rgba("#D97A18"), roughness=0.52)
        mat_bollard = _make_pbr_mat("BollardIron", (0.04, 0.045, 0.055, 1.0), roughness=0.42, metallic=0.65)

        _add_box("dock_end_wall", (2.05, 0.0, -0.765), (0.45, 2.45, 1.435), mat_conc, bevel=0.03)
        _add_box("dock_pier_left", (0.0, 1.85, -0.765), (1.60, 0.60, 1.435), mat_conc, bevel=0.03)
        _add_box("dock_pier_right", (0.0, -1.85, -0.765), (1.60, 0.60, 1.435), mat_conc, bevel=0.03)
        for bi, (bx, by) in enumerate(((1.85, 1.65), (1.85, -1.65), (-1.20, 1.85), (-1.20, -1.85))):
            _add_cyl(f"bollard_{bi}", (bx, by, 0.65), (bx, by, 0.87), 0.08, mat_bollard)

        _add_box("fender_end", (1.52, 0.0, 0.11), (0.12, 1.22, 0.16), mat_fender, bevel=0.025)
        _add_box("fender_left", (-0.095, 1.18, 0.11), (1.475, 0.12, 0.16), mat_fender, bevel=0.025)
        _add_box("fender_right", (-0.095, -1.18, 0.11), (1.475, 0.12, 0.16), mat_fender, bevel=0.025)
        _add_sphere("fender_entry_l", (-1.58, 1.26, 0.15), 0.15, mat_fender)
        _add_sphere("fender_entry_r", (-1.58, -1.26, 0.15), 0.15, mat_fender)

        # 端墙顶面方法色标条（可随切换方法动态变色）
        self.deck_accent_mat = _make_pbr_mat("DeckAccent", _hex_to_linear_rgba("#1B5E9E"), roughness=0.42)
        _add_box("dock_deck_bar", (2.05, 0.0, 0.678), (0.20, 1.15, 0.008), self.deck_accent_mat, bevel=0.004)

        # 2. 单一无缝 1300 m 自适应封闭海水体（核心区 0.25 m 高密，16~38 m 柔和衰减消除远海折棱）
        self.ocean_mat, self.ocean_anim_nodes = _make_real_ocean_mat()
        self._build_unified_ocean(depth=2.8)

        # 3. 船体（原版 STL 网格装配）
        self.usv_accent_mat = _make_pbr_mat("USVAccent", _hex_to_linear_rgba("#1B5E9E"), roughness=0.28, coat_weight=0.35)
        self.usv_root, self.lprop, self.rprop = self._build_usv()

        # 4. 相机（已彻底移除圆柱体假轨迹管，改由海面网格自身的真实开尔文 V 型扩散波纹与水花白沫呈现尾迹）
        cam_data = bpy.data.cameras.new("RenderCam")
        cam_data.lens = 36.0
        cam_data.clip_start = 0.1
        cam_data.clip_end = 2500.0
        self.cam_obj = bpy.data.objects.new("RenderCam", cam_data)
        bpy.context.collection.objects.link(self.cam_obj)
        bpy.context.scene.camera = self.cam_obj

        self._wake_attr = self.ocean_mesh.attributes.new(name="wake_foam", type="FLOAT", domain="POINT")
        self._wake_buf = np.zeros(len(self._ocean_coords), dtype=np.float32)

    def _build_unified_ocean(self, depth: float) -> None:
        def _axis(c_min: float, c_max: float, n_core: int, f_min: float, f_max: float, n_far: int) -> np.ndarray:
            core = np.linspace(c_min, c_max, n_core, dtype=np.float64)
            ls = np.geomspace(1.0, abs(c_min - f_min) + 1.0, n_far + 1, dtype=np.float64)[1:] - 1.0
            rs = np.geomspace(1.0, abs(f_max - c_max) + 1.0, n_far + 1, dtype=np.float64)[1:] - 1.0
            return np.concatenate([(c_min - ls)[::-1], core, c_max + rs])

        xs = _axis(-16.0, 12.0, 168, -650.0, 650.0, 24)
        ys = _axis(-14.0, 14.0, 168, -650.0, 650.0, 24)
        nx, ny = len(xs), len(ys)
        XX, YY = np.meshgrid(xs, ys, indexing="xy")
        self._wx = XX.ravel()
        self._wy = YY.ravel()
        self._n_top = nx * ny

        # 在 16 m 核心港池内保留 100% 物理精确波高，16~38 m 柔顺回落至 0，彻底消除远海大网格折棱
        r_dist = np.hypot(self._wx + 2.0, self._wy)
        t_rad = np.clip((38.0 - r_dist) / 22.0, 0.0, 1.0)
        self._taper = t_rad * t_rad * (3.0 - 2.0 * t_rad)

        top_v = np.stack([self._wx, self._wy, np.zeros_like(self._wx)], axis=-1)
        bot_c = np.array(
            [[xs[0], ys[0], -depth], [xs[-1], ys[0], -depth], [xs[-1], ys[-1], -depth], [xs[0], ys[-1], -depth]],
            dtype=np.float64,
        )
        all_v = np.vstack([top_v, bot_c])

        ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="xy")
        v0 = (jj * nx + ii).ravel()
        quads = np.stack([v0, v0 + 1, v0 + nx + 1, v0 + nx], axis=-1).tolist()
        b0, b1, b2, b3 = self._n_top, self._n_top + 1, self._n_top + 2, self._n_top + 3
        faces = quads + [
            [b0, b3, b2, b1],
            list(range(0, nx)) + [b1, b0],
            [j * nx + (nx - 1) for j in range(ny)] + [b2, b1],
            [(ny - 1) * nx + i for i in range(nx - 1, -1, -1)] + [b3, b2],
            [j * nx for j in range(ny - 1, -1, -1)] + [b0, b3],
        ]
        self.ocean_mesh = bpy.data.meshes.new("OceanUnifiedMesh")
        self.ocean_mesh.from_pydata(all_v.tolist(), [], faces)
        self.ocean_mesh.update()
        for poly in self.ocean_mesh.polygons:
            poly.use_smooth = True
        ocean_obj = bpy.data.objects.new("OceanUnified", self.ocean_mesh)
        ocean_obj.data.materials.append(self.ocean_mat)
        bpy.context.collection.objects.link(ocean_obj)

        mat_bed = _make_pbr_mat("HarborSeabed", (0.14, 0.19, 0.17, 1.0), roughness=0.95)
        _add_box("HarborSeabed", (0.0, 0.0, -3.00), (680.0, 680.0, 0.15), mat_bed)
        self._ocean_coords = all_v.copy()

    def _build_usv(self) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
        mesh_dir = self.assets_dir / "meshes"
        stls = {
            k: _load_stl_mesh(mesh_dir / f"{k}.stl", f"stl_{k}")
            for k in (
                "pontoon_bottom_red",
                "pontoon_rubrail_black",
                "pontoon_upper_white",
                "pontoon_aft_cowling_white",
                "outboard_cowl",
                "thruster_nozzle",
                "propeller_3blade",
            )
        }
        mats = {
            "white": _make_pbr_mat("HullWhite", (0.86, 0.88, 0.90, 1.0), roughness=0.20, coat_weight=0.45),
            "red": _make_pbr_mat("HullRed", (0.48, 0.045, 0.04, 1.0), roughness=0.35, coat_weight=0.20),
            "rubrail": _make_pbr_mat("Rubrail", (0.025, 0.028, 0.032, 1.0), roughness=0.58),
            "belt": _make_pbr_mat("BeltWhite", (0.66, 0.69, 0.72, 1.0), roughness=0.65),
            "slat": _make_pbr_mat("SlatDark", (0.07, 0.08, 0.09, 1.0), roughness=0.55),
            "hopper": _make_pbr_mat("Hopper", (0.10, 0.11, 0.13, 1.0), roughness=0.70),
            "bumper": _make_pbr_mat("Bumper", (0.26, 0.28, 0.30, 1.0), roughness=0.60),
            "sensor": _make_pbr_mat("SensorDark", (0.035, 0.04, 0.048, 1.0), roughness=0.35, metallic=0.25),
            "silver": _make_pbr_mat("CowlSilver", (0.62, 0.65, 0.69, 1.0), roughness=0.26, metallic=0.72),
            "pod": _make_pbr_mat("PodMetal", (0.07, 0.08, 0.10, 1.0), roughness=0.30, metallic=0.80),
            "brass": _make_pbr_mat("PropBrass", (0.76, 0.50, 0.12, 1.0), roughness=0.24, metallic=0.92),
        }

        root = bpy.data.objects.new("usv_root", None)
        root.rotation_mode = "QUATERNION"
        bpy.context.collection.objects.link(root)

        def _inst(name: str, mkey: str, pos: tuple[float, float, float], mat: bpy.types.Material) -> bpy.types.Object:
            obj = bpy.data.objects.new(name, stls[mkey])
            obj.location = Vector(pos)
            obj.data.materials.append(mat)
            bpy.context.collection.objects.link(obj)
            obj.parent = root
            return obj

        for side, sy in (("left", 0.395), ("right", -0.395)):
            _inst(f"{side}_bot", "pontoon_bottom_red", (0.0, sy, 0.0), mats["red"])
            _inst(f"{side}_rub", "pontoon_rubrail_black", (0.0, sy, 0.0), mats["rubrail"])
            _inst(f"{side}_up", "pontoon_upper_white", (0.0, sy, 0.0), mats["white"])
            _inst(f"{side}_cowl", "pontoon_aft_cowling_white", (0.0, sy, 0.0), mats["white"])
            _add_cyl(f"{side}_hatch", (0.68, sy, 0.250), (0.68, sy, 0.266), 0.085, mats["bumper"], parent=root)
            _add_box(f"{side}_bump", (0.97, sy, 0.250), (0.025, 0.048, 0.022), mats["bumper"], parent=root)

        conv = bpy.data.objects.new("usv_conv", None)
        conv.location = Vector((0.34, 0.0, 0.195))
        conv.rotation_euler = Euler((0.0, 0.3333, 0.0), "XYZ")
        bpy.context.collection.objects.link(conv)
        conv.parent = root
        _add_box("conv_bed", (0.0, 0.0, 0.0), (0.55, 0.205, 0.020), mats["belt"], parent=conv)
        _add_box("conv_rl", (0.0, 0.220, 0.022), (0.56, 0.018, 0.042), mats["white"], parent=conv)
        _add_box("conv_rr", (0.0, -0.220, 0.022), (0.56, 0.018, 0.042), mats["white"], parent=conv)
        for si, sx in enumerate((-0.45, -0.30, -0.15, 0.0, 0.15, 0.30, 0.45)):
            _add_box(f"slat_{si}", (sx, 0.0, 0.026), (0.018, 0.200, 0.014), mats["slat"], parent=conv)

        _add_box("bridge", (-0.16, 0.0, 0.10), (0.78, 0.25, 0.035), mats["rubrail"], parent=root)
        _add_box("hop_fl", (-0.55, 0.0, 0.16), (0.37, 0.23, 0.020), mats["hopper"], parent=root)
        _add_box("hop_bk", (-0.92, 0.0, 0.275), (0.022, 0.25, 0.115), mats["white"], parent=root)
        _add_box("hop_acc", (-0.935, 0.0, 0.315), (0.012, 0.24, 0.048), self.usv_accent_mat, parent=root)
        _add_box("hop_ll", (-0.55, 0.24, 0.265), (0.37, 0.014, 0.11), mats["hopper"], parent=root)
        _add_box("hop_rl", (-0.55, -0.24, 0.265), (0.37, 0.014, 0.11), mats["hopper"], parent=root)

        _add_cyl("mast", (0.04, 0.27, 0.34), (0.04, 0.27, 0.59), 0.014, mats["sensor"], parent=root)
        _add_box("cam_head", (0.06, 0.27, 0.60), (0.042, 0.028, 0.024), mats["sensor"], parent=root)
        _add_cyl("ant_l", (-0.68, 0.28, 0.38), (-0.71, 0.28, 0.70), 0.008, mats["white"], parent=root)
        _add_cyl("ant_r", (-0.68, -0.28, 0.38), (-0.71, -0.28, 0.70), 0.008, mats["white"], parent=root)

        props = []
        for side, sy in (("left", 0.395), ("right", -0.395)):
            _add_box(f"{side}_cl", (-1.020, sy, 0.165), (0.026, 0.038, 0.056), mats["sensor"], parent=root)
            _add_box(f"{side}_lg", (-1.064, sy, 0.070), (0.026, 0.014, 0.128), mats["sensor"], parent=root)
            _inst(f"{side}_cw", "outboard_cowl", (-1.088, sy, 0.258), mats["silver"])
            _add_cyl(f"{side}_pd", (-1.112, sy, -0.055), (-0.968, sy, -0.055), 0.032, mats["pod"], parent=root)
            _inst(f"{side}_nz", "thruster_nozzle", (-1.145, sy, -0.055), mats["sensor"])
            p_obj = _inst(f"{side}_pr", "propeller_3blade", (-1.148, sy, -0.055), mats["brass"])
            props.append(p_obj)
        return root, props[0], props[1]

    def set_accent_color(self, hex_color: str) -> None:
        rgba = _hex_to_linear_rgba(hex_color, 1.0)
        for mat in (self.deck_accent_mat, self.usv_accent_mat):
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            bsdf.inputs["Base Color"].default_value = rgba

    def set_wave_and_wake(
        self,
        wave_comps: dict[str, Any] | None,
        sim_time_s: float,
        qpos: list[float],
        trail_xy: list[list[float]] | None,
        thrust_lr: tuple[float, float],
        dt_step: float = 0.05,
    ) -> None:
        """同步更新真实 JONSWAP 物理大浪 + 船体划水向两侧扩散的开尔文 V 型尾波与螺旋桨气泡白沫。"""
        eta = _eval_wave_array(wave_comps, self._wx, self._wy, sim_time_s) * self._taper
        foam = np.zeros(self._n_top, dtype=np.float64)

        # ---- 1. 真实物理开尔文 V 型扩散尾波（沿历史航迹点发射向外扩散的环形重力波列，自然干涉成 V 字双臂波纹） ----
        if trail_xy and len(trail_xy) >= 3:
            pts = np.asarray(trail_xy, dtype=np.float64)
            n_pts = len(pts)
            # 取最近 5.5 秒航迹（每 0.20 s 一个波源点，共最多 ~28 个波源）
            max_hist = min(n_pts, int(round(5.5 / dt_step)))
            start_i = n_pts - max_hist
            stride = 4  # 0.20 s 间隔
            src_indices = list(range(start_i, n_pts - 1, stride))
            if src_indices:
                # 仅对船只航迹周围 12 m 局部水域计算尾波，提速 5 倍
                bx0, by0 = float(qpos[0]), float(qpos[1])
                near_mask = (np.abs(self._wx - bx0) < 13.0) & (np.abs(self._wy - by0) < 11.0)
                wx_n = self._wx[near_mask]
                wy_n = self._wy[near_mask]
                wake_eta = np.zeros_like(wx_n)
                wake_f = np.zeros_like(wx_n)

                c_spread = 0.68   # V 型尾波向两侧扩散波速 (m/s)
                k_wake = 5.8      # 尾波波数 (波长 ~1.08 m，与 0.16 m 网格精准匹配无锯齿)
                for si in src_indices:
                    age = (n_pts - 1 - si) * dt_step
                    if age < 0.08:
                        continue
                    # 船只在该时刻的真实航速与航向，静止停泊时不产生多余假尾浪
                    prev_i = max(0, si - 2)
                    dv = pts[min(n_pts - 1, si + 1)] - pts[prev_i]
                    spd = float(np.hypot(dv[0], dv[1])) / max(dt_step * (min(n_pts - 1, si + 1) - prev_i), 1e-4)
                    if spd < 0.06:
                        continue
                    spd_w = min(1.0, spd / 0.85)
                    hx, hy = dv[0] / max(np.hypot(dv[0], dv[1]), 1e-6), dv[1] / max(np.hypot(dv[0], dv[1]), 1e-6)

                    # 船首划开点位于该时刻质心前方 0.6 m 处
                    sx = float(pts[si, 0]) + 0.55 * hx
                    sy = float(pts[si, 1]) + 0.55 * hy
                    dx = wx_n - sx
                    dy = wy_n - sy
                    r = np.hypot(dx, dy)

                    # 随时间向外扩散的波环半径 R(age) = c_spread * age
                    r_ring = c_spread * age
                    sigma = 0.22 + 0.14 * age
                    env = np.exp(-0.5 * ((r - r_ring) / sigma) ** 2) * np.exp(-age / 2.4)
                    # 抑制船首正前方扩散（船只后方与左右两侧清晰发散成 V 型水波纹）
                    along = dx * hx + dy * hy
                    aft_gate = np.clip((0.30 - along) / 0.65, 0.0, 1.0)
                    # 纯净透明液态 V 型扩散水波（靠真实折射与光影反光呈现波纹，绝不铺大片脏白沫）
                    ring_wave = 0.036 * spd_w * env * aft_gate * np.cos(k_wake * (r - r_ring))
                    wake_eta += ring_wave

                    # 仅在最近 1.2 s 航迹中心线保留极细淡的一缕气泡水痕
                    if age < 1.3:
                        center_sig = 0.18 + 0.12 * age
                        center_f = 0.28 * spd_w * np.exp(-0.5 * (r / center_sig) ** 2) * np.exp(-age / 0.55)
                        wake_f = np.maximum(wake_f, center_f)

                eta[near_mask] += np.clip(wake_eta, -0.11, 0.11)
                foam[near_mask] = np.maximum(foam[near_mask], wake_f)

        # ---- 2. 双体船首分水微沫与双尾螺旋桨紧贴船尾的清亮气泡水花 ----
        bx, by = float(qpos[0]), float(qpos[1])
        qw, qx, qy, qz = (float(v) for v in qpos[3:7])
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cy, sy = math.cos(yaw), math.sin(yaw)
        near_b = (np.abs(self._wx - bx) < 3.6) & (np.abs(self._wy - by) < 3.6)
        dx_b = self._wx[near_b] - bx
        dy_b = self._wy[near_b] - by
        lx = cy * dx_b + sy * dy_b
        ly = -sy * dx_b + cy * dy_b

        tl, tr = abs(float(thrust_lr[0])), abs(float(thrust_lr[1]))
        pl, pr = min(1.0, tl / 70.0), min(1.0, tr / 70.0)
        behind = np.clip(-0.98 - lx, 0.0, None)
        start_ramp = np.clip((-0.92 - lx) / 0.18, 0.0, 1.0)
        spread = 0.11 + 0.13 * behind
        fade = np.exp(-behind / 0.55) * start_ramp
        jet_l = pl * fade * np.exp(-(((ly - 0.395) / spread) ** 2))
        jet_r = pr * fade * np.exp(-(((ly + 0.395) / spread) ** 2))
        bow_f = 0.24 * np.exp(-((np.hypot(lx - 0.88, ly - 0.395) / 0.16) ** 2)) + 0.24 * np.exp(
            -((np.hypot(lx - 0.88, ly + 0.395) / 0.16) ** 2)
        )
        prop_foam = np.clip(0.70 * (jet_l + jet_r) + bow_f * max(pl, pr, 0.25), 0.0, 0.82)
        foam[near_b] = np.maximum(foam[near_b], prop_foam)

        self._ocean_coords[: self._n_top, 2] = eta
        self.ocean_mesh.vertices.foreach_set("co", self._ocean_coords.ravel())
        self._wake_buf[: self._n_top] = foam.astype(np.float32)
        self._wake_attr.data.foreach_set("value", self._wake_buf)
        self.ocean_mesh.update()

        self.ocean_anim_nodes[0].inputs["W"].default_value = float(sim_time_s) * 0.22
        self.ocean_anim_nodes[1].inputs["W"].default_value = float(sim_time_s) * 0.45
        self.ocean_anim_nodes[3].inputs["W"].default_value = float(sim_time_s) * 0.65

    def set_usv_pose(self, qpos: list[float], sim_time_s: float, thrust_lr: tuple[float, float]) -> None:
        self.usv_root.location = Vector((float(qpos[0]), float(qpos[1]), float(qpos[2])))
        self.usv_root.rotation_quaternion = Quaternion((float(qpos[3]), float(qpos[4]), float(qpos[5]), float(qpos[6])))
        ang_l = float(sim_time_s) * (4.0 + 0.12 * float(thrust_lr[0]))
        ang_r = float(sim_time_s) * (4.0 + 0.12 * float(thrust_lr[1]))
        self.lprop.rotation_euler = Euler((ang_l, 0.0, 0.0), "XYZ")
        self.rprop.rotation_euler = Euler((-ang_r, 0.0, 0.0), "XYZ")

    def set_camera(self, location: list[float], target: list[float], lens_mm: float = 36.0) -> None:
        self.cam_obj.data.lens = float(lens_mm)
        self.cam_obj.location = Vector((float(location[0]), float(location[1]), float(location[2])))
        direction = Vector((float(target[0]), float(target[1]), float(target[2]))) - self.cam_obj.location
        self.cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    def render_to_file(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.context.scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)


def run_job_spec(job_json_path: Path) -> None:
    t0 = time.perf_counter()
    with job_json_path.open("r", encoding="utf-8") as f:
        job = json.load(f)

    assets_dir = Path(job["assets_dir"])
    width = int(job["width"])
    height = int(job["height"])
    samples = int(job["samples"])
    wave_bank: dict[str, Any] = job["wave_bank"]
    frames: list[dict[str, Any]] = job["frames"]

    scene = SingleDockRealOceanScene(assets_dir, width=width, height=height, samples=samples)
    total = len(frames)
    for idx, fr in enumerate(frames, start=1):
        out_p = Path(fr["out_path"])
        if job.get("skip_existing", False) and out_p.is_file() and out_p.stat().st_size > 1000:
            continue
        wid = str(fr["wave_id"])
        wcomps = wave_bank.get(wid)
        sim_t = float(fr["sim_time_s"])

        scene.set_accent_color(str(fr["accent_hex"]))
        tlr = tuple(fr.get("thrust_lr", (0.0, 0.0)))
        scene.set_wave_and_wake(wcomps, sim_t, fr["qpos"], fr.get("trail_xy"), tlr)
        scene.set_usv_pose(fr["qpos"], sim_t, tlr)
        scene.set_camera(fr["cam_loc"], fr["cam_target"], float(fr.get("lens_mm", 36.0)))
        scene.render_to_file(out_p)
        if idx == 1 or idx % 25 == 0 or idx == total:
            elapsed = time.perf_counter() - t0
            rate = elapsed / idx
            eta_s = rate * (total - idx)
            print(
                f"[BLENDER PROGRESS] {idx}/{total} ({elapsed:.1f}s elapsed, {rate:.2f}s/frame, ETA {eta_s:.0f}s)",
                flush=True,
            )

    print(f"[BLENDER JOB DONE] {total} frames in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-json", type=Path, required=True)
    args = parser.parse_args(argv)
    run_job_spec(args.job_json)


if __name__ == "__main__":
    main()
