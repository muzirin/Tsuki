"""HiT-NeuralGI Stage 2/3 Headless Blender 5.2.2 LTS Cycles Multi-Bounce Pass Exporter.

Upgrades over v0.1:
  - Explicit Blender 5.2.2 `CompositorNodeDenoise` (OIDN, HDR=True, guided by Diffuse Color + Normal)
    applied directly to weighted `diff_ind * diff_col` and `direct` passes so GT indirect is
    noise-free (matches D1 quality-first & eliminates raw path-tracing grain).
  - Supports external CC0 / official Blender `.blend` indoor scenes (`--blend`) AND built-in
    procedural indoor scenes (`--scene cornell|room|corridor|hall|studio`).
  - Supports multi-resolution rendering (`--res 256` or `--res 512`) and provenance metadata.

Usage (Windows PowerShell with portable Blender 5.2.2):
  # Single scene (e.g. CC0 Classroom or procedural room)
  E:\\blender-5.2.2\\blender-5.2.2-windows-x64\\blender.exe -b -P src\\render\\render_hit_passes.py -- ^
      --scene room --num-frames 50 --res 256 --spp 256 --out data\\raw\\overfit_50_oidn

  # External CC0 .blend scene for Stage 3
  E:\\blender-5.2.2\\blender-5.2.2-windows-x64\\blender.exe -b -P src\\render\\render_hit_passes.py -- ^
      --blend assets\\scenes\\classroom\\classroom.blend --scene-id classroom ^
      --num-frames 800 --res 256 --spp 256 --out data\\raw\\v1\\classroom
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
import zlib

import bpy
import numpy as np
from mathutils import Euler, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "scenegen"))
import generators as G  # noqa: E402


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--blend", default="", help="Optional external .blend scene path")
    p.add_argument("--scene", default="room", choices=["cornell", "room", "corridor", "hall", "studio"])
    p.add_argument("--scene-id", default="", help="Logical scene ID for manifest/provenance")
    p.add_argument("--scene-config", default="", help="Optional JSON config for multi-camera/light sampling")
    p.add_argument("--rig", type=int, default=1, help="Lighting rig index for procedural scenes (0..3)")
    p.add_argument("--num-frames", type=int, default=50)
    p.add_argument("--start-frame", type=int, default=0, help="Starting frame index for sharded/resumed runs")
    p.add_argument("--resume", action="store_true", help="Skip frames whose frame.npz already exists")
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--spp", type=int, default=256)
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--no-pass-denoise", action="store_true", help="Disable compositor OIDN on indirect/direct passes")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def setup_cycles_optix(scene, res: int, spp: int, seed: int):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev_type in ("OPTIX", "CUDA", "NONE"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            if any(d.type == dev_type for d in prefs.devices):
                for d in prefs.devices:
                    d.use = (d.type == dev_type)
                print(f"[render_hit_passes] Cycles compute_device_type = {dev_type}")
                break
        except Exception:
            continue

    scene.cycles.samples = spp
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.01
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    scene.cycles.seed = seed

    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.use_compositing = True
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"

    vl = scene.view_layers[0]
    for attr in (
        "use_pass_z",
        "use_pass_normal",
        "use_pass_diffuse_direct",
        "use_pass_diffuse_indirect",
        "use_pass_diffuse_color",
        "use_pass_glossy_direct",
        "use_pass_glossy_indirect",
        "use_pass_glossy_color",
        "use_pass_transmission_direct",
        "use_pass_transmission_indirect",
        "use_pass_transmission_color",
        "use_pass_emit",
        "use_pass_environment",
    ):
        if hasattr(vl, attr):
            setattr(vl, attr, True)


def _mix_op(ng, blend_type: str, a, b):
    mx = ng.nodes.new("ShaderNodeMixRGB")
    mx.blend_type = blend_type
    mx.inputs[0].default_value = 1.0
    ng.links.new(a, mx.inputs[1])
    ng.links.new(b, mx.inputs[2])
    return mx.outputs[0]


def _denoise_pass(ng, img_sock, albedo_sock, normal_sock):
    dn = ng.nodes.new("CompositorNodeDenoise")
    ng.links.new(img_sock, dn.inputs["Image"])
    if albedo_sock is not None and "Albedo" in dn.inputs:
        ng.links.new(albedo_sock, dn.inputs["Albedo"])
    if normal_sock is not None and "Normal" in dn.inputs:
        ng.links.new(normal_sock, dn.inputs["Normal"])
    try:
        dn.inputs["HDR"].default_value = True
    except Exception:
        pass
    return dn.outputs[0]


def build_compositor_5x(scene, tmp_dir: str, denoise_passes: bool = True):
    """Blender 5.2.2 LTS compositor with OIDN denoising on weighted direct & indirect radiance."""
    ng = bpy.data.node_groups.new("HiTNeuralGIComp", "CompositorNodeTree")
    scene.compositing_node_group = ng
    rl = ng.nodes.new("CompositorNodeRLayers")
    sockets = {o.name: o for o in rl.outputs}

    diff_col = sockets.get("Diffuse Color")
    normal_ws = sockets.get("Normal")

    # Weighted Diffuse Indirect = Diffuse Indirect * Diffuse Color
    wtd_diff_ind = None
    if "Diffuse Indirect" in sockets and diff_col is not None:
        wtd_diff_ind = _mix_op(ng, "MULTIPLY", sockets["Diffuse Indirect"], diff_col)
        if denoise_passes:
            wtd_diff_ind = _denoise_pass(ng, wtd_diff_ind, diff_col, normal_ws)

    # Weighted Direct = DiffDir*DiffCol + GlossDir*GlossCol + TransDir*TransCol + Emission
    direct_terms = []
    for rad_name, col_name in (
        ("Diffuse Direct", "Diffuse Color"),
        ("Glossy Direct", "Glossy Color"),
        ("Transmission Direct", "Transmission Color"),
    ):
        if rad_name in sockets and col_name in sockets:
            direct_terms.append(_mix_op(ng, "MULTIPLY", sockets[rad_name], sockets[col_name]))
    if "Emission" in sockets:
        direct_terms.append(sockets["Emission"])

    wtd_direct = None
    if direct_terms:
        wtd_direct = direct_terms[0]
        for term in direct_terms[1:]:
            wtd_direct = _mix_op(ng, "ADD", wtd_direct, term)
        if denoise_passes:
            wtd_direct = _denoise_pass(ng, wtd_direct, diff_col, normal_ws)

    outputs_to_write = [
        ("direct_rad", wtd_direct, "RGBA", "RGBA"),
        ("indirect_rad", wtd_diff_ind, "RGBA", "RGBA"),
        ("diff_col", diff_col, "RGBA", "RGBA"),
        ("env", sockets.get("Environment"), "RGBA", "RGBA"),
        ("normal_ws", normal_ws, "RGBA", "RGBA"),
        ("depth", sockets.get("Depth"), "FLOAT", "BW"),
    ]

    connected = {}
    for key, sock, sock_type, color_mode in outputs_to_write:
        if sock is None:
            print(f"[render_hit_passes] WARNING: missing compositor source for {key!r}")
            continue
        fo = ng.nodes.new("CompositorNodeOutputFile")
        fo.directory = tmp_dir
        fo.file_name = ""
        fo.use_file_extension = True
        fo.format.media_type = "IMAGE"
        fo.format.file_format = "OPEN_EXR"
        fo.format.color_depth = "32"
        fo.format.color_mode = color_mode
        fo.format.exr_codec = "ZIP"
        fo.save_as_render = False
        fo.file_output_items.new(socket_type=sock_type, name=key)
        ng.links.new(sock, fo.inputs[key])
        connected[key] = fo

    print(
        f"[render_hit_passes] Blender 5.x compositor ready: {len(connected)} EXR outputs "
        f"(pass_oidn={denoise_passes})"
    )
    return connected


def _find_pass_exr(tmp_dir: str, key: str) -> str | None:
    exact = os.path.join(tmp_dir, f"{key}.exr")
    if os.path.exists(exact):
        return exact
    matches = sorted(glob.glob(os.path.join(tmp_dir, f"{key}*.exr")))
    return matches[0] if matches else None


def _load_exr_chw(path: str, h: int, w: int, channels: int) -> np.ndarray:
    img = bpy.data.images.load(path, check_existing=False)
    try:
        arr = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
        arr = np.flip(arr, axis=0)
        return np.transpose(arr[:, :, :channels], (2, 0, 1)).astype(np.float32).copy()
    finally:
        bpy.data.images.remove(img)


def render_single_frame(scene, connected: dict, tmp_dir: str, out_dir: str, frame_idx: int, res: int, seed: int, scene_id: str, pass_oidn: bool):
    scene.cycles.seed = seed
    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=False)

    def read_pass(key: str, channels: int = 3) -> np.ndarray:
        if key not in connected:
            return np.zeros((channels, res, res), dtype=np.float32)
        fpath = _find_pass_exr(tmp_dir, key)
        if not fpath:
            return np.zeros((channels, res, res), dtype=np.float32)
        return _load_exr_chw(fpath, res, res, channels)

    direct_linear = np.maximum(read_pass("direct_rad", 3), 0.0).astype(np.float32)
    indirect_linear = np.maximum(read_pass("indirect_rad", 3), 0.0).astype(np.float32)
    diff_col = read_pass("diff_col", 3)
    env_pos = np.maximum(read_pass("env", 3), 0.0).astype(np.float32)
    normal_ws = read_pass("normal_ws", 3)
    depth = read_pass("depth", 1)

    mask = ((depth > 0.0) & (depth < 1e4) & np.isfinite(depth)).astype(np.uint8)

    cam = scene.camera
    r_w2c = np.array(cam.matrix_world.inverted().to_3x3(), dtype=np.float32)
    n_cs = (r_w2c @ normal_ws.reshape(3, -1)).reshape(3, res, res)
    n_len = np.linalg.norm(n_cs, axis=0, keepdims=True)
    n_cs = np.where((mask > 0) & (n_len > 1e-6), n_cs / np.maximum(n_len, 1e-6), 0.0).astype(np.float32)

    # Zero indirect on background (sky) for exact physical consistency
    indirect_linear = np.where(mask > 0, indirect_linear, 0.0).astype(np.float32)
    final_linear = (direct_linear + indirect_linear + env_pos).astype(np.float32)

    fdir = os.path.join(out_dir, f"frame_{frame_idx:04d}")
    os.makedirs(fdir, exist_ok=True)
    np.savez_compressed(
        os.path.join(fdir, "frame.npz"),
        albedo=np.clip(diff_col, 0.0, 1.0).astype(np.float32),
        normal_cs=n_cs,
        depth=np.where(mask > 0, depth, 0.0).astype(np.float32),
        direct_linear=direct_linear,
        indirect_linear=indirect_linear,
        final_linear=final_linear,
        environment=env_pos,
        mask=mask,
    )
    with open(os.path.join(fdir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "scene_id": scene_id,
                "frame_idx": frame_idx,
                "seed": seed,
                "res": res,
                "pass_oidn": pass_oidn,
                "blender_version": bpy.app.version_string,
                "cam_loc": list(cam.location),
                "cam_rot_euler": list(cam.rotation_euler),
            },
            f,
            indent=2,
        )


def aim_camera(cam_obj, loc: Vector, tgt: Vector):
    cam_obj.location = loc
    direction = (tgt - loc).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _is_camera_clear(scene, cam_obj, min_clearance_m: float, min_forward_dist_m: float) -> bool:
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    loc = cam_obj.location.copy()
    axis_dirs = (
        Vector((1.0, 0.0, 0.0)),
        Vector((-1.0, 0.0, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((0.0, -1.0, 0.0)),
        Vector((0.0, 0.0, 1.0)),
        Vector((0.0, 0.0, -1.0)),
    )
    for d in axis_dirs:
        hit, _, _, _, _, _ = scene.ray_cast(depsgraph, loc, d, distance=min_clearance_m)
        if hit:
            return False
    fwd = (cam_obj.rotation_euler.to_matrix() @ Vector((0.0, 0.0, -1.0))).normalized()
    fwd_origin = loc + fwd * float(cam_obj.data.clip_start)
    hit_fwd, _, _, _, _, _ = scene.ray_cast(depsgraph, fwd_origin, fwd, distance=min_forward_dist_m)
    return not hit_fwd


def _apply_candidate_pose(cam_obj, cand: dict, rng: random.Random, cfg: dict, jitter: bool) -> None:
    pos_jit = cfg.get("pos_jitter", [0.4, 0.4, 0.2])
    tgt_jit = cfg.get("target_jitter", [0.6, 0.6, 0.3])
    rot_jit = cfg.get("rot_jitter", [0.08, 0.02, 0.25])
    lens_ratio = cfg.get("lens_jitter_ratio", [0.9, 1.1])

    cam_obj.data.clip_start = float(cand["clip_start"])
    cam_obj.data.clip_end = float(cand["clip_end"])

    dpos = Vector((
        rng.uniform(-pos_jit[0], pos_jit[0]),
        rng.uniform(-pos_jit[1], pos_jit[1]),
        rng.uniform(-pos_jit[2], pos_jit[2]),
    )) if jitter else Vector((0.0, 0.0, 0.0))

    if cand["kind"] == "anchor":
        dtgt = Vector((
            rng.uniform(-tgt_jit[0], tgt_jit[0]),
            rng.uniform(-tgt_jit[1], tgt_jit[1]),
            rng.uniform(-tgt_jit[2], tgt_jit[2]),
        )) if jitter else Vector((0.0, 0.0, 0.0))
        aim_camera(cam_obj, cand["loc"] + dpos, cand["target"] + dtgt)
    else:
        cam_obj.location = cand["loc"] + dpos
        if jitter:
            cam_obj.rotation_euler = (
                cand["rot"][0] + rng.uniform(-rot_jit[0], rot_jit[0]),
                cand["rot"][1] + rng.uniform(-rot_jit[1], rot_jit[1]),
                cand["rot"][2] + rng.uniform(-rot_jit[2], rot_jit[2]),
            )
        else:
            cam_obj.rotation_euler = cand["rot"]

    scale = rng.uniform(float(lens_ratio[0]), float(lens_ratio[1])) if jitter else 1.0
    cam_obj.data.lens = max(14.0, min(135.0, float(cand["lens"]) * scale))


def sample_camera_from_config(scene, cam_obj, pool: list[dict], frame_idx: int, rng: random.Random, cfg: dict) -> None:
    cand = pool[frame_idx % len(pool)]
    if frame_idx == 0:
        _apply_candidate_pose(cam_obj, cand, rng, cfg, jitter=False)
        return
    check_ray = bool(cfg.get("raycast_check", True))
    min_clr = float(cfg.get("min_clearance_m", 0.30))
    min_fwd = float(cfg.get("min_forward_dist_m", 0.80))
    for _ in range(24):
        _apply_candidate_pose(cam_obj, cand, rng, cfg, jitter=True)
        if not check_ray or _is_camera_clear(scene, cam_obj, min_clr, min_fwd):
            return
    _apply_candidate_pose(cam_obj, cand, rng, cfg, jitter=False)


def _collect_emissives_base() -> list:
    """Collect unlinked emissive strength/color sockets across all Blender materials."""
    emissives = []
    for mat in bpy.data.materials:
        if not mat.use_nodes or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "EMISSION":
                str_inp = node.inputs.get("Strength")
                col_inp = node.inputs.get("Color")
            elif node.type == "BSDF_PRINCIPLED":
                str_inp = node.inputs.get("Emission Strength")
                col_inp = node.inputs.get("Emission Color") or node.inputs.get("Emission")
                if col_inp is None or (not col_inp.is_linked and max(col_inp.default_value[:3]) <= 0.0):
                    continue
            else:
                continue
            if str_inp is None or str_inp.is_linked or float(str_inp.default_value) <= 0.0:
                continue
            unlinked_col = col_inp if (col_inp is not None and not col_inp.is_linked) else None
            base_col = tuple(unlinked_col.default_value) if unlinked_col is not None else None
            emissives.append((str_inp, float(str_inp.default_value), unlinked_col, base_col))
    return emissives


def perturb_lights_from_config(
    rng: random.Random, lights_base: list, world_base: dict, cfg: dict, emissives_base: list | None = None
) -> None:
    lcfg = cfg.get("lights", {})
    e_lo, e_hi = lcfg.get("energy_scale", [0.6, 1.5])
    sun_jit_deg = lcfg.get("sun_rot_jitter_deg", [20.0, 8.0, 90.0])
    move_pa = bool(lcfg.get("move_point_area", False))
    pa_jit = lcfg.get("point_area_pos_jitter", [0.4, 0.4, 0.15])
    temp_jit = bool(lcfg.get("color_temp_jitter", True))
    sky_lo, sky_hi = lcfg.get("sky_strength_scale", [0.6, 1.4])

    for obj, ltype, base_loc, base_rot, base_energy, base_col in lights_base:
        obj.data.energy = max(0.0, base_energy * rng.uniform(float(e_lo), float(e_hi)))
        if temp_jit:
            u = rng.uniform(0.0, 1.0)
            tint = (1.0 - 0.15 * u, 0.92 + 0.06 * u, 0.78 + 0.22 * u)
            obj.data.color = tuple(0.75 * base_col[c] + 0.25 * tint[c] for c in range(3))
        if ltype == "SUN":
            rx = base_rot[0] + math.radians(rng.uniform(-sun_jit_deg[0], sun_jit_deg[0]))
            ry = base_rot[1] + math.radians(rng.uniform(-sun_jit_deg[1], sun_jit_deg[1]))
            rz = base_rot[2] + math.radians(rng.uniform(-sun_jit_deg[2], sun_jit_deg[2]))
            obj.rotation_euler = Euler((max(0.15, min(1.25, rx)), ry, rz), "XYZ")
        elif move_pa:
            obj.location = base_loc + Vector((
                rng.uniform(-pa_jit[0], pa_jit[0]),
                rng.uniform(-pa_jit[1], pa_jit[1]),
                rng.uniform(-pa_jit[2], pa_jit[2]),
            ))

    for bg_node, base_str in world_base.get("backgrounds", []):
        bg_node.inputs["Strength"].default_value = max(0.0, base_str * rng.uniform(float(sky_lo), float(sky_hi)))
    for sky_node, base_elev, base_rot in world_base.get("skies", []):
        if hasattr(sky_node, "sun_elevation"):
            try:
                sky_node.sun_elevation = max(0.18, min(1.35, base_elev + math.radians(rng.uniform(-12.0, 12.0))))
            except Exception:
                pass
        if hasattr(sky_node, "sun_rotation"):
            try:
                sky_node.sun_rotation = base_rot + math.radians(rng.uniform(-sun_jit_deg[2], sun_jit_deg[2]))
            except Exception:
                pass

    if bool(lcfg.get("perturb_emissives", False)) and emissives_base:
        em_lo, em_hi = lcfg.get("emissive_scale", [0.8, 1.5])
        for str_inp, base_str, col_inp, base_col in emissives_base:
            str_inp.default_value = max(0.0, base_str * rng.uniform(float(em_lo), float(em_hi)))
            if temp_jit and col_inp is not None and base_col is not None:
                u = rng.uniform(0.0, 1.0)
                tint = (1.0 - 0.15 * u, 0.92 + 0.06 * u, 0.78 + 0.22 * u)
                col_inp.default_value = (
                    0.75 * base_col[0] + 0.25 * tint[0],
                    0.75 * base_col[1] + 0.25 * tint[1],
                    0.75 * base_col[2] + 0.25 * tint[2],
                    base_col[3],
                )


def perturb_camera_and_lights(scene, rng: random.Random, scene_info, base_cam_loc: Vector, base_cam_rot, lights_base):
    cam = scene.camera
    if scene_info and scene_info.get("anchors") and scene_info.get("targets"):
        a = rng.choice(scene_info["anchors"])
        t = rng.choice(scene_info["targets"])
        loc = Vector((a[0] + rng.uniform(-0.5, 0.5), a[2] + rng.uniform(-0.5, 0.5), a[1] + rng.uniform(-0.25, 0.25)))
        tgt = Vector((t[0] + rng.uniform(-0.6, 0.6), t[2] + rng.uniform(-0.6, 0.6), t[1] + rng.uniform(-0.3, 0.3)))
        aim_camera(cam, loc, tgt)
    else:
        cam.location = base_cam_loc + Vector((
            rng.uniform(-0.6, 0.6),
            rng.uniform(-0.6, 0.6),
            rng.uniform(-0.25, 0.25),
        ))
        cam.rotation_euler = (
            base_cam_rot[0] + rng.uniform(-0.15, 0.15),
            base_cam_rot[1] + rng.uniform(-0.04, 0.04),
            base_cam_rot[2] + rng.uniform(-0.35, 0.35),
        )

    for obj, _ltype, base_loc, _base_rot, base_energy, _base_col in lights_base:
        obj.location = base_loc + Vector((
            rng.uniform(-0.6, 0.6),
            rng.uniform(-0.6, 0.6),
            rng.uniform(-0.2, 0.2),
        ))
        obj.data.energy = base_energy * rng.uniform(0.6, 1.5)
        u = rng.uniform(0.0, 1.0)
        obj.data.color = (1.0 - 0.15 * u, 0.92 + 0.06 * u, 0.78 + 0.22 * u)


def _build_camera_pool(scene, cfg: dict) -> list[dict]:
    pool: list[dict] = []
    cam_whitelist = set(cfg.get("camera_whitelist", []))
    scene_cam_objs = [o for o in scene.objects if o.type == "CAMERA"]
    scene_cam_objs.sort(key=lambda o: (0 if o == scene.camera else 1, o.name))

    base_lens = float(scene.camera.data.lens) if scene.camera else 35.0
    base_c0 = float(scene.camera.data.clip_start) if scene.camera else 0.1
    base_c1 = float(scene.camera.data.clip_end) if scene.camera else 100.0

    if cfg.get("use_scene_cameras", True):
        for obj in scene_cam_objs:
            if cam_whitelist and obj.name not in cam_whitelist:
                continue
            wloc, wquat, _ = obj.matrix_world.decompose()
            pool.append({
                "kind": "scene_cam",
                "name": obj.name,
                "loc": wloc.copy(),
                "rot": tuple(wquat.to_euler("XYZ")),
                "lens": float(obj.data.lens),
                "clip_start": float(obj.data.clip_start),
                "clip_end": float(obj.data.clip_end),
            })

    for a in cfg.get("anchors", []):
        pool.append({
            "kind": "anchor",
            "loc": Vector(a["loc"]),
            "target": Vector(a["target"]),
            "lens": float(a.get("lens_mm", base_lens)),
            "clip_start": float(a.get("clip_start", base_c0)),
            "clip_end": float(a.get("clip_end", base_c1)),
        })
    return pool


def _collect_world_base(scene) -> dict:
    wbase: dict = {"backgrounds": [], "skies": []}
    world = scene.world
    if world and world.use_nodes and world.node_tree:
        for node in world.node_tree.nodes:
            if node.bl_idname == "ShaderNodeBackground" and "Strength" in node.inputs:
                wbase["backgrounds"].append((node, float(node.inputs["Strength"].default_value)))
            elif node.bl_idname == "ShaderNodeTexSky":
                wbase["skies"].append((
                    node,
                    float(getattr(node, "sun_elevation", 0.7)),
                    float(getattr(node, "sun_rotation", 0.0)),
                ))
    return wbase


def main():
    args = parse_args()
    out_abs = os.path.abspath(args.out)
    tmp_dir = os.path.join(out_abs, "_tmp_exr")
    os.makedirs(tmp_dir, exist_ok=True)
    t0 = time.perf_counter()

    scene_cfg = None
    if args.scene_config:
        with open(os.path.abspath(args.scene_config), "r", encoding="utf-8") as f:
            scene_cfg = json.load(f)

    scene_id = args.scene_id or (
        scene_cfg.get("scene_id") if scene_cfg else None
    ) or (
        os.path.splitext(os.path.basename(args.blend))[0] if args.blend else f"proc_{args.scene}_r{args.rig}"
    )
    pass_oidn = not args.no_pass_denoise

    if args.blend:
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(args.blend))
        scene_info = None
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene_info = G.build_scene(args.scene, args.seed, rig=args.rig)

    scene = bpy.context.scene
    scene.frame_set(1)
    bpy.context.view_layer.update()

    cam_pool = _build_camera_pool(scene, scene_cfg) if scene_cfg else []

    if scene.camera is not None:
        wloc, wquat, _ = scene.camera.matrix_world.decompose()
        init_loc = wloc.copy()
        init_rot = tuple(wquat.to_euler("XYZ"))
        init_lens = float(scene.camera.data.lens)
        init_c0 = float(scene.camera.data.clip_start)
        init_c1 = float(scene.camera.data.clip_end)
    else:
        init_loc = None
        init_rot = None
        init_lens = 35.0
        init_c0 = 0.1
        init_c1 = 100.0

    # Create an isolated pinhole camera (no keyframes, constraints, parent, or DOF blur)
    cam_data = bpy.data.cameras.new("HiTRenderCam")
    cam_data.lens = init_lens
    cam_data.clip_start = init_c0
    cam_data.clip_end = init_c1
    cam_data.dof.use_dof = False
    hit_cam = bpy.data.objects.new("HiTRenderCam", cam_data)
    scene.collection.objects.link(hit_cam)
    scene.camera = hit_cam

    if init_loc is not None:
        hit_cam.location = init_loc
        hit_cam.rotation_euler = init_rot
    elif scene_info and scene_info.get("anchors") and scene_info.get("targets"):
        a = scene_info["anchors"][0]
        t = scene_info["targets"][0]
        aim_camera(hit_cam, Vector((a[0], a[2], a[1])), Vector((t[0], t[2], t[1])))
    else:
        aim_camera(hit_cam, Vector((0.0, -3.0, 1.5)), Vector((0.0, 0.0, 1.0)))

    setup_cycles_optix(scene, res=args.res, spp=args.spp, seed=args.seed)
    connected = build_compositor_5x(scene, tmp_dir, denoise_passes=pass_oidn)

    base_cam_loc = hit_cam.location.copy()
    base_cam_rot = tuple(hit_cam.rotation_euler)
    lights_base = []
    for obj in scene.objects:
        if obj.type == "LIGHT":
            lights_base.append((obj, obj.data.type, obj.location.copy(), tuple(obj.rotation_euler), float(obj.data.energy), tuple(obj.data.color)))
            if obj.animation_data is not None:
                obj.animation_data_clear()
            if obj.data and obj.data.animation_data is not None:
                obj.data.animation_data_clear()
    world_base = _collect_world_base(scene)
    emissives_base = _collect_emissives_base()

    end_frame = args.start_frame + args.num_frames
    rendered_count = 0
    skipped_count = 0
    for i in range(args.start_frame, end_frame):
        frame_npz = os.path.join(out_abs, f"frame_{i:04d}", "frame.npz")
        if args.resume and os.path.exists(frame_npz):
            skipped_count += 1
            continue

        f_seed = zlib.crc32(f"{scene_id}:{args.seed}:{i}".encode("utf-8")) & 0x7FFFFFFF
        rng = random.Random(f_seed)
        if scene_cfg and cam_pool:
            sample_camera_from_config(scene, scene.camera, cam_pool, i, rng, scene_cfg)
            apply_on_f0 = bool(scene_cfg.get("lights", {}).get("apply_lights_on_frame0", False))
            if i > 0 or apply_on_f0:
                perturb_lights_from_config(rng, lights_base, world_base, scene_cfg, emissives_base)
        elif i > 0:
            perturb_camera_and_lights(scene, rng, scene_info, base_cam_loc, base_cam_rot, lights_base)

        render_single_frame(scene, connected, tmp_dir, out_abs, i, args.res, f_seed, scene_id, pass_oidn)
        rendered_count += 1
        done_now = rendered_count + skipped_count
        if rendered_count == 1 or done_now % 10 == 0 or i == end_frame - 1:
            print(f"[render_hit_passes] [{scene_id}] frame {i} ({done_now}/{args.num_frames}) ({time.perf_counter() - t0:.1f}s)")

    print(
        f"[PASS] Rendered {rendered_count} frames (skipped {skipped_count}) for {scene_id} "
        f"(pass_oidn={pass_oidn}) to {out_abs} in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
