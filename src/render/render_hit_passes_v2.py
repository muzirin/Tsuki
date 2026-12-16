"""HiT-NeuralGI v2 Headless Blender 5.2.2 LTS Cycles 14-ch + Vector Pass Exporter.

Upgrades over v1 (`render_hit_passes.py`, kept untouched):
  - Enables `roughness` ViewLayer AOV (`hit_roughness`) wired across scene materials.
  - Exports BOTH `indirect_full` (`DiffInd*DiffCol + GlossInd*GlossCol + TransInd*TransCol`)
    and `indirect_diffuse` (`DiffInd*DiffCol`), OIDN-denoised in compositor.
  - Computes 9-band SH world irradiance probe (`env_hint_linear`) evaluated on `normal_ws`.
  - Supports `--mode clip --clip-len 4` with keyframed smooth camera/light trajectories,
    emitting Cycles `Vector` pass converted to normalized `motion_uv` matching `warp_feature_map`.
  - Records full camera matrices & intrinsics (`fx, fy, cx, cy`) in `meta.json`.
"""

from __future__ import annotations

import argparse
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
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, os.pardir, "scenegen"))

import generators as G  # noqa: E402
from render_hit_passes import (  # noqa: E402
    _build_camera_pool,
    _collect_emissives_base,
    _collect_world_base,
    _denoise_pass,
    _find_pass_exr,
    _is_camera_clear,
    _load_exr_chw,
    _mix_op,
    aim_camera,
    perturb_camera_and_lights,
    perturb_lights_from_config,
    sample_camera_from_config,
)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--blend", default="", help="Optional external .blend scene path")
    p.add_argument("--scene", default="room", choices=["cornell", "room", "corridor", "hall", "studio"])
    p.add_argument("--scene-id", default="", help="Logical scene ID for manifest/provenance")
    p.add_argument("--scene-config", default="", help="Optional JSON config for camera/light sampling")
    p.add_argument("--rig", type=int, default=1, help="Lighting rig index for procedural scenes")
    p.add_argument("--mode", default="single", choices=["single", "clip"])
    p.add_argument("--num-frames", type=int, default=50, help="Frames in single mode (ignored if mode=clip)")
    p.add_argument("--start-frame", type=int, default=0, help="Starting frame index in single mode")
    p.add_argument("--num-clips", type=int, default=50, help="Number of L-frame clips in clip mode")
    p.add_argument("--start-clip", type=int, default=0, help="Starting clip index in clip mode")
    p.add_argument("--clip-len", type=int, default=4, help="Frames per temporal clip")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--spp", type=int, default=256)
    p.add_argument("--seed", type=int, default=20261215)
    p.add_argument("--device-type", default="CUDA", choices=["CUDA", "OPTIX", "CPU"], help="Cycles compute backend (CUDA avoids vGPU libvgpu.so OptiX cuMemGetInfo crash)")
    p.add_argument("--texture-limit", default="2048", help="Cycles render texture limit (2048 fits safely in 16GB)")
    p.add_argument("--no-pass-denoise", action="store_true")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def _wire_roughness_aov(vl) -> None:
    """Register ViewLayer VALUE AOV `hit_roughness` and wire shader Roughness sockets into it."""
    aov = next((a for a in vl.aovs if a.name == "hit_roughness"), None)
    if aov is None:
        aov = vl.aovs.add()
        aov.name = "hit_roughness"
        aov.type = "VALUE"

    for mat in bpy.data.materials:
        if not mat.use_nodes or mat.node_tree is None:
            continue
        nt = mat.node_tree
        # Remove any stale hit_roughness AOV node from prior runs
        for n in list(nt.nodes):
            if n.type == "OUTPUT_AOV" and getattr(n, "aov_name", "") == "hit_roughness":
                nt.nodes.remove(n)

        aov_node = nt.nodes.new("ShaderNodeOutputAOV")
        aov_node.aov_name = "hit_roughness"

        # Prefer Principled/Glossy/Glass BSDF Roughness; default 0.85 for pure diffuse
        rough_sock = None
        fallback_val = 0.85
        for node in nt.nodes:
            if node.type in ("BSDF_PRINCIPLED", "BSDF_GLOSSY", "BSDF_GLASS", "BSDF_REFRACTION"):
                inp = node.inputs.get("Roughness")
                if inp is not None:
                    if inp.is_linked:
                        rough_sock = inp.links[0].from_socket
                        break
                    fallback_val = float(inp.default_value)
                    rough_sock = None
                    break

        if rough_sock is not None:
            nt.links.new(rough_sock, aov_node.inputs["Value"])
        else:
            aov_node.inputs["Value"].default_value = float(max(0.0, min(1.0, fallback_val)))


def setup_cycles_v2(scene, res: int, spp: int, seed: int, texture_limit: str = "2048", device_type: str = "CUDA"):
    scene.render.engine = "CYCLES"
    if device_type == "CPU":
        scene.cycles.device = "CPU"
        print("[render_v2] Cycles compute_device_type = CPU")
    else:
        scene.cycles.device = "GPU"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        order = (device_type, "CUDA", "NONE") if device_type != "CUDA" else ("CUDA", "NONE")
        for dev_type in order:
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                if any(d.type == dev_type for d in prefs.devices):
                    for d in prefs.devices:
                        d.use = (d.type == dev_type)
                    print(f"[render_v2] Cycles compute_device_type = {dev_type}")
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
    if hasattr(scene.cycles, "texture_limit"):
        scene.cycles.texture_limit = str(texture_limit)
    if hasattr(scene.cycles, "texture_limit_render"):
        scene.cycles.texture_limit_render = str(texture_limit)

    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.use_motion_blur = False
    scene.render.use_compositing = True
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"

    vl = scene.view_layers[0]
    for attr in (
        "use_pass_z",
        "use_pass_normal",
        "use_pass_vector",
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

    _wire_roughness_aov(vl)


def _sum_terms(ng, terms):
    if not terms:
        return None
    acc = terms[0]
    for t in terms[1:]:
        acc = _mix_op(ng, "ADD", acc, t)
    return acc


def build_compositor_v2(scene, tmp_dir: str, denoise_passes: bool = True):
    """Blender 5.2.2 LTS compositor exporting direct, indirect_full, indirect_diff, roughness & vector."""
    ng = bpy.data.node_groups.new("HiTNeuralGIV2Comp", "CompositorNodeTree")
    scene.compositing_node_group = ng
    rl = ng.nodes.new("CompositorNodeRLayers")
    sockets = {o.name: o for o in rl.outputs}

    diff_col = sockets.get("Diffuse Color")
    normal_ws = sockets.get("Normal")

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
    wtd_direct = _sum_terms(ng, direct_terms)
    if wtd_direct is not None and denoise_passes:
        wtd_direct = _denoise_pass(ng, wtd_direct, diff_col, normal_ws)

    # Weighted Indirect Diffuse = DiffInd*DiffCol
    wtd_diff_ind = None
    if "Diffuse Indirect" in sockets and diff_col is not None:
        wtd_diff_ind = _mix_op(ng, "MULTIPLY", sockets["Diffuse Indirect"], diff_col)
        if denoise_passes:
            wtd_diff_ind = _denoise_pass(ng, wtd_diff_ind, diff_col, normal_ws)

    # Weighted Indirect Full = DiffInd*DiffCol + GlossInd*GlossCol + TransInd*TransCol
    ind_full_terms = []
    for rad_name, col_name in (
        ("Diffuse Indirect", "Diffuse Color"),
        ("Glossy Indirect", "Glossy Color"),
        ("Transmission Indirect", "Transmission Color"),
    ):
        if rad_name in sockets and col_name in sockets:
            ind_full_terms.append(_mix_op(ng, "MULTIPLY", sockets[rad_name], sockets[col_name]))
    wtd_ind_full = _sum_terms(ng, ind_full_terms)
    if wtd_ind_full is not None and denoise_passes:
        wtd_ind_full = _denoise_pass(ng, wtd_ind_full, diff_col, normal_ws)

    rough_sock = sockets.get("hit_roughness") or sockets.get("AOV: hit_roughness")
    vec_sock = sockets.get("Vector")

    outputs_to_write = [
        ("direct_rad", wtd_direct, "RGBA", "RGBA"),
        ("indirect_diffuse", wtd_diff_ind, "RGBA", "RGBA"),
        ("indirect_full", wtd_ind_full, "RGBA", "RGBA"),
        ("diff_col", diff_col, "RGBA", "RGBA"),
        ("env", sockets.get("Environment"), "RGBA", "RGBA"),
        ("normal_ws", normal_ws, "RGBA", "RGBA"),
        ("depth", sockets.get("Depth"), "FLOAT", "BW"),
        ("hit_roughness", rough_sock, "FLOAT", "BW"),
        ("vector", vec_sock, "RGBA", "RGBA"),
    ]

    connected = {}
    for key, sock, sock_type, color_mode in outputs_to_write:
        if sock is None:
            print(f"[render_v2] WARNING: missing compositor source for {key!r}")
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

    print(f"[render_v2] Compositor ready: {len(connected)}/9 EXR passes ({sorted(connected.keys())})")
    return connected


def compute_world_sh9_coeffs(main_scene, tmp_dir: str) -> np.ndarray:
    """Render 64x32 world-only equirectangular probe and project to 9 irradiance SH bands [9, 3]."""
    w = main_scene.world
    if w is None:
        return np.zeros((9, 3), dtype=np.float32)

    probe_name = "__HiTEnvProbeScene__"
    probe = bpy.data.scenes.get(probe_name)
    if probe is None:
        probe = bpy.data.scenes.new(probe_name)
        cd = bpy.data.cameras.new("HiTEnvProbeCam")
        cd.type = "PANO"
        cd.panorama_type = "EQUIRECTANGULAR"
        cam = bpy.data.objects.new("HiTEnvProbeCam", cd)
        probe.collection.objects.link(cam)
        cam.location = (0.0, 0.0, 0.0)
        cam.rotation_euler = (math.pi / 2.0, 0.0, 0.0)  # +Y forward, +Z up
        probe.camera = cam

    probe.world = w
    probe.render.engine = "CYCLES"
    probe.cycles.device = "CPU"
    probe.cycles.samples = 4
    probe.cycles.use_adaptive_sampling = False
    probe.cycles.use_denoising = False
    probe.cycles.max_bounces = 0
    ew, eh = 64, 32
    probe.render.resolution_x = ew
    probe.render.resolution_y = eh
    probe.render.resolution_percentage = 100
    probe.render.film_transparent = False
    probe.render.use_compositing = False
    probe.render.image_settings.file_format = "OPEN_EXR"
    probe.render.image_settings.color_depth = "32"
    probe.render.image_settings.color_mode = "RGB"

    exr_base = os.path.join(tmp_dir, "_env_probe")
    probe.render.filepath = exr_base

    orig_scene = bpy.context.window.scene if bpy.context.window else None
    try:
        if bpy.context.window:
            bpy.context.window.scene = probe
        bpy.ops.render.render(scene=probe.name, write_still=True)
    finally:
        if bpy.context.window and orig_scene is not None:
            bpy.context.window.scene = orig_scene

    exr_path = exr_base + ".exr"
    if not os.path.exists(exr_path):
        exr_path = exr_base
    rad_chw = _load_exr_chw(exr_path, eh, ew, 3)  # [3, eh, ew], top-down
    rad = np.maximum(np.transpose(rad_chw, (1, 2, 0)), 0.0)  # [eh, ew, 3]

    # World directions matching Equirectangular camera rotated (pi/2, 0, 0)
    u = (np.arange(ew, dtype=np.float32) + 0.5) / float(ew)
    v = (np.arange(eh, dtype=np.float32) + 0.5) / float(eh)
    theta = v[:, None] * math.pi              # 0 (+Z zenith) -> pi (-Z nadir)
    phi = (u[None, :] - 0.5) * (2.0 * math.pi)
    sin_t = np.sin(theta)
    dx = sin_t * np.sin(phi)
    dy = sin_t * np.cos(phi)
    dz = np.broadcast_to(np.cos(theta), (eh, ew))

    d_omega = sin_t * (math.pi / float(eh)) * (2.0 * math.pi / float(ew))  # [eh, ew]

    # Real SH basis Y_0..Y_8 with Ramamoorthi-Hanrahan irradiance convolution (pi, 2pi/3, pi/4) / pi
    # Divided by pi so Lambertian albedo=1 surface under uniform white sky L=1 gets E=1.0
    c0 = 0.282095 * 1.0
    c1 = 0.488603 * (2.0 / 3.0)
    c2 = 1.092548 * 0.25
    c3 = 0.315392 * 0.25
    c4 = 0.546274 * 0.25

    basis = np.stack(
        [
            np.full((eh, ew), c0, dtype=np.float32),
            c1 * dy,
            c1 * dz,
            c1 * dx,
            c2 * dx * dy,
            c2 * dy * dz,
            c3 * (3.0 * dz * dz - 1.0),
            c2 * dx * dz,
            c4 * (dx * dx - dy * dy),
        ],
        axis=0,
    )  # [9, eh, ew]

    weighted = basis[:, :, :, None] * d_omega[None, :, :, None] * rad[None, :, :, :]
    sh_coeffs = weighted.sum(axis=(1, 2)).astype(np.float32)  # [9, 3]
    return sh_coeffs


def eval_sh9_irradiance_ws(sh_coeffs: np.ndarray, normal_ws: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Evaluate 9-band irradiance SH `[9, 3]` at world-space normals `[3, H, W]` -> `[3, H, W]`."""
    nx, ny, nz = normal_ws[0], normal_ws[1], normal_ws[2]
    b = np.stack(
        [
            np.full_like(nx, 0.282095),
            0.488603 * ny,
            0.488603 * nz,
            0.488603 * nx,
            1.092548 * nx * ny,
            1.092548 * ny * nz,
            0.315392 * (3.0 * nz * nz - 1.0),
            1.092548 * nx * nz,
            0.546274 * (nx * nx - ny * ny),
        ],
        axis=0,
    )  # [9, H, W]
    irr = np.tensordot(sh_coeffs, b, axes=([0], [0])).astype(np.float32)  # [3, H, W]
    irr = np.maximum(irr, 0.0)
    fg = (mask > 0)
    return np.where(fg, irr, 0.0).astype(np.float32)


def _camera_intrinsics(cam_obj, res: int) -> dict:
    sw = float(cam_obj.data.sensor_width)
    lens = float(cam_obj.data.lens)
    fx = (lens / sw) * float(res)
    return {
        "lens_mm": lens,
        "sensor_width_mm": sw,
        "fx": fx,
        "fy": fx,
        "cx": 0.5 * float(res),
        "cy": 0.5 * float(res),
        "matrix_world": [list(row) for row in cam_obj.matrix_world],
    }


def render_single_frame_v2(
    scene,
    connected: dict,
    tmp_dir: str,
    out_dir: str,
    frame_idx: int,
    res: int,
    seed: int,
    scene_id: str,
    pass_oidn: bool,
    sh_coeffs: np.ndarray,
    clip_id: int = -1,
    clip_frame_idx: int = -1,
) -> None:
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
    indirect_diff = np.maximum(read_pass("indirect_diffuse", 3), 0.0).astype(np.float32)
    indirect_full = np.maximum(read_pass("indirect_full", 3), 0.0).astype(np.float32)
    diff_col = read_pass("diff_col", 3)
    env_pos = np.maximum(read_pass("env", 3), 0.0).astype(np.float32)
    normal_ws = read_pass("normal_ws", 3)
    depth = read_pass("depth", 1)
    roughness = np.clip(read_pass("hit_roughness", 1), 0.0, 1.0).astype(np.float32)
    vec_rgba = read_pass("vector", 4)  # top-down flipped [4, H, W]; (R, G) = offset to prev frame in px

    mask = ((depth > 0.0) & (depth < 1e4) & np.isfinite(depth)).astype(np.uint8)

    cam = scene.camera
    r_w2c = np.array(cam.matrix_world.inverted().to_3x3(), dtype=np.float32)
    n_cs = (r_w2c @ normal_ws.reshape(3, -1)).reshape(3, res, res)
    n_len = np.linalg.norm(n_cs, axis=0, keepdims=True)
    n_cs = np.where((mask > 0) & (n_len > 1e-6), n_cs / np.maximum(n_len, 1e-6), 0.0).astype(np.float32)

    indirect_diff = np.where(mask > 0, indirect_diff, 0.0).astype(np.float32)
    indirect_full = np.where(mask > 0, indirect_full, 0.0).astype(np.float32)
    roughness = np.where(mask > 0, roughness, 0.85).astype(np.float32)

    # Convert Blender bottom-up pixel vector (prev - curr) -> PyTorch top-down normalized [-1, 1] offset
    # Verified empirically against rigid warp in V2-2A smoke test
    du = vec_rgba[0:1] * (2.0 / float(res))
    dv = -vec_rgba[1:2] * (2.0 / float(res))
    motion_uv = np.where(mask > 0, np.concatenate([du, dv], axis=0), 0.0).astype(np.float32)

    env_hint_linear = eval_sh9_irradiance_ws(sh_coeffs, normal_ws, mask)
    final_linear = (direct_linear + indirect_full + env_pos).astype(np.float32)

    fdir = os.path.join(out_dir, f"frame_{frame_idx:04d}")
    os.makedirs(fdir, exist_ok=True)
    np.savez_compressed(
        os.path.join(fdir, "frame.npz"),
        albedo=np.clip(diff_col, 0.0, 1.0).astype(np.float32),
        normal_cs=n_cs,
        depth=np.where(mask > 0, depth, 0.0).astype(np.float32),
        direct_linear=direct_linear,
        indirect_full=indirect_full,
        indirect_diffuse=indirect_diff,
        final_linear=final_linear,
        environment=env_pos,
        roughness=roughness,
        env_hint_linear=env_hint_linear,
        motion_uv=motion_uv,
        mask=mask,
    )
    meta = {
        "format": "hit_neuralgi_v2_raw",
        "scene_id": scene_id,
        "frame_idx": frame_idx,
        "clip_id": clip_id,
        "clip_frame_idx": clip_frame_idx,
        "seed": seed,
        "res": res,
        "pass_oidn": pass_oidn,
        "blender_version": bpy.app.version_string,
        "sh9_coeffs": sh_coeffs.tolist(),
        "camera": _camera_intrinsics(cam, res),
    }
    with open(os.path.join(fdir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def _setup_clip_camera_keyframes(
    scene,
    cam_obj,
    cam_pool: list[dict],
    clip_idx: int,
    clip_len: int,
    rng: random.Random,
    cfg: dict | None,
    scene_info,
    base_cam_loc: Vector,
    base_cam_rot: tuple,
) -> None:
    """Sample a clear start & end camera pose and keyframe linearly over frames `1..clip_len`."""
    cam_obj.animation_data_clear()
    cam_obj.data.animation_data_clear()

    if cfg and cam_pool:
        sample_camera_from_config(scene, cam_obj, cam_pool, clip_idx, rng, cfg)
    else:
        perturb_camera_and_lights(scene, rng, scene_info, base_cam_loc, base_cam_rot, [])

    start_loc = cam_obj.location.copy()
    start_rot = Euler(cam_obj.rotation_euler, "XYZ")
    start_lens = float(cam_obj.data.lens)

    min_clr = float(cfg.get("min_clearance_m", 0.30)) if cfg else 0.30
    min_fwd = float(cfg.get("min_forward_dist_m", 0.80)) if cfg else 0.80
    check_ray = bool(cfg.get("raycast_check", True)) if cfg else True

    end_loc = start_loc.copy()
    end_rot = start_rot.copy()
    for _ in range(16):
        # Smooth camera motion over clip_len-1 steps (~0.24-0.65m total travel, 2-8 deg turn)
        step_dir = Vector((rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-0.35, 0.35)))
        if step_dir.length > 1e-4:
            step_dir.normalize()
        dist = rng.uniform(0.25, 0.65)
        cand_loc = start_loc + step_dir * dist
        cand_rot = Euler((
            start_rot.x + math.radians(rng.uniform(-3.0, 3.0)),
            start_rot.y + math.radians(rng.uniform(-1.0, 1.0)),
            start_rot.z + math.radians(rng.uniform(-8.0, 8.0)),
        ), "XYZ")
        cam_obj.location = cand_loc
        cam_obj.rotation_euler = cand_rot
        if not check_ray or _is_camera_clear(scene, cam_obj, min_clr, min_fwd):
            end_loc = cand_loc
            end_rot = cand_rot
            break

    # Keyframe linearly on frames 1..clip_len so Cycles Vector pass computes exact velocity
    for f, loc, rot in [(1, start_loc, start_rot), (clip_len, end_loc, end_rot)]:
        scene.frame_set(f)
        cam_obj.location = loc
        cam_obj.rotation_euler = rot
        cam_obj.data.lens = start_lens
        cam_obj.keyframe_insert(data_path="location", frame=f)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)
        cam_obj.data.keyframe_insert(data_path="lens", frame=f)

    if cam_obj.animation_data and cam_obj.animation_data.action:
        act = cam_obj.animation_data.action
        fcurves = getattr(act, "fcurves", None)
        if fcurves is not None:
            for fc in fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
    scene.frame_set(1)
    bpy.context.view_layer.update()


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

    scene_id = (
        args.scene_id
        or (scene_cfg.get("scene_id") if scene_cfg else None)
        or (os.path.splitext(os.path.basename(args.blend))[0] if args.blend else f"proc_{args.scene}_r{args.rig}")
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
        init_loc, init_rot, init_lens, init_c0, init_c1 = None, None, 35.0, 0.1, 100.0

    cam_data = bpy.data.cameras.new("HiTRenderCamV2")
    cam_data.lens = init_lens
    cam_data.clip_start = init_c0
    cam_data.clip_end = init_c1
    cam_data.dof.use_dof = False
    hit_cam = bpy.data.objects.new("HiTRenderCamV2", cam_data)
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

    setup_cycles_v2(
        scene,
        res=args.res,
        spp=args.spp,
        seed=args.seed,
        texture_limit=args.texture_limit,
        device_type=args.device_type,
    )
    connected = build_compositor_v2(scene, tmp_dir, denoise_passes=pass_oidn)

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

    rendered_count = 0
    skipped_count = 0

    if args.mode == "single":
        end_frame = args.start_frame + args.num_frames
        for i in range(args.start_frame, end_frame):
            frame_npz = os.path.join(out_abs, f"frame_{i:04d}", "frame.npz")
            if args.resume and os.path.exists(frame_npz):
                skipped_count += 1
                continue
            f_seed = zlib.crc32(f"{scene_id}:v2:{args.seed}:{i}".encode("utf-8")) & 0x7FFFFFFF
            rng = random.Random(f_seed)
            if scene_cfg and cam_pool:
                sample_camera_from_config(scene, scene.camera, cam_pool, i, rng, scene_cfg)
                apply_on_f0 = bool(scene_cfg.get("lights", {}).get("apply_lights_on_frame0", False))
                if i > 0 or apply_on_f0:
                    perturb_lights_from_config(rng, lights_base, world_base, scene_cfg, emissives_base)
            elif i > 0:
                perturb_camera_and_lights(scene, rng, scene_info, base_cam_loc, base_cam_rot, lights_base)

            sh_coeffs = compute_world_sh9_coeffs(scene, tmp_dir)
            render_single_frame_v2(
                scene, connected, tmp_dir, out_abs, i, args.res, f_seed, scene_id, pass_oidn, sh_coeffs
            )
            rendered_count += 1
            if rendered_count == 1 or (rendered_count + skipped_count) % 10 == 0:
                print(f"[render_v2] [{scene_id}] single frame {i} ({rendered_count + skipped_count}/{args.num_frames}) ({time.perf_counter()-t0:.1f}s)")
    else:
        end_clip = args.start_clip + args.num_clips
        for c_idx in range(args.start_clip, end_clip):
            clip_dir = os.path.join(out_abs, f"clip_{c_idx:04d}")
            last_npz = os.path.join(clip_dir, f"frame_{args.clip_len - 1:04d}", "frame.npz")
            if args.resume and os.path.exists(last_npz):
                skipped_count += args.clip_len
                continue

            c_seed = zlib.crc32(f"{scene_id}:v2clip:{args.seed}:{c_idx}".encode("utf-8")) & 0x7FFFFFFF
            rng = random.Random(c_seed)
            if scene_cfg:
                apply_on_f0 = bool(scene_cfg.get("lights", {}).get("apply_lights_on_frame0", False))
                if c_idx > 0 or apply_on_f0:
                    perturb_lights_from_config(rng, lights_base, world_base, scene_cfg, emissives_base)
            elif c_idx > 0:
                perturb_camera_and_lights(scene, rng, scene_info, base_cam_loc, base_cam_rot, lights_base)

            _setup_clip_camera_keyframes(
                scene, scene.camera, cam_pool, c_idx, args.clip_len, rng, scene_cfg, scene_info, base_cam_loc, base_cam_rot
            )
            sh_coeffs = compute_world_sh9_coeffs(scene, tmp_dir)
            for t in range(args.clip_len):
                scene.frame_set(t + 1)
                f_seed = (c_seed + t * 7919) & 0x7FFFFFFF
                render_single_frame_v2(
                    scene,
                    connected,
                    tmp_dir,
                    clip_dir,
                    t,
                    args.res,
                    f_seed,
                    scene_id,
                    pass_oidn,
                    sh_coeffs,
                    clip_id=c_idx,
                    clip_frame_idx=t,
                )
                rendered_count += 1
            print(f"[render_v2] [{scene_id}] clip {c_idx} ({args.clip_len}f) done ({time.perf_counter()-t0:.1f}s)")

    print(
        f"[PASS] V2 rendered {rendered_count} frames (skipped {skipped_count}) for {scene_id} "
        f"mode={args.mode} in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
