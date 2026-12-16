"""Headless Blender 5.2.2 Cycles OptiX+OIDN Multi-Frame Showcase Sequence Renderer.

Renders smooth cosine-eased camera fly-through + optional animated knight + gentle
sun sweep sequences at 512x512 (or arbitrary `--res`) for full-PBR Intel scenes.
Supports `--preview-4` to render 4 keyframes [0, 40, 80, 119] for fast visual QC
before running the full 120-frame sequence.

Usage:
  blender -b -P src/render/render_intel_showcase.py -- \
      --scene intel_sponza --blend assets/intel_pbr/intel_sponza_full.blend \
      --out data/raw/intel_showcase/intel_sponza_full --num-frames 120 --res 512 --spp 128 --resume
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import bpy
from mathutils import Euler, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from render_hit_passes import (  # noqa: E402
    _is_camera_clear,
    aim_camera,
    build_compositor_5x,
    render_single_frame,
    setup_cycles_optix,
)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True, choices=["intel_sponza", "jungle_ruins"])
    p.add_argument("--blend", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num-frames", type=int, default=120)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--spp", type=int, default=128)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--preview-4", action="store_true", help="Render only 4 evenly spaced keyframes for fast QC")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--texture-limit", default="4096", help="Cycles render texture limit to fit safely in 32GB VRAM")
    return p.parse_args(argv)


def _lerp_vec(a: Vector, b: Vector, t: float) -> Vector:
    return a * (1.0 - t) + b * t


def _sample_trajectory(scene_name: str, scene_cams: list, u: float) -> tuple[Vector, Vector, float]:
    """Return smooth cosine-eased (loc, target, lens_mm) along showcase fly-through."""
    s = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, u)))
    if scene_name == "intel_sponza":
        # Courtyard showcase sweep keeping animated knight (-4.8, -0.4), cypress tree, curtains & ivy in frame
        loc_start = Vector((-11.2, -1.8, 2.05))
        loc_mid = Vector((-8.8, 1.4, 2.25))
        loc_end = Vector((-6.9, -1.4, 2.35))
        tgt_start = Vector((-2.5, -0.1, 2.2))
        tgt_mid = Vector((-1.5, -0.2, 2.4))
        tgt_end = Vector((1.5, 0.1, 2.5))
        if s < 0.5:
            t = s * 2.0
            loc = _lerp_vec(loc_start, loc_mid, t)
            tgt = _lerp_vec(tgt_start, tgt_mid, t)
        else:
            t = (s - 0.5) * 2.0
            loc = _lerp_vec(loc_mid, loc_end, t)
            tgt = _lerp_vec(tgt_mid, tgt_end, t)
        return loc, tgt, 26.0

    # Jungle Ruins: prefer primary authored scene camera trajectory if present, else gentle pyramid fly-through
    if scene_cams:
        c0 = scene_cams[0]
        wloc, wquat, _ = c0.matrix_world.decompose()
        fwd = (wquat.to_matrix() @ Vector((0.0, 0.0, -1.0))).normalized()
        right = (wquat.to_matrix() @ Vector((1.0, 0.0, 0.0))).normalized()
        up = Vector((0.0, 0.0, 1.0))
        # Orbit & advance gently around hero camera view
        loc = wloc + right * (math.sin(2.0 * math.pi * s) * 2.4 - 1.2 + 2.4 * s) + fwd * (3.5 * s) + up * (0.6 * math.sin(math.pi * s))
        tgt = wloc + fwd * 18.0 + up * 1.2
        lens = max(22.0, min(35.0, float(c0.data.lens)))
        return loc, tgt, lens

    loc = _lerp_vec(Vector((-14.0, -16.0, 4.0)), Vector((-4.0, -9.0, 3.2)), s)
    tgt = _lerp_vec(Vector((2.0, 4.0, 4.5)), Vector((4.0, 8.0, 5.5)), s)
    return loc, tgt, 26.0


def main():
    args = parse_args()
    out_abs = os.path.abspath(args.out)
    tmp_dir = os.path.join(out_abs, "_tmp_exr")
    os.makedirs(tmp_dir, exist_ok=True)
    t0 = time.perf_counter()

    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(args.blend))
    scene = bpy.context.scene
    scene.frame_set(1)
    bpy.context.view_layer.update()

    scene_cams = [o for o in scene.objects if o.type == "CAMERA"]
    scene_cams.sort(key=lambda o: (0 if o == scene.camera else 1, o.name))

    cam_data = bpy.data.cameras.new("HiTShowcaseCam")
    cam_data.clip_start = 0.1
    cam_data.clip_end = 250.0
    cam_data.dof.use_dof = False
    cam_obj = bpy.data.objects.new("HiTShowcaseCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    setup_cycles_optix(scene, res=args.res, spp=args.spp, seed=args.seed)
    try:
        scene.cycles.texture_limit_render = str(args.texture_limit)
    except Exception:
        pass
    connected = build_compositor_5x(scene, tmp_dir, denoise_passes=True)

    # Locate primary SUN for subtle dynamic angle sweep
    sun_obj = None
    for obj in scene.objects:
        if obj.type == "LIGHT" and obj.data.type == "SUN":
            sun_obj = obj
            if obj.animation_data is not None:
                obj.animation_data_clear()
            break
    sun_base_rot = tuple(sun_obj.rotation_euler) if sun_obj is not None else None

    if args.preview_4:
        indices = [0, args.num_frames // 3, (2 * args.num_frames) // 3, args.num_frames - 1]
    else:
        indices = list(range(args.num_frames))

    rendered = 0
    skipped = 0
    for i in indices:
        f_npz = os.path.join(out_abs, f"frame_{i:04d}", "frame.npz")
        if args.resume and os.path.exists(f_npz):
            skipped += 1
            continue

        u = float(i) / float(max(1, args.num_frames - 1))
        # Advance skeletal animation cleanly (2x step gives fuller knight walk/sword motion over 120 frames)
        if args.scene == "intel_sponza":
            anim_f = 1 + int(i * 2)
            scene.frame_set(min(anim_f, 300))

        loc, tgt, lens_mm = _sample_trajectory(args.scene, scene_cams, u)
        cam_obj.data.lens = lens_mm
        aim_camera(cam_obj, loc, tgt)
        # Micro-nudge upward if a branch/column comes within 0.35m of lens
        for step_up in range(5):
            if _is_camera_clear(scene, cam_obj, min_clearance_m=0.35, min_forward_dist_m=1.0):
                break
            cam_obj.location = loc + Vector((0.0, 0.0, 0.3 * (step_up + 1)))

        if sun_obj is not None and sun_base_rot is not None:
            az_deg = -18.0 + 36.0 * u
            sun_obj.rotation_euler = Euler(
                (sun_base_rot[0], sun_base_rot[1], sun_base_rot[2] + math.radians(az_deg)),
                "XYZ",
            )

        render_single_frame(
            scene,
            connected,
            tmp_dir,
            out_abs,
            i,
            args.res,
            args.seed + i * 19,
            args.scene,
            True,
        )
        rendered += 1
        if rendered == 1 or rendered % 10 == 0 or i == indices[-1]:
            print(f"[showcase] [{args.scene}] frame {i} (done={rendered+skipped}/{len(indices)}, {time.perf_counter()-t0:.1f}s)")

    print(f"[PASS] {args.scene}: rendered={rendered}, skipped={skipped} -> {out_abs} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
