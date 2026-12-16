"""Hero Figure #3 Dynamic-Lighting Sequence Renderer (Blender 5.2.2 Cycles OptiX+OIDN).

Locks a hero camera in `classroom.blend` and smoothly sweeps the `sun` directional
light azimuth across 120 deg (frames 0..19) plus a sunset dimming/warmth ramp
(frames 20..23) to demonstrate real-time re-lighting without baked lightmaps.

Usage:
  blender -b -P src/render/render_dynamic_light.py -- \
      --blend assets/scenes/classroom/classroom/classroom.blend \
      --out data/raw/dynamic_light_classroom --num-frames 24 --res 256 --spp 256
"""

from __future__ import annotations

import argparse
import json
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
    aim_camera,
    build_compositor_5x,
    render_single_frame,
    setup_cycles_optix,
)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--blend", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num-frames", type=int, default=24)
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--spp", type=int, default=256)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--sun-energy", type=float, default=4.0)
    return p.parse_args(argv)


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

    # Hero pinhole camera matching classroom anchor 0
    cam_data = bpy.data.cameras.new("HiTDynCam")
    cam_data.lens = 26.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0
    cam_data.dof.use_dof = False
    cam_obj = bpy.data.objects.new("HiTDynCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    aim_camera(cam_obj, Vector((1.8, 0.8, 1.75)), Vector((-0.6, -2.8, 1.0)))

    # Clear animations on all lights and identify primary SUN + exterior fill
    sun_obj = None
    fill_lights = []
    for obj in scene.objects:
        if obj.type != "LIGHT":
            continue
        if obj.animation_data is not None:
            obj.animation_data_clear()
        if obj.data and obj.data.animation_data is not None:
            obj.data.animation_data_clear()
        if obj.data.type == "SUN" and sun_obj is None:
            sun_obj = obj
        elif obj.data.type == "AREA" and obj.data.energy > 100.0:
            fill_lights.append((obj, float(obj.data.energy)))

    if sun_obj is None:
        ldata = bpy.data.lights.new("DynSun", type="SUN")
        sun_obj = bpy.data.objects.new("DynSun", ldata)
        scene.collection.objects.link(sun_obj)
        sun_obj.rotation_euler = Euler((0.75, 0.0, 0.8), "XYZ")

    base_rot = tuple(sun_obj.rotation_euler)
    base_col = tuple(sun_obj.data.color)

    setup_cycles_optix(scene, res=args.res, spp=args.spp, seed=args.seed)
    connected = build_compositor_5x(scene, tmp_dir, denoise_passes=True)

    n_sweep = max(1, args.num_frames - 4)
    for i in range(args.num_frames):
        if i < n_sweep:
            u = float(i) / float(max(1, n_sweep - 1))
            az_off_deg = -60.0 + 120.0 * u
            el_off_deg = -8.0 + 16.0 * math.sin(math.pi * u)
            energy = args.sun_energy
            fill_scale = 1.0
            warm_u = 0.0
        else:
            v = float(i - n_sweep + 1) / float(max(1, args.num_frames - n_sweep))
            az_off_deg = 60.0 + 10.0 * v
            el_off_deg = 0.0
            energy = args.sun_energy * (1.0 - 0.85 * v)
            fill_scale = 1.0 - 0.65 * v
            warm_u = v

        rx = max(0.35, min(1.25, base_rot[0] + math.radians(el_off_deg)))
        ry = base_rot[1]
        rz = base_rot[2] + math.radians(az_off_deg)
        sun_obj.rotation_euler = Euler((rx, ry, rz), "XYZ")
        sun_obj.data.energy = float(energy)
        sun_obj.data.color = (
            (1.0 - warm_u) * base_col[0] + warm_u * 1.0,
            (1.0 - warm_u) * base_col[1] + warm_u * 0.62,
            (1.0 - warm_u) * base_col[2] + warm_u * 0.30,
        )
        for fobj, fenergy in fill_lights:
            fobj.data.energy = fenergy * fill_scale

        render_single_frame(
            scene,
            connected,
            tmp_dir,
            out_abs,
            i,
            args.res,
            args.seed + i * 37,
            "classroom_dynlight",
            True,
        )
        meta_path = os.path.join(out_abs, f"frame_{i:04d}", "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
            meta["sun_azimuth_deg"] = round(float(az_off_deg), 2)
            meta["sun_energy"] = round(float(energy), 3)
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(meta, mf, indent=2)

        print(
            f"[dyn_light] frame {i+1}/{args.num_frames} az={az_off_deg:+.1f}deg "
            f"energy={energy:.2f} ({time.perf_counter()-t0:.1f}s)"
        )

    print(f"[PASS] Rendered {args.num_frames} dynamic light frames -> {out_abs}")


if __name__ == "__main__":
    main()
