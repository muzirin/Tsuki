"""Build a packed Cycles-ready `.blend` from Khronos PBR Sponza glTF.

Usage:
  blender -b -P src/render/build_sponza_blend.py -- --gltf path/to/Sponza.gltf --out path/to/sponza.blend
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import bpy
from mathutils import Euler, Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--gltf", required=True, help="Path to Sponza.gltf or .glb")
    p.add_argument("--out", required=True, help="Output packed .blend path")
    return p.parse_args(argv)


def _scene_mesh_bbox(scene: bpy.types.Scene) -> tuple[Vector, Vector]:
    meshes = [o for o in scene.objects if o.type == "MESH"]
    bmin = Vector((math.inf, math.inf, math.inf))
    bmax = Vector((-math.inf, -math.inf, -math.inf))
    for obj in meshes:
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            bmin.x = min(bmin.x, wc.x)
            bmin.y = min(bmin.y, wc.y)
            bmin.z = min(bmin.z, wc.z)
            bmax.x = max(bmax.x, wc.x)
            bmax.y = max(bmax.y, wc.y)
            bmax.z = max(bmax.z, wc.z)
    if not meshes:
        return Vector((-10.0, -5.0, 0.0)), Vector((10.0, 5.0, 10.0))
    return bmin, bmax


def _setup_world_sky(scene: bpy.types.Scene) -> None:
    world = bpy.data.worlds.new("SponzaWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.6
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    sky = nt.nodes.new("ShaderNodeTexSky")
    for st in ("NISHITA", "MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "PREETHAM"):
        try:
            sky.sky_type = st
            break
        except Exception:
            continue
    for attr, val in (
        ("sun_disc", True),
        ("sun_elevation", math.radians(52.0)),
        ("sun_rotation", math.radians(30.0)),
    ):
        if hasattr(sky, attr):
            try:
                setattr(sky, attr, val)
            except Exception:
                pass
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])


def main() -> int:
    args = parse_args()
    gltf_abs = os.path.abspath(args.gltf)
    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=gltf_abs)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    bmin, bmax = _scene_mesh_bbox(scene)
    center = 0.5 * (bmin + bmax)
    span = bmax - bmin
    print(f"[build_sponza_blend] bbox={tuple(round(v, 3) for v in bmin)}..{tuple(round(v, 3) for v in bmax)}")

    _setup_world_sky(scene)

    # Remove any imported cameras/lights so we own clean Cycles lighting + cam
    for obj in list(scene.objects):
        if obj.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(obj, do_unlink=True)

    sun_data = bpy.data.lights.new("SponzaSun", type="SUN")
    sun_data.energy = 4.0
    sun_data.color = (1.0, 0.96, 0.90)
    sun_obj = bpy.data.objects.new("SponzaSun", sun_data)
    sun_obj.location = (center.x, center.y, bmax.z + 2.0)
    sun_obj.rotation_euler = Euler((math.radians(36.0), math.radians(18.0), math.radians(32.0)), "XYZ")
    scene.collection.objects.link(sun_obj)

    cam_data = bpy.data.cameras.new("SponzaCam")
    cam_data.lens = 28.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 200.0
    cam_obj = bpy.data.objects.new("SponzaCam", cam_data)
    cam_loc = Vector((
        max(bmin.x + 1.5, min(bmax.x - 1.5, center.x - 0.30 * span.x)),
        max(bmin.y + 1.0, min(bmax.y - 1.0, center.y)),
        max(bmin.z + 1.2, min(bmax.z - 1.5, bmin.z + 0.16 * span.z)),
    ))
    cam_tgt = Vector((
        max(bmin.x + 1.0, min(bmax.x - 1.0, center.x + 0.20 * span.x)),
        max(bmin.y + 0.5, min(bmax.y - 0.5, center.y + 0.04 * span.y)),
        max(bmin.z + 1.2, min(bmax.z - 1.5, bmin.z + 0.20 * span.z)),
    ))
    cam_obj.location = cam_loc
    cam_obj.rotation_euler = (cam_tgt - cam_loc).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=out_abs)
    print(f"[PASS] Saved packed Sponza scene to {out_abs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
