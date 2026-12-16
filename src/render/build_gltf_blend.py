"""Build a packed Cycles-ready `.blend` from an imported glTF/GLB research scene.

Usage:
  blender -b -P src/render/build_gltf_blend.py -- --gltf path/to/scene.gltf --out path/to/scene.blend
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import bpy
from mathutils import Euler, Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--gltf", required=True)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def _scene_mesh_bbox(scene: bpy.types.Scene) -> tuple[int, Vector, Vector]:
    meshes = [o for o in scene.objects if o.type == "MESH"]
    if not meshes:
        return 0, Vector((-4.0, -4.0, 0.0)), Vector((4.0, 4.0, 3.0))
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
    return len(meshes), bmin, bmax


def _count_emissive_materials() -> list[str]:
    emissive: list[str] = []
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.bl_idname == "ShaderNodeEmission":
                str_in = node.inputs.get("Strength")
                if str_in and (str_in.is_linked or float(str_in.default_value) > 0.0):
                    emissive.append(mat.name)
                    break
            elif node.bl_idname == "ShaderNodeBsdfPrincipled":
                es = node.inputs.get("Emission Strength")
                ec = node.inputs.get("Emission Color") or node.inputs.get("Emission")
                has_val = es is not None and (es.is_linked or float(es.default_value) > 0.0)
                if has_val and ec is not None:
                    if ec.is_linked or max(float(ec.default_value[0]), float(ec.default_value[1]), float(ec.default_value[2])) > 1e-4:
                        emissive.append(mat.name)
                        break
    return emissive


def _ensure_world(scene: bpy.types.Scene, strength: float) -> None:
    if scene.world is not None:
        return
    world = bpy.data.worlds.new("GltfWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.85, 0.88, 0.92, 1.0)
    bg.inputs["Strength"].default_value = strength
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def main() -> int:
    args = parse_args()
    gltf_abs = os.path.abspath(args.gltf)
    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=gltf_abs)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    mesh_count, bmin, bmax = _scene_mesh_bbox(scene)
    center = 0.5 * (bmin + bmax)
    span = bmax - bmin

    cams = [o for o in scene.objects if o.type == "CAMERA"]
    if cams:
        if scene.camera is None:
            scene.camera = cams[0]
    else:
        cam_data = bpy.data.cameras.new("AutoCam")
        cam_data.lens = 30.0
        cam_data.clip_start = 0.05
        cam_data.clip_end = 200.0
        cam_obj = bpy.data.objects.new("AutoCam", cam_data)
        loc = Vector((center.x - 0.25 * span.x, center.y - 0.25 * span.y, bmin.z + 0.35 * span.z))
        tgt = Vector((center.x + 0.10 * span.x, center.y + 0.10 * span.y, bmin.z + 0.35 * span.z))
        cam_obj.location = loc
        cam_obj.rotation_euler = (tgt - loc).normalized().to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(cam_obj)
        scene.camera = cam_obj
        cams = [cam_obj]

    lights = [o for o in scene.objects if o.type == "LIGHT"]
    emissive_mats = _count_emissive_materials()
    if not lights and not emissive_mats:
        _ensure_world(scene, strength=0.4)
        sun_data = bpy.data.lights.new("AutoSun", type="SUN")
        sun_data.energy = 2.5
        sun_data.color = (1.0, 0.97, 0.93)
        sun_obj = bpy.data.objects.new("AutoSun", sun_data)
        sun_obj.location = (center.x, center.y, bmax.z + 2.0)
        sun_obj.rotation_euler = Euler((math.radians(42.0), math.radians(15.0), math.radians(35.0)), "XYZ")
        scene.collection.objects.link(sun_obj)
        lights = [sun_obj]
    else:
        _ensure_world(scene, strength=0.05)

    missing_imgs = []
    for img in bpy.data.images:
        if img.source == "FILE" and img.packed_file is None and img.filepath:
            if not os.path.exists(bpy.path.abspath(img.filepath)):
                missing_imgs.append(img.filepath)

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=out_abs)

    summary = {
        "out_blend": out_abs,
        "mesh_count": mesh_count,
        "bbox_min": [round(float(v), 3) for v in bmin],
        "bbox_max": [round(float(v), 3) for v in bmax],
        "cameras": [{"name": c.name, "loc": [round(float(v), 3) for v in c.matrix_world.translation], "lens": round(float(c.data.lens), 1)} for c in cams],
        "lights": [{"name": l.name, "type": l.data.type, "energy": round(float(l.data.energy), 2)} for l in lights],
        "emissive_materials": len(emissive_mats),
        "missing_images": len(missing_imgs),
    }
    print("[build_gltf_blend]", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
