"""Assemble Full-PBR Blender 5.2.2 LTS Scenes for Official Intel Graphics Research Assets.

Builds:
  1. `intel_sponza_full.blend`: Base Sponza + Curtains + Ivy + Cypress Trees + Animated Knight
     + Fortress-Kastel 4K HDRI/Sky + warm sunlight & arcade sconce point lights.
  2. `jungle_ruins_full.blend`: Official full-texture + full-vegetation Jungle Ruins scene
     with render visibility ensured for all scatter/foliage collections.

Usage:
  blender -b -P src/render/build_intel_pbr_scenes.py -- --root assets/intel_pbr --only sponza
  blender -b -P src/render/build_intel_pbr_scenes.py -- --root assets/intel_pbr --only jungle
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys

import bpy
from mathutils import Euler, Vector


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="assets/intel_pbr")
    p.add_argument("--only", default="all", choices=["all", "sponza", "jungle"])
    return p.parse_args(argv)


def _check_missing_images() -> list[str]:
    missing = []
    for img in bpy.data.images:
        if img.source == "FILE" and not img.packed_file:
            fp = bpy.path.abspath(img.filepath)
            if not os.path.exists(fp):
                missing.append(img.filepath)
    return missing


def build_intel_sponza(root_abs: str) -> str:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sp_root = os.path.join(root_abs, "intel_sponza")

    for rel in (
        "main_sponza/NewSponza_Main_glTF_003.gltf",
        "pkg_a_curtains/NewSponza_Curtains_glTF.gltf",
        "pkg_b_ivy/NewSponza_IvyGrowth_glTF.gltf",
        "pkg_c_trees/NewSponza_CypressTree_glTF.gltf",
    ):
        fpath = os.path.join(sp_root, rel)
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Missing Sponza glTF component: {fpath}")
        bpy.ops.import_scene.gltf(filepath=fpath)

    # Import animated knight USD and position cleanly in courtyard aisle beside cypress tree
    knight_usd = os.path.join(sp_root, "pkg_e_knight_anim", "knight_USD_PREVIEW_SURFACE_ANIM_002_1.usd")
    if not os.path.exists(knight_usd):
        raise FileNotFoundError(f"Missing Knight USD: {knight_usd}")

    before = set(bpy.data.objects)
    bpy.ops.wm.usd_import(filepath=knight_usd)
    added = [o for o in bpy.data.objects if o not in before]
    knight_roots = [o for o in added if o.parent is None]
    k_empty = bpy.data.objects.new("KnightRoot", None)
    bpy.context.scene.collection.objects.link(k_empty)
    for obj in knight_roots:
        obj.parent = k_empty
    # Keep USD Y-up->Z-up axis rotation intact on child roots; place standing upright at (-4.6, -0.35, 0.0) facing SW toward camera
    k_empty.location = Vector((-4.6, -0.35, 0.0))
    k_empty.rotation_euler = Euler((0.0, 0.0, math.radians(-135.0)), "XYZ")

    # Configure physically balanced daylight + HDRI sky + subtle warm arcade sconces
    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("IntelSponzaWorld")
    world = scene.world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputWorld")
    bg_n = nt.nodes.new("ShaderNodeBackground")
    bg_n.inputs["Strength"].default_value = 3.0
    hdri_path = os.path.join(sp_root, "pkg_b_ivy", "textures", "Fortress-Ka\u0161tel-4K.hdr")
    if os.path.exists(hdri_path):
        env_n = nt.nodes.new("ShaderNodeTexEnvironment")
        env_n.image = bpy.data.images.load(hdri_path, check_existing=True)
        nt.links.new(env_n.outputs["Color"], bg_n.inputs["Color"])
    else:
        sky_n = nt.nodes.new("ShaderNodeTexSky")
        sky_n.sky_type = "NISHITA"
        sky_n.sun_elevation = math.radians(52.0)
        sky_n.sun_rotation = math.radians(35.0)
        nt.links.new(sky_n.outputs["Color"], bg_n.inputs["Color"])
    nt.links.new(bg_n.outputs["Background"], out_n.inputs["Surface"])

    # Enable imported SUN and warm arcade lights (glTF defaults imported energies to 0.0)
    has_sun = False
    for obj in scene.objects:
        if obj.type != "LIGHT":
            continue
        if obj.data.type == "SUN":
            obj.data.energy = 14.0
            obj.data.color = (1.0, 0.96, 0.88)
            obj.data.angle = math.radians(2.0)
            obj.rotation_euler = Euler((0.46, 0.16, 0.78), "XYZ")
            has_sun = True
        elif obj.data.type == "POINT":
            lname = obj.name.lower()
            if "hdri" in lname or "sky" in lname:
                obj.data.energy = 0.0
            else:
                obj.data.energy = 90.0
                obj.data.color = (1.0, 0.72, 0.42)
                obj.data.shadow_soft_size = 0.18

    if not has_sun:
        sdata = bpy.data.lights.new("IntelSponzaSun", type="SUN")
        sdata.energy = 14.0
        sdata.color = (1.0, 0.96, 0.88)
        sdata.angle = math.radians(2.0)
        sobj = bpy.data.objects.new("IntelSponzaSun", sdata)
        scene.collection.objects.link(sobj)
        sobj.rotation_euler = Euler((0.46, 0.16, 0.78), "XYZ")

    missing = _check_missing_images()
    print(f"[build_intel_sponza] total_objs={len(scene.objects)} total_imgs={len(bpy.data.images)} missing={len(missing)}")
    if missing:
        print("  missing sample:", missing[:10])

    out_blend = os.path.join(root_abs, "intel_sponza_full.blend")
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    print(f"[PASS] Saved {out_blend}")
    return out_blend


def build_jungle_ruins(root_abs: str) -> str:
    jr_root = os.path.join(root_abs, "jungle_ruins")
    blends = sorted(glob.glob(os.path.join(jr_root, "**", "*.blend"), recursive=True))
    usds = sorted(
        glob.glob(os.path.join(jr_root, "**", "*.usd*"), recursive=True),
        key=lambda p: os.path.getsize(p),
        reverse=True,
    )
    print(f"[build_jungle_ruins] discovered blends={blends} usds={usds[:5]}")

    if blends:
        # Pick largest / main .blend
        main_blend = max(blends, key=lambda p: os.path.getsize(p))
        print(f"[build_jungle_ruins] Opening native .blend: {main_blend}")
        bpy.ops.wm.open_mainfile(filepath=main_blend)
    elif usds:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        main_usd = usds[0]
        print(f"[build_jungle_ruins] Importing USD: {main_usd}")
        bpy.ops.wm.usd_import(filepath=main_usd)
    else:
        raise FileNotFoundError(f"No .blend or .usd scene found under {jr_root}")

    scene = bpy.context.scene
    # Ensure all objects/collections (including foliage/scatter) are renderable
    for col in bpy.data.collections:
        col.hide_render = False
    for obj in scene.objects:
        if obj.type in ("MESH", "CURVE", "SURFACE", "META", "FONT", "LIGHT"):
            if "proxy" not in obj.name.lower() and "collider" not in obj.name.lower():
                obj.hide_render = False

    # Re-resolve any missing image filepaths cleanly under jr_root
    if _check_missing_images():
        try:
            bpy.ops.file.find_missing_files(directory=jr_root)
        except Exception as exc:
            print(f"[build_jungle_ruins] find_missing_files warning: {exc}")

    missing = _check_missing_images()
    lights = [(o.name, o.data.type, round(o.data.energy, 2)) for o in scene.objects if o.type == "LIGHT"]
    cams = [o.name for o in scene.objects if o.type == "CAMERA"]
    print(f"[build_jungle_ruins] total_objs={len(scene.objects)} cams={cams} lights={lights[:10]} imgs={len(bpy.data.images)} missing={len(missing)}")
    if missing:
        print("  missing sample:", missing[:10])

    out_blend = os.path.join(root_abs, "jungle_ruins_full.blend")
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    print(f"[PASS] Saved {out_blend}")
    return out_blend


def main():
    args = parse_args()
    root_abs = os.path.abspath(args.root)
    if args.only in ("all", "sponza"):
        build_intel_sponza(root_abs)
    if args.only in ("all", "jungle"):
        build_jungle_ruins(root_abs)


if __name__ == "__main__":
    main()
