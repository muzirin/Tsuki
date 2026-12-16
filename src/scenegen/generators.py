import bpy
import math
import random

MATS = {
    "wall": [(0.88, 0.87, 0.85), (0.82, 0.80, 0.76), (0.75, 0.74, 0.72),
             (0.90, 0.60, 0.58), (0.55, 0.70, 0.58), (0.60, 0.70, 0.85),
             (0.85, 0.75, 0.55), (0.70, 0.60, 0.80)],
    "floor": [(0.45, 0.32, 0.22), (0.70, 0.68, 0.64), (0.55, 0.55, 0.57),
              (0.30, 0.30, 0.32), (0.75, 0.70, 0.60)],
    "obj": [(0.85, 0.25, 0.22), (0.20, 0.45, 0.85), (0.90, 0.75, 0.25),
            (0.25, 0.70, 0.45), (0.80, 0.80, 0.82), (0.60, 0.30, 0.65),
            (0.15, 0.65, 0.70), (0.90, 0.50, 0.20)],
}


def _pick(rng, table):
    return rng.choice(table)


def set_input(node, names, value):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return True
    return False


def make_material(name, color, rough=0.5, metal=0.0, transmission=0.0, ior=1.45,
                  emission=None, emission_strength=0.0, texture=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    set_input(b, ["Base Color"], (*color, 1.0))
    set_input(b, ["Roughness"], rough)
    set_input(b, ["Metallic"], metal)
    set_input(b, ["Transmission Weight", "Transmission"], transmission)
    set_input(b, ["IOR"], ior)
    set_input(b, ["Specular IOR Level", "Specular"], 0.5)
    if emission is not None:
        set_input(b, ["Emission Color", "Emission"], (*emission, 1.0))
        set_input(b, ["Emission Strength"], emission_strength)
    if texture:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = rng_scale_hint(color)
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        c2 = tuple(min(1.0, c * 1.35 + 0.05) for c in color)
        c0 = tuple(c * 0.65 for c in color)
        ramp.color_ramp.elements[0].color = (*c0, 1.0)
        ramp.color_ramp.elements[1].color = (*c2, 1.0)
        nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return mat


def rng_scale_hint(color):
    return 4.0 + 8.0 * (sum(color) / 3.0)


def slab_with_holes(name, ou, ov, thick, center, orient, mat, holes=()):
    rects = _decompose(ou, ov, list(holes))
    for i, (u0, u1, v0, v1) in enumerate(rects):
        su, sv = u1 - u0, v1 - v0
        if su < 1e-4 or sv < 1e-4:
            continue
        um, vm = (u0 + u1) / 2 - ou / 2, (v0 + v1) / 2 - ov / 2
        if orient == "XY":
            loc = (center[0] + um, center[1] + vm, center[2])
            scale = (su, sv, thick)
        elif orient == "XZ":
            loc = (center[0] + um, center[1], center[2] + vm)
            scale = (su, thick, sv)
        else:
            loc = (center[0], center[1] + um, center[2] + vm)
            scale = (thick, su, sv)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        o = bpy.context.active_object
        o.name = f"{name}_{i}"
        o.scale = scale
        o.data.materials.append(mat)


def _decompose(U, V, holes):
    us = sorted({0.0, U} | {h[0] for h in holes} | {h[1] for h in holes})
    rects = []
    for i in range(len(us) - 1):
        u0, u1 = us[i], us[i + 1]
        if u1 - u0 < 1e-6:
            continue
        um = (u0 + u1) / 2
        ivs = sorted([(h[2], h[3]) for h in holes if h[0] < um < h[1]], key=lambda x: x[0])
        v = 0.0
        for a, b in ivs:
            a, b = max(0.0, a), min(V, b)
            if a > v:
                rects.append((u0, u1, v, a))
            v = max(v, b)
        if v < V - 1e-6:
            rects.append((u0, u1, v, V))
    return rects


def prim(kind, loc, rot=(0, 0, 0), scale=(1, 1, 1), mat=None, smooth=False):
    if kind == "cube":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    elif kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, segments=32, ring_count=16,
                                             location=loc, rotation=rot)
    elif kind == "cyl":
        bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=1.0, vertices=32,
                                            location=loc, rotation=rot)
    elif kind == "cone":
        bpy.ops.mesh.primitive_cone_add(radius1=0.5, depth=1.0, vertices=32,
                                        location=loc, rotation=rot)
    elif kind == "torus":
        bpy.ops.mesh.primitive_torus_add(major_radius=0.5, minor_radius=0.16,
                                         location=loc, rotation=rot)
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.scale = scale
    if smooth:
        bpy.ops.object.shade_smooth()
    if mat is not None:
        o.data.materials.append(mat)
    return o


def room_shell(rng, W, D, H, mats, windows=None, doors=None, sky_hole=None):
    t = 0.15
    holes_f = []
    holes_c = []
    holes_w1 = list(doors or [])
    holes_w2 = list(doors or [])
    holes_back = list(windows or [])
    if sky_hole:
        holes_c.extend(sky_hole)
    slab_with_holes("floor", W, D, t, (0, 0, -t / 2), "XY", mats["floor"], holes_f)
    slab_with_holes("ceil", W, D, t, (0, 0, H + t / 2), "XY", mats["ceil"], holes_c)
    slab_with_holes("wall_w", D, H, t, (-W / 2, 0, H / 2), "YZ", mats["wall"], holes_w1)
    slab_with_holes("wall_e", D, H, t, (W / 2, 0, H / 2), "YZ", mats["wall"], holes_w2)
    slab_with_holes("wall_n", W, H, t, (0, D / 2, H / 2), "XZ", mats["wall"], holes_back)
    slab_with_holes("wall_s", W, H, t, (0, -D / 2, H / 2), "XZ", mats["wall"], [])


def scatter_objects(rng, W, D, H, objs, count):
    kinds = ["cube", "sphere", "cyl", "cone", "torus"]
    placed = []
    for i in range(count):
        k = rng.choice(kinds)
        sx = rng.uniform(0.5, 1.4)
        sy = rng.uniform(0.5, 1.4)
        sz = rng.uniform(0.5, 1.6)
        x = rng.uniform(-W / 2 + 1.2, W / 2 - 1.2)
        y = rng.uniform(-D / 2 + 1.2, D / 2 - 1.2)
        h = sz if k in ("cube", "cyl", "cone") else sz
        loc = (x, y, h / 2)
        rot = (0, 0, rng.uniform(0, math.pi))
        o = prim(k, loc, rot, (sx, sy, sz), objs[i % len(objs)],
                 smooth=(k in ("sphere", "cyl", "torus")))
        placed.append(o)
    return placed


def add_light(rig, rng, W, D, H, lights):
    if rig in (0, 3):
        bpy.ops.object.light_add(type="SUN",
                                 location=(0, 0, H + 0.5),
                                 rotation=(rng.uniform(0.5, 1.0), 0,
                                           rng.uniform(0, 6.28)))
        sun = bpy.context.active_object
        sun.data.energy = rng.uniform(1.0, 4.0)
        sun.data.angle = math.radians(0.53)
        lights.append(sun)
    if rig in (1, 3) or rng.random() < 0.6:
        bpy.ops.object.light_add(type="AREA", location=(rng.uniform(-1, 1), rng.uniform(-1, 1), H - 0.05))
        a = bpy.context.active_object
        a.data.shape = "RECTANGLE"
        a.data.size = rng.uniform(1.2, 2.4)
        a.data.size_y = rng.uniform(0.6, 1.6)
        a.data.energy = rng.uniform(80, 320)
        a.data.color = (1.0, rng.uniform(0.85, 1.0), rng.uniform(0.8, 1.0))
        lights.append(a)
    n = {0: 0, 1: 1, 2: 3, 3: 1}[rig]
    for _ in range(n):
        bpy.ops.object.light_add(type="POINT",
                                 location=(rng.uniform(-W / 2 + 1, W / 2 - 1),
                                           rng.uniform(-D / 2 + 1, D / 2 - 1),
                                           rng.uniform(1.0, H - 0.5)))
        p = bpy.context.active_object
        p.data.energy = rng.uniform(20, 140)
        p.data.color = (rng.uniform(0.3, 1.0), rng.uniform(0.3, 1.0), rng.uniform(0.4, 1.0))
        p.data.shadow_soft_size = rng.uniform(0.05, 0.4)
        lights.append(p)


def set_world(rng, rig, strength_mult=1.0):
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
    if rig in (0, 3):
        try:
            sky = nt.nodes.new("ShaderNodeTexSky")
            try:
                sky.sky_type = "NISHITA"
            except Exception:
                pass
            set_input(sky, ["Sun Elevation"], rng.uniform(0.15, 1.2))
            set_input(sky, ["Sun Rotation"], rng.uniform(0, 6.28))
            set_input(sky, ["Sun Intensity"], rng.uniform(0.6, 1.2))
            set_input(bg, ["Strength"], rng.uniform(0.15, 0.5) * strength_mult)
            nt.links.new(sky.outputs[0], bg.inputs["Color"])
            return "sky"
        except Exception:
            pass
        set_input(bg, ["Color"], (0.35, 0.55, 0.95, 1.0))
        set_input(bg, ["Strength"], 0.8 * strength_mult)
        return "sky_fallback"
    if rig == 2:
        set_input(bg, ["Color"], (rng.uniform(0.01, 0.05),
                                  rng.uniform(0.01, 0.05),
                                  rng.uniform(0.02, 0.08), 1.0))
        set_input(bg, ["Strength"], 1.0)
        return "dark"
    set_input(bg, ["Color"], (0.08, 0.09, 0.11, 1.0))
    set_input(bg, ["Strength"], 1.0)
    return "dim"


def emissive_panels(rng, W, D, H, mats, count):
    panels = []
    for i in range(count):
        col = (rng.uniform(0.7, 1.0), rng.uniform(0.5, 1.0), rng.uniform(0.4, 1.0))
        m = make_material(f"emis_{i}", col, rough=0.5, emission=col,
                          emission_strength=rng.uniform(4, 30))
        side = rng.choice(["n", "e", "w", "s", "ceil"])
        if side == "ceil":
            loc = (rng.uniform(-W / 3, W / 3), rng.uniform(-D / 3, D / 3), H - 0.03)
            scale = (rng.uniform(0.5, 1.5), rng.uniform(0.3, 0.9), 0.04)
        else:
            z = rng.uniform(0.8, H - 0.6)
            if side == "n":
                loc = (rng.uniform(-W / 3, W / 3), D / 2 - 0.12, z)
                scale = (rng.uniform(0.6, 1.8), 0.05, rng.uniform(0.3, 1.0))
            elif side == "s":
                loc = (rng.uniform(-W / 3, W / 3), -D / 2 + 0.12, z)
                scale = (rng.uniform(0.6, 1.8), 0.05, rng.uniform(0.3, 1.0))
            elif side == "e":
                loc = (W / 2 - 0.12, rng.uniform(-D / 3, D / 3), z)
                scale = (0.05, rng.uniform(0.6, 1.8), rng.uniform(0.3, 1.0))
            else:
                loc = (-W / 2 + 0.12, rng.uniform(-D / 3, D / 3), z)
                scale = (0.05, rng.uniform(0.6, 1.8), rng.uniform(0.3, 1.0))
        o = prim("cube", loc, (0, 0, 0), scale, m)
        panels.append(o)
    return panels


def _room_mats(rng):
    return {
        "floor": make_material("floor", _pick(rng, MATS["floor"]),
                               rough=rng.uniform(0.25, 0.7), texture=rng.random() < 0.4),
        "wall": make_material("wall", _pick(rng, MATS["wall"]),
                              rough=rng.uniform(0.6, 0.95), texture=rng.random() < 0.3),
        "ceil": make_material("ceil", (0.9, 0.9, 0.9), rough=0.9),
    }


def _object_mats(rng):
    mats = []
    for i in range(4):
        kind = rng.choice(["matte", "matte", "metal", "glossy", "glass", "accent"])
        col = _pick(rng, MATS["obj"])
        if kind == "metal":
            mats.append(make_material(f"metal_{i}", (0.9, 0.75, 0.4) if rng.random() < 0.5
                                      else (0.85, 0.86, 0.9),
                                      rough=rng.uniform(0.02, 0.3), metal=1.0))
        elif kind == "glossy":
            mats.append(make_material(f"gloss_{i}", col, rough=rng.uniform(0.05, 0.25)))
        elif kind == "glass":
            mats.append(make_material(f"glass_{i}", (0.95, 0.98, 1.0),
                                      rough=rng.uniform(0.0, 0.08), transmission=1.0, ior=1.45))
        elif kind == "accent":
            mats.append(make_material(f"accent_{i}", col, rough=rng.uniform(0.4, 0.9)))
        else:
            mats.append(make_material(f"matte_{i}", col, rough=rng.uniform(0.6, 1.0),
                                      texture=rng.random() < 0.3))
    return mats


def gen_cornell(rng, W, D, H, objs):
    mats = _room_mats(rng)
    mats["wall_w"] = make_material("wall_left", (0.80, 0.08, 0.07), rough=0.85)
    mats["wall_e"] = make_material("wall_right", (0.07, 0.60, 0.12), rough=0.85)
    t = 0.15
    slab_with_holes("floor", W, D, t, (0, 0, -t / 2), "XY", mats["floor"])
    slab_with_holes("ceil", W, D, t, (0, 0, H + t / 2), "XY", mats["ceil"])
    slab_with_holes("wall_w", D, H, t, (-W / 2, 0, H / 2), "YZ", mats["wall_w"])
    slab_with_holes("wall_e", D, H, t, (W / 2, 0, H / 2), "YZ", mats["wall_e"])
    slab_with_holes("wall_n", W, H, t, (0, D / 2, H / 2), "XZ", mats["wall"])
    slab_with_holes("wall_s", W, H, t, (0, -D / 2, H / 2), "XZ", mats["wall"])
    return {"windows": [], "doors": []}


def gen_room(rng, W, D, H, objs):
    win = [(W * 0.2, W * 0.8, 0.9, H * 0.75)]
    door = [(D / 2 - 1.0, D / 2 + 1.0, 0.0, 2.1)]
    room_shell(rng, W, D, H, _room_mats(rng), windows=win, doors=door)
    return {"windows": win, "doors": door}


def gen_corridor(rng, W, D, H, objs):
    door = [(D * 0.5 - 1.0, D * 0.5 + 1.0, 0.0, 2.2)]
    room_shell(rng, W, D, H, _room_mats(rng), doors=door)
    return {"windows": [], "doors": door}


def gen_hall(rng, W, D, H, objs):
    sky_hole = [(W * 0.4, W * 0.6, D * 0.4, D * 0.6)]
    room_shell(rng, W, D, H, _room_mats(rng), sky_hole=sky_hole)
    colmat = make_material("column", (0.8, 0.78, 0.74), rough=0.7)
    for i in range(4):
        x = -W / 2 + 1.5 + (i % 2) * (W - 3.0)
        y = -D / 2 + 1.5 + (i // 2) * (D - 3.0)
        prim("cyl", (x, y, H / 2), (0, 0, 0), (0.7, 0.7, H), colmat, smooth=True)
    return {"windows": [], "doors": []}


def gen_studio(rng, W, D, H, objs):
    mats = _room_mats(rng)
    mats["wall"] = make_material("cyc", (0.92, 0.92, 0.92), rough=0.95)
    t = 0.15
    slab_with_holes("floor", W, D, t, (0, 0, -t / 2), "XY", mats["floor"])
    slab_with_holes("ceil", W, D, t, (0, 0, H + t / 2), "XY", mats["ceil"])
    slab_with_holes("wall_n", W, H, t, (0, D / 2, H / 2), "XZ", mats["wall"])
    slab_with_holes("wall_e", D, H, t, (W / 2, 0, H / 2), "YZ", mats["wall"])
    slab_with_holes("wall_w", D, H, t, (-W / 2, 0, H / 2), "YZ", mats["wall"])
    slab_with_holes("wall_s", W, H, t, (0, -D / 2, H / 2), "XZ", mats["wall"])
    return {"windows": [], "doors": []}


GENERATORS = {
    "cornell": (gen_cornell, (6.0, 6.0, 3.6), 3),
    "room": (gen_room, (9.0, 7.0, 3.2), 6),
    "corridor": (gen_corridor, (4.5, 14.0, 3.0), 5),
    "hall": (gen_hall, (12.0, 9.0, 6.5), 6),
    "studio": (gen_studio, (8.0, 8.0, 4.5), 5),
}


def build_scene(name, seed, rig):
    rng = random.Random(seed)
    fn, (W, D, H), nobj = GENERATORS[name]
    info = fn(rng, W, D, H, None)
    objs = _object_mats(rng)
    scatter_objects(rng, W, D, H, objs, nobj)
    emissive_panels(rng, W, D, H, objs, rng.randint(1, 3))
    lights = []
    add_light(rig, rng, W, D, H, lights)
    world_kind = set_world(rng, rig)
    anchors = []
    for cx in (-W / 2 + 1.0, 0.0, W / 2 - 1.0):
        for cy in (-D / 2 + 1.0, 0.0, D / 2 - 1.0):
            anchors.append((cx, 1.55, cy))
    targets = [(0.0, rng.uniform(0.6, H * 0.6), 0.0)]
    return {
        "bounds": {"W": W, "D": D, "H": H},
        "anchors": anchors,
        "targets": targets,
        "world": world_kind,
        "lights": [l.name for l in lights],
        "extra": info,
    }
