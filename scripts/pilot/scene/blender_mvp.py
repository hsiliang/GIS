"""Build and render the first rough scene. Runs inside Blender:

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P scripts/pilot/scene/blender_mvp.py -- \
        --scene data/local/p1/scenes/mvp --out data/local/p1/renders/mvp [--stills | --shot NAME] [--samples 32]

Needs the files of export.py. --stills renders the middle frame of every shot; --shot renders all frames of one
shot as PNG and skips those that exist, so an interrupted run continues. Saves mvp.blend beside the scene.
Windows, wall and roof colours are an invented placeholder pattern, NOT what the real buildings look like.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

SUN_ELEVATION, SUN_ROTATION = math.radians(48), math.radians(125)  # a clear mid-morning; fixed for repeatability


def mesh_object(name, verts, faces, material, collection, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts).tolist(), [], np.asarray(faces).tolist())
    me.materials.append(material)
    if smooth:
        me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    return ob


def collection(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


class Nodes:
    """Short way to write shader maths."""

    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.tree = self.mat.node_tree
        self.bsdf = next(n for n in self.tree.nodes if n.type == "BSDF_PRINCIPLED")

    def node(self, kind, **props):
        n = self.tree.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(self, socket, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.tree.links.new(v, socket)
        else:
            socket.default_value = v

    def math(self, op, a, b=0.0):
        n = self.node("ShaderNodeMath", operation=op)
        self.put(n.inputs[0], a)
        self.put(n.inputs[1], b)
        return n.outputs[0]

    def between(self, v, lo, hi):
        return self.math("MULTIPLY", self.math("GREATER_THAN", v, lo), self.math("LESS_THAN", v, hi))

    def mix(self, factor, a, b):
        n = self.node("ShaderNodeMix", data_type="RGBA")
        for i, v in ((0, factor), (6, a), (7, b)):
            self.put(n.inputs[i], v)
        return n.outputs[2]

    def noise(self, scale, lo, hi, detail=4.0):
        """Grey value between lo and hi, from world position."""
        n = self.node("ShaderNodeTexNoise")
        self.put(n.inputs["Vector"], self.node("ShaderNodeNewGeometry").outputs["Position"])
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = scale, detail
        return self.math("ADD", self.math("MULTIPLY", n.outputs[0], hi - lo), lo)

    def scaled(self, colour, factor):
        n = self.node("ShaderNodeVectorMath", operation="SCALE")
        self.put(n.inputs[0], colour)
        self.put(n.inputs["Scale"], factor)
        return n.outputs[0]

    def choose(self, value, colours):
        n = self.node("ShaderNodeValToRGB")
        r = n.color_ramp
        r.interpolation = "CONSTANT"
        while len(r.elements) < len(colours):
            r.elements.new(1.0)
        for i, c in enumerate(colours):
            r.elements[i].position, r.elements[i].color = i / len(colours), (*c, 1)
        self.put(n.inputs[0], value)
        return n.outputs[0]

    def done(self, colour, rough=0.85, metal=0.0):
        self.put(self.bsdf.inputs["Base Color"], colour)
        self.put(self.bsdf.inputs["Roughness"], rough)
        self.put(self.bsdf.inputs["Metallic"], metal)
        return self.mat


def plain(name, colour, scale, spread=0.35, rough=0.9):
    m = Nodes(name)
    return m.done(m.scaled((*colour,), m.noise(scale, 1 - spread, 1 + spread)), rough)


def wall(name, colours, windows):
    m = Nodes(name)
    rnd = m.node("ShaderNodeObjectInfo").outputs["Random"]
    base = m.scaled(m.choose(rnd, colours), m.noise(0.25, 0.75, 1.2))
    uv = m.node("ShaderNodeSeparateXYZ")
    m.put(uv.inputs[0], m.node("ShaderNodeUVMap", uv_map="metres").outputs[0])
    u, v = uv.outputs[0], uv.outputs[1]
    if not windows:  # sheet metal: upright ribs
        rib = m.math("PINGPONG", u, 0.15)
        return m.done(m.scaled(base, m.math("ADD", m.math("MULTIPLY", rib, 1.6), 0.8)), 0.55, 0.2)
    storey = m.node("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="storey_m").outputs["Fac"]
    bay = m.math("DIVIDE", u, 3.1)
    row = m.math("DIVIDE", v, storey)
    bay_in, row_in = m.math("FRACT", bay), m.math("FRACT", row)
    pane = m.math("MULTIPLY", m.between(bay_in, 0.16, 0.84), m.between(row_in, 0.30, 0.80))
    upper = m.math("GREATER_THAN", row, 1.0)
    shop = m.math("MULTIPLY", m.between(bay_in, 0.06, 0.94), m.between(row, 0.0, 0.78))
    cell = m.node("ShaderNodeCombineXYZ")
    for s, x in zip(cell.inputs, (m.math("FLOOR", bay), m.math("FLOOR", row), m.math("MULTIPLY", rnd, 997.0))):
        m.put(s, x)
    each = m.node("ShaderNodeTexWhiteNoise", noise_dimensions="3D")
    m.put(each.inputs["Vector"], cell.outputs[0])
    glass = m.choose(each.outputs["Value"], [(0.035, 0.045, 0.05), (0.07, 0.09, 0.1), (0.16, 0.17, 0.17), (0.05, 0.07, 0.06)])
    front = m.choose(each.outputs["Value"], [(0.33, 0.34, 0.34), (0.1, 0.11, 0.12), (0.45, 0.44, 0.41), (0.2, 0.25, 0.28)])
    is_pane, is_shop = m.math("MULTIPLY", pane, upper), m.math("MULTIPLY", shop, m.math("SUBTRACT", 1.0, upper))
    line = m.math("GREATER_THAN", row_in, 0.96)
    colour = m.mix(m.math("MULTIPLY", line, 0.35), base, (0.12, 0.12, 0.12, 1))
    colour = m.mix(is_shop, m.mix(is_pane, colour, glass), front)
    return m.done(colour, m.math("SUBTRACT", 0.85, m.math("MULTIPLY", is_pane, 0.65)))


def roof(name, colours, rough=0.9):
    m = Nodes(name)
    c = m.choose(m.node("ShaderNodeObjectInfo").outputs["Random"], colours)
    return m.done(m.scaled(c, m.noise(0.35, 0.65, 1.3)), rough)


def materials():
    tile = [(0.56, 0.52, 0.45), (0.50, 0.50, 0.48), (0.62, 0.60, 0.56), (0.47, 0.39, 0.33), (0.55, 0.47, 0.42), (0.40, 0.41, 0.41)]
    sheet = [(0.42, 0.46, 0.48), (0.24, 0.36, 0.42), (0.55, 0.55, 0.52), (0.26, 0.38, 0.31)]
    return {
        "wall": wall("wall_tile", tile, True), "sheet": wall("wall_sheet", sheet, False),
        "roof": roof("roof_concrete", [(0.36, 0.36, 0.34), (0.30, 0.31, 0.30), (0.42, 0.40, 0.37), (0.22, 0.33, 0.27)]),
        "sheet_roof": roof("roof_sheet", [(0.45, 0.47, 0.48), (0.16, 0.28, 0.38), (0.42, 0.20, 0.16), (0.20, 0.34, 0.27)], 0.5),
        "far": plain("backdrop_wall", (0.46, 0.45, 0.43), 0.1, 0.15), "far_roof": plain("backdrop_roof", (0.34, 0.34, 0.33), 0.1, 0.2),
        "road": plain("asphalt", (0.075, 0.075, 0.078), 0.6), "ground": plain("ground", (0.20, 0.195, 0.18), 0.15),
        "beyond": plain("beyond", (0.30, 0.31, 0.30), 0.002, 0.1), "kerb": plain("kerb", (0.42, 0.42, 0.40), 1.0, 0.2), "white": plain("paint_white", (0.72, 0.72, 0.70), 2.0, 0.2, 0.7),
        "yellow": plain("paint_yellow", (0.68, 0.46, 0.06), 2.0, 0.2, 0.7), "pole": plain("pole_concrete", (0.38, 0.37, 0.35), 2.0, 0.15)}


def add_building(b, mats, where):
    ox, oy = b["rings"][0][0]
    verts, faces, uvs, slots = [], [], [], []
    for ring in b["rings"]:
        run = 0.0
        for (x, y), (p, q) in zip(ring, ring[1:] + ring[:1]):
            n, length = len(verts), math.hypot(p - x, q - y)
            verts += [(x - ox, y - oy, b["bottom"]), (p - ox, q - oy, b["bottom"]), (p - ox, q - oy, b["top"]), (x - ox, y - oy, b["top"])]
            faces.append((n, n + 1, n + 2, n + 3))
            lo, hi = b["bottom"] - b["base"], b["top"] - b["base"]
            uvs += [(run, lo), (run + length, lo), (run + length, hi), (run, hi)]
            slots.append(0)
            run += length
    for tri in b["roof"]:
        n = len(verts)
        verts += [(x - ox, y - oy, b["top"]) for x, y in tri]
        faces.append((n, n + 1, n + 2))
        uvs += [(0, 0)] * 3
        slots.append(1)
    me = bpy.data.meshes.new(b["id"])
    me.from_pydata(verts, [], faces)
    me.uv_layers.new(name="metres").data.foreach_set("uv", np.array(uvs, np.float32).ravel())
    high = b["top"] - b["base"]
    light = b["structure"] == "metal" or (b["floors"] is None and high < 6)
    for key in (("far", "far_roof") if not b["area"] else ("sheet", "sheet_roof") if light else ("wall", "roof")):
        me.materials.append(mats[key])
    me.polygons.foreach_set("material_index", slots)
    ob = bpy.data.objects.new(b["id"], me)
    ob.location = (ox, oy, 0)
    floors = b["floors"] or max(1, round(high / 3.2))
    # A wrong storey count must not stretch the windows.
    ob["storey_m"] = high / floors if 2.4 <= high / floors <= 6 else high / max(1, round(high / 3.2))
    ob["class"], ob["building_id"], ob["height_from"] = "building", b["id"], b["height_from"] or ""
    ob["height_confidence"] = b["height_confidence"] or ""
    where.objects.link(ob)


def sky(scene):
    w = bpy.data.worlds.new("sky")
    w.use_nodes = True
    scene.world = w
    t = w.node_tree.nodes.new("ShaderNodeTexSky")
    t.sky_type, t.sun_disc = "MULTIPLE_SCATTERING", False  # the sun is a lamp: sharper shadows in EEVEE
    t.sun_elevation, t.sun_rotation = SUN_ELEVATION, SUN_ROTATION
    back = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    back.inputs["Strength"].default_value = 0.075
    soft = w.node_tree.nodes.new("ShaderNodeHueSaturation")  # light bounced between houses is less blue than the sky
    soft.inputs["Saturation"].default_value = 0.6
    w.node_tree.links.new(t.outputs[0], soft.inputs["Color"])
    w.node_tree.links.new(soft.outputs[0], back.inputs["Color"])
    lamp = bpy.data.lights.new("sun", "SUN")
    lamp.energy, lamp.angle, lamp.color = 4.2, math.radians(0.55), (1.0, 0.93, 0.82)
    ob = bpy.data.objects.new("sun", lamp)
    away = Vector((math.sin(SUN_ROTATION) * math.cos(SUN_ELEVATION), math.cos(SUN_ROTATION) * math.cos(SUN_ELEVATION), math.sin(SUN_ELEVATION)))
    ob.rotation_euler = away.to_track_quat("Z", "Y").to_euler()
    scene.collection.objects.link(ob)


def build(folder):
    data, arr = json.loads((folder / "scene.json").read_text()), np.load(folder / "scene.npz")
    scene = bpy.context.scene
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    mats = materials()
    base, near, far, poles = (collection(n) for n in ("ground", "buildings", "backdrop", "poles"))
    for name, mat, smooth in (("ground", "ground", True), ("road", "road", True), ("kerb", "kerb", False),
                              ("paint_white", "white", True), ("paint_yellow", "yellow", True)):
        ob = mesh_object(name, arr[f"{name}_v"], arr[f"{name}_f"], mats[mat], base, smooth)
        ob["class"] = name
    low, ring = float(arr["ground_v"][:, 2].min()) - 1.0, [(math.cos(a), math.sin(a)) for a in (2 * math.pi * i / 64 for i in range(64))]
    mid = (arr["ground_v"][:, :2].min(0) + arr["ground_v"][:, :2].max(0)) / 2
    ob = mesh_object("beyond", [(mid[0] + 20000 * x, mid[1] + 20000 * y, low) for x, y in ring], [tuple(range(64))], mats["beyond"], base)
    ob["class"] = "beyond"  # no data out there: a plain disc up to the horizon
    for b in data["buildings"]:
        add_building(b, mats, near if b["area"] else far)
    h, r = data["pole"]["height"], data["pole"]["radius"]
    ring = [(math.cos(a), math.sin(a)) for a in (2 * math.pi * i / 10 for i in range(10))]
    v = [(r * x, r * y, -0.3) for x, y in ring] + [(0.65 * r * x, 0.65 * r * y, h) for x, y in ring]
    f = [(i, (i + 1) % 10, 10 + (i + 1) % 10, 10 + i) for i in range(10)] + [tuple(range(10, 20))]
    me = bpy.data.meshes.new("pole")
    me.from_pydata(v, [], f)
    me.materials.append(mats["pole"])
    for pid, x, y, z in data["poles"]:
        ob = bpy.data.objects.new(pid, me)
        ob.location, ob["class"], ob["height_assumed"] = (x, y, z), "pole", True
        poles.objects.link(ob)
    sky(scene)
    return data


def camera(shot, fps):
    cam = bpy.data.cameras.new(shot["name"])
    cam.lens, cam.clip_start, cam.clip_end = shot["lens_mm"], 0.3, 25000
    ob = bpy.data.objects.new("cam_" + shot["name"], cam)
    bpy.context.scene.collection.objects.link(ob)
    ob.rotation_mode, last = "QUATERNION", None
    for i, k in enumerate(shot["keys"], 1):
        at = Vector(k["at"])
        q = (Vector(k["look"]) - at).to_track_quat("-Z", "Y")
        if last and q.dot(last) < 0:
            q.negate()
        ob.location, ob.rotation_quaternion, last = at, q, q
        ob.keyframe_insert("location", frame=i)
        ob.keyframe_insert("rotation_quaternion", frame=i)
    return ob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--shot")
    ap.add_argument("--samples", type=int, default=32)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    folder, out = Path(args.scene).resolve(), Path(args.out).resolve()
    data = build(folder)
    s = bpy.context.scene
    s.render.engine, s.eevee.taa_render_samples = "BLENDER_EEVEE", args.samples
    s.eevee.use_raytracing = True
    s.render.resolution_x, s.render.resolution_y, s.render.fps = 1920, 1080, data["fps"]
    s.render.image_settings.file_format = "PNG"
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.view_settings.exposure = -0.25
    cams = {shot["name"]: (camera(shot, data["fps"]), len(shot["keys"])) for shot in data["shots"]}
    first = next(iter(cams.values()))
    s.camera, s.frame_end = first
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "mvp.blend"))
    for name, (cam, count) in cams.items():
        if args.shot and name != args.shot:
            continue
        s.camera = cam
        frames = [count // 2] if args.stills else range(1, count + 1) if args.shot else []
        for n in frames:
            file = out / (f"still_{name}.png" if args.stills else f"{name}/{n:04d}.png")
            if file.exists() and not args.stills:
                continue
            s.frame_set(n)
            part = file.with_name("part_" + file.name)
            s.render.filepath = str(part)
            bpy.ops.render.render(write_still=True)
            part.replace(file)  # a frame that exists is complete


main()
