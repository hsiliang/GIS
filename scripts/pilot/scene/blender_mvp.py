"""Build and render the first rough scene. Runs inside Blender:

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P scripts/pilot/scene/blender_mvp.py -- \
        --scene data/local/p1/scenes/mvp --out data/local/p1/renders/mvp [--stills | --shot NAME] [--samples 32]

Needs the files of export.py. --stills renders the middle frame of every shot; --shot renders all frames of one
shot as PNG and skips those that exist, so an interrupted run continues. Saves mvp.blend beside the scene.
Roof colours come from the orthophoto, wall colours partly from the walk video. Where each window, shop, sign and air
conditioner hangs is invented (facade.py); the backdrop outside the area only has a painted window pattern.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_fronts  # noqa: E402
import blender_furniture  # noqa: E402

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


def pavers(name):
    """Grey slabs of 30 x 60 cm with dark joints, as the walk video shows; laid along the map axes."""
    m = Nodes(name)
    n = m.node("ShaderNodeTexBrick")
    m.put(n.inputs["Vector"], m.node("ShaderNodeNewGeometry").outputs["Position"])
    for k, v in {"Color1": (0.30, 0.305, 0.31, 1), "Color2": (0.245, 0.25, 0.255, 1), "Mortar": (0.13, 0.13, 0.13, 1),
                 "Scale": 1.0, "Mortar Size": 0.006, "Brick Width": 0.6, "Row Height": 0.3}.items():
        n.inputs[k].default_value = v
    return m.done(m.scaled(n.outputs["Color"], m.noise(0.6, 0.85, 1.15)))


TILE = [(0.56, 0.52, 0.45), (0.50, 0.50, 0.48), (0.62, 0.60, 0.56), (0.47, 0.39, 0.33), (0.55, 0.47, 0.42), (0.40, 0.41, 0.41)]


def wall(name, windows):
    """Tiled wall in one of six invented colours per building, with or without an invented window grid."""
    m = Nodes(name)
    rnd = m.node("ShaderNodeObjectInfo").outputs["Random"]
    base = m.scaled(m.choose(rnd, TILE), m.noise(0.25, 0.75, 1.2))
    if not windows:
        return m.done(base)
    uv = m.node("ShaderNodeSeparateXYZ")
    m.put(uv.inputs[0], m.node("ShaderNodeUVMap", uv_map="metres").outputs[0])
    u, v = uv.outputs[0], uv.outputs[1]
    storey = m.node("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="storey_m").outputs["Fac"]
    bay = m.math("DIVIDE", u, 3.1)
    row = m.math("DIVIDE", v, storey)
    bay_in, row_in = m.math("FRACT", bay), m.math("FRACT", row)
    pane = m.math("MULTIPLY", m.between(bay_in, 0.16, 0.84), m.between(row_in, 0.30, 0.80))
    frame = m.math("MULTIPLY", m.between(bay_in, 0.14, 0.86), m.between(row_in, 0.27, 0.83))
    middle = m.between(bay_in, 0.49, 0.51)
    upper = m.math("GREATER_THAN", row, 1.0)
    shop = m.math("MULTIPLY", m.between(bay_in, 0.06, 0.94), m.between(row, 0.0, 0.78))
    cell = m.node("ShaderNodeCombineXYZ")
    for s, x in zip(cell.inputs, (m.math("FLOOR", bay), m.math("FLOOR", row), m.math("MULTIPLY", rnd, 997.0))):
        m.put(s, x)
    each = m.node("ShaderNodeTexWhiteNoise", noise_dimensions="3D")
    m.put(each.inputs["Vector"], cell.outputs[0])
    glass = m.choose(each.outputs["Value"], [(0.035, 0.045, 0.05), (0.07, 0.09, 0.1), (0.16, 0.17, 0.17), (0.05, 0.07, 0.06)])
    front = m.choose(each.outputs["Value"], [(0.33, 0.34, 0.34), (0.1, 0.11, 0.12), (0.45, 0.44, 0.41), (0.2, 0.25, 0.28)])
    slat = m.math("ADD", 0.8, m.math("MULTIPLY", m.math("PINGPONG", v, 0.06), 5.0))
    is_pane = m.math("MULTIPLY", m.math("MULTIPLY", pane, upper), m.math("SUBTRACT", 1.0, middle))
    is_shop = m.math("MULTIPLY", shop, m.math("SUBTRACT", 1.0, upper))
    line = m.math("GREATER_THAN", row_in, 0.96)
    colour = m.mix(m.math("MULTIPLY", line, 0.35), base, (0.12, 0.12, 0.12, 1))
    colour = m.mix(m.math("MULTIPLY", frame, upper), colour, (0.30, 0.31, 0.31, 1))
    colour = m.mix(is_shop, m.mix(is_pane, colour, glass), m.scaled(front, slat))
    return m.done(colour, m.math("SUBTRACT", 0.85, m.math("MULTIPLY", is_pane, 0.65)))


def own_wall(name):
    """Wall in the colour of its building, with slab lines and the dark streaks that rain leaves."""
    m = Nodes(name)
    own = m.node("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="wall_rgb").outputs["Color"]
    uv = m.node("ShaderNodeSeparateXYZ")
    m.put(uv.inputs[0], m.node("ShaderNodeUVMap", uv_map="metres").outputs[0])
    u, v = uv.outputs[0], uv.outputs[1]
    storey = m.node("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="storey_m").outputs["Fac"]
    seed = m.math("MULTIPLY", m.node("ShaderNodeObjectInfo").outputs["Random"], 500.0)
    place = m.node("ShaderNodeCombineXYZ")
    for s, x in zip(place.inputs, (m.math("MULTIPLY", u, 1.1), m.math("MULTIPLY", v, 0.16), seed)):
        m.put(s, x)
    streak = m.node("ShaderNodeTexNoise")
    m.put(streak.inputs["Vector"], place.outputs[0])
    streak.inputs["Detail"].default_value = 5.0
    dirt = m.math("SUBTRACT", 1.12, m.math("MULTIPLY", m.math("MAXIMUM", m.math("SUBTRACT", streak.outputs[0], 0.5), 0.0), 1.1))
    tile = m.math("MULTIPLY", m.math("LESS_THAN", m.math("PINGPONG", v, 0.03), 0.0022), 0.10)
    slab = m.math("MULTIPLY", m.math("GREATER_THAN", m.math("FRACT", m.math("DIVIDE", v, storey)), 0.965), 0.15)
    shade = m.math("MULTIPLY", m.math("MULTIPLY", dirt, m.math("SUBTRACT", 1.0, slab)), m.math("SUBTRACT", 1.0, tile))
    return m.done(m.scaled(own, m.math("MULTIPLY", shade, m.noise(0.4, 0.86, 1.1))), 0.8)


def coloured(name, rough, metal=0.0, lines=None, holes=False):
    """Things on walls: the colour comes with the mesh. lines: period of sideways ribs; holes: a lattice of bars."""
    m = Nodes(name)
    c = m.scaled(m.node("ShaderNodeVertexColor", layer_name="tint").outputs[0], m.noise(1.2, 0.85, 1.1))
    uv = m.node("ShaderNodeSeparateXYZ")
    m.put(uv.inputs[0], m.node("ShaderNodeUVMap", uv_map="metres").outputs[0])
    if lines:
        c = m.scaled(c, m.math("ADD", 0.72, m.math("MULTIPLY", m.math("PINGPONG", uv.outputs[1], lines), 0.4 / lines)))
    if holes:
        bar = m.math("MAXIMUM", m.math("LESS_THAN", m.math("PINGPONG", uv.outputs[0], 0.06), 0.008), m.math("LESS_THAN", m.math("PINGPONG", uv.outputs[1], 0.21), 0.012))
        m.put(m.bsdf.inputs["Alpha"], bar)
        m.mat.surface_render_method = "DITHERED"
    return m.done(c, rough, metal)


def glazing(name, light):
    """Glass: dark, curtains behind some panes; shops show some light from inside."""
    m = Nodes(name)
    each = m.node("ShaderNodeTexWhiteNoise", noise_dimensions="1D")
    m.put(each.inputs["W"], m.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="cell").outputs["Fac"])
    c = m.choose(each.outputs["Value"], [(0.03, 0.037, 0.04), (0.05, 0.06, 0.06), (0.17, 0.165, 0.15), (0.035, 0.05, 0.047), (0.08, 0.085, 0.085), (0.24, 0.23, 0.20)])
    if light:
        c = m.scaled((0.10, 0.09, 0.075), m.noise(0.9, 0.25, 1.9, 6.0))
        m.put(m.bsdf.inputs["Emission Color"], (1.0, 0.86, 0.68, 1))
        m.put(m.bsdf.inputs["Emission Strength"], m.noise(0.8, 0.0, 0.16, 5.0))
    return m.done(c, 0.12)


def picture(name, file, cols, rows):
    """One field of a sheet of signs, chosen by the cell number; the other faces are plain."""
    m = Nodes(name)
    uv = m.node("ShaderNodeSeparateXYZ")
    m.put(uv.inputs[0], m.node("ShaderNodeUVMap", uv_map="metres").outputs[0])
    cell = m.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="cell").outputs["Fac"]
    col = m.math("MODULO", cell, cols)
    row = m.math("FLOOR", m.math("DIVIDE", m.math("ADD", cell, 0.01), cols))
    at = m.node("ShaderNodeCombineXYZ")
    m.put(at.inputs[0], m.math("DIVIDE", m.math("ADD", col, uv.outputs[0]), cols))
    m.put(at.inputs[1], m.math("SUBTRACT", 1.0, m.math("DIVIDE", m.math("SUBTRACT", m.math("ADD", row, 1.0), uv.outputs[1]), rows)))
    tex = m.node("ShaderNodeTexImage", image=bpy.data.images.load(str(file)))
    m.put(tex.inputs[0], at.outputs[0])
    c = m.mix(m.math("LESS_THAN", uv.outputs[0], -0.5), tex.outputs[0], (0.25, 0.25, 0.25, 1))
    return m.done(m.scaled(c, m.noise(0.7, 0.72, 0.98)), 0.45)


def cooler(name):
    """Outdoor unit of an air conditioner: a dark round grille on a light box."""
    m = Nodes(name)
    uv = m.node("ShaderNodeSeparateXYZ")
    m.put(uv.inputs[0], m.node("ShaderNodeUVMap", uv_map="metres").outputs[0])
    dx, dy = m.math("MULTIPLY", m.math("SUBTRACT", uv.outputs[0], 0.38), 0.82), m.math("MULTIPLY", m.math("SUBTRACT", uv.outputs[1], 0.5), 0.58)
    d = m.math("SQRT", m.math("ADD", m.math("MULTIPLY", dx, dx), m.math("MULTIPLY", dy, dy)))
    hole = m.math("MULTIPLY", m.math("LESS_THAN", d, 0.235), m.math("GREATER_THAN", m.math("PINGPONG", d, 0.018), 0.006))
    c = m.mix(hole, m.node("ShaderNodeVertexColor", layer_name="tint").outputs[0], (0.05, 0.05, 0.05, 1))
    return m.done(m.scaled(c, m.noise(1.5, 0.65, 1.0)), 0.6)


def striped_pole():
    """Concrete with the black and yellow warning stripes up to 2 m that the videos show on most poles."""
    m = Nodes("pole_concrete")
    at = m.node("ShaderNodeSeparateXYZ")
    m.put(at.inputs[0], m.node("ShaderNodeTexCoord").outputs["Object"])
    turn = m.math("MULTIPLY", m.math("ARCTAN2", at.outputs[1], at.outputs[0]), 0.16)
    band = m.math("GREATER_THAN", m.math("FRACT", m.math("DIVIDE", m.math("ADD", at.outputs[2], turn), 0.5)), 0.5)
    low = m.between(at.outputs[2], 0.35, 2.0)
    c = m.mix(low, (0.38, 0.37, 0.35, 1), m.mix(band, (0.03, 0.03, 0.03, 1), (0.72, 0.42, 0.03, 1)))
    return m.done(m.scaled(c, m.noise(2.0, 0.8, 1.1)), 0.8)


def warning_band():
    """Reflecting sheet with slanting yellow and black stripes, 20 cm each, as on the posts in the walk video."""
    m = Nodes("warning_band")
    at = m.node("ShaderNodeSeparateXYZ")
    m.put(at.inputs[0], m.node("ShaderNodeUVMap", uv_map="along").outputs[0])
    slant = m.math("ADD", m.math("DIVIDE", at.outputs[1], 0.4), at.outputs[0])
    return m.done(m.mix(m.math("GREATER_THAN", m.math("FRACT", slant), 0.5), (0.02, 0.02, 0.02, 1), (0.80, 0.50, 0.02, 1)), 0.4)


def lamp(name, colour, glow):
    m = Nodes("lamp_" + name)
    if glow:
        m.put(m.bsdf.inputs["Emission Color"], (*colour, 1))
        m.bsdf.inputs["Emission Strength"].default_value = glow
    return m.done((*(0.5 * c for c in colour), 1), 0.3)


def tube(bm, a, b, r, slot, sides=10):
    a, b = Vector(a), Vector(b)
    turn = (b - a).to_track_quat("Z", "Y").to_matrix().to_4x4()
    before = set(bm.faces)
    bmesh.ops.create_cone(bm, cap_ends=True, segments=sides, radius1=r, radius2=r * 0.85, depth=(b - a).length, matrix=Matrix.Translation((a + b) / 2) @ turn)
    for f in set(bm.faces) - before:
        f.material_index, f.smooth = slot, len(f.verts) == 4


def add_signals(signals, mats, where):
    """Posts, mast arms and signal heads; one traffic stream has green, the crossing one red."""
    names = ["mast", "housing", "lamp_red", "lamp_yellow", "lamp_green", "lamp_dark"]
    for k, s in enumerate(signals):
        bm = bmesh.new()
        (x, y), z = s["at"], s["z"]
        top = s["heads"][0]["bottom"] + (0.55 if s["arm"] else 1.25)
        tube(bm, (x, y, z - 0.1), (x, y, z + top + 0.2), 0.10, 0)
        if s["arm"]:
            tube(bm, (x, y, z + top), (*s["arm"], z + top + 0.25), 0.06, 0)
        for h in s["heads"]:
            (hx, hy), (tx, ty) = h["at"], h["towards"]
            flat = h["code"].endswith("h")
            if s["arm"]:  # hanger from the arm into the housing
                tube(bm, (hx + tx * 0.1, hy + ty * 0.1, z + h["bottom"] + 0.3), (hx, hy, z + top + 0.22), 0.035, 0)
            size = (0.24, 1.12, 0.38) if flat else (0.24, 0.38, 1.12)
            mid = Vector((hx + tx * 0.16, hy + ty * 0.16, z + h["bottom"] + size[2] / 2))
            turn = Matrix.Rotation(math.atan2(ty, tx), 4, "Z")
            before = set(bm.faces)
            bmesh.ops.create_cube(bm, size=1, matrix=Matrix.Translation(mid) @ turn @ Matrix.Diagonal((*size, 1)))
            for f in set(bm.faces) - before:
                f.material_index = 1
            lit = 2 if s["group"] == 0 else 4
            for i, slot in enumerate((2, 3, 4)):  # red, yellow, green; from the left as seen, or from the top
                o = (i - 1) * 0.36
                at = Vector((0.125, o, 0)) if flat else Vector((0.125, 0, -o))
                before = set(bm.faces)
                face = Matrix.Translation(mid) @ turn @ Matrix.Translation(at) @ Matrix.Rotation(math.pi / 2, 4, "Y")
                bmesh.ops.create_circle(bm, cap_ends=True, segments=20, radius=0.15, matrix=face)
                for f in set(bm.faces) - before:
                    f.material_index = slot if slot == lit else 5 if slot != 3 else 3
                # tunnel visor over the lens
                ring = [face @ Vector((0.16 * math.cos(a), 0.16 * math.sin(a), 0)) for a in (math.pi / 2 + t * math.pi * 0.75 + math.pi / 2 for t in (-1, -0.6, -0.2, 0.2, 0.6, 1))]
                out = turn.to_3x3() @ Vector((0.22, 0, 0))
                vs = [bm.verts.new(p) for p in ring] + [bm.verts.new(p + out) for p in ring]
                for j in range(5):
                    bm.faces.new((vs[j], vs[j + 1], vs[j + 7], vs[j + 6])).material_index = 1
        me = bpy.data.meshes.new(f"signal_{k}")
        bm.to_mesh(me)
        bm.free()
        for n in names:
            me.materials.append(mats[n])
        ob = bpy.data.objects.new(f"signal_{k}", me)
        ob["class"], ob["place"] = "signal", "rule"
        where.objects.link(ob)


def add_facades(folder, mats, where):
    """One mesh per material for everything on the walls of the area."""
    arr = np.load(folder / "facade.npz")
    for name in sorted({k.rsplit("_", 1)[0] for k in arr.files}):
        v, n = arr[name + "_v"].astype(np.float64), len(arr[name + "_rgb"])
        mid = v.mean(0)
        me = bpy.data.meshes.new("walls_" + name)
        me.vertices.add(4 * n)
        me.vertices.foreach_set("co", (v - mid).astype(np.float32).ravel())
        me.loops.add(4 * n)
        me.loops.foreach_set("vertex_index", np.arange(4 * n, dtype=np.int32))
        me.polygons.add(n)
        me.polygons.foreach_set("loop_start", np.arange(0, 4 * n, 4, dtype=np.int32))
        me.update(calc_edges=True)
        me.uv_layers.new(name="metres").data.foreach_set("uv", arr[name + "_uv"].ravel())
        rgba = np.column_stack([arr[name + "_rgb"], np.ones(n)]).astype(np.float32).repeat(4, 0)
        me.color_attributes.new("tint", "FLOAT_COLOR", "CORNER").data.foreach_set("color", rgba.ravel())
        me.attributes.new("cell", "FLOAT", "FACE").data.foreach_set("value", arr[name + "_cell"].astype(np.float32))
        me.materials.append(mats["on_" + name])
        ob = bpy.data.objects.new("walls_" + name, me)
        ob.location, ob["class"], ob["place_assumed"] = mid, name, True
        where.objects.link(ob)


def tinted(name, gain, spread, rough, ribs=False):
    """Surface whose colour comes with the mesh (roof colour seen in the orthophoto)."""
    m = Nodes(name)
    c = m.scaled(m.node("ShaderNodeVertexColor", layer_name="tint").outputs[0], m.noise(0.35, gain * (1 - spread), gain * (1 + spread)))
    if ribs:
        uv = m.node("ShaderNodeSeparateXYZ")
        m.put(uv.inputs[0], m.node("ShaderNodeUVMap", uv_map="metres").outputs[0])
        c = m.scaled(c, m.math("ADD", m.math("MULTIPLY", m.math("PINGPONG", uv.outputs[0], 0.2), 1.2), 0.85))
    return m.done(c, rough)


def leaves(name, lighter):
    m = Nodes(name)
    c = m.choose(m.node("ShaderNodeObjectInfo").outputs["Random"], [(0.045, 0.085, 0.022), (0.065, 0.105, 0.03), (0.035, 0.07, 0.025), (0.08, 0.11, 0.035)])
    return m.done(m.scaled(c, m.noise(1.3, 0.55 + lighter, 1.45 + lighter, 6.0)), 0.9)


def tree_meshes(mats, kinds=5):
    """Crown radius 1, crown centre at height 0. Invented shapes: the photo gives places and sizes only."""
    from mathutils import noise
    out = []
    for k in range(kinds):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1.0)
        ob = bpy.context.object
        me = ob.data
        bpy.data.objects.remove(ob)
        for v in me.vertices:
            p = v.co.normalized()
            lump = noise.noise(p * 2.1 + Vector((k * 7.3, 0, 0))) * 0.45 + noise.noise(p * 5.5 + Vector((0, k * 3.1, 0))) * 0.22
            v.co = p * (0.95 + lump)
            v.co.z *= 0.85
        me.materials.append(mats["leaves"])
        me.name = f"crown_{k}"
        out.append(me)
    return out


def add_trees(data, mats, where):
    crowns = tree_meshes(mats)
    hedge = [m.copy() for m in crowns]
    for m in hedge:
        m.materials[0] = mats["hedge"]
    bpy.ops.mesh.primitive_cylinder_add(vertices=7, radius=1, depth=1)
    ob = bpy.context.object
    trunk = ob.data
    bpy.data.objects.remove(ob)
    trunk.materials.append(mats["bark"])
    for i, (x, y, z, r, bed) in enumerate(data["trees"]):
        kind, turn = i * 7 % len(crowns), i * 2.399
        low = bed or r < 1.3
        ob = bpy.data.objects.new(f"tree_{i:05d}", (hedge if low else crowns)[kind])
        height = 0.45 * r if low else 1.2 + 1.35 * r  # of the crown centre above the ground, assumed
        ob.location, ob.rotation_euler, ob.scale = (x, y, z + height), (0, 0, turn), (r, r, 0.75 * r if low else r)
        ob["class"], ob["shape_assumed"] = "plant", True
        where.objects.link(ob)
        if not low:
            t = bpy.data.objects.new(f"trunk_{i:05d}", trunk)
            t.location, t.scale, t["class"] = (x, y, z + height / 2 - 0.2), (0.05 + 0.04 * r, 0.05 + 0.04 * r, height + 0.4), "plant"
            where.objects.link(t)


def materials(folder):
    return {
        "own_wall": own_wall("wall_own"), "on_frame": coloured("window_frame", 0.5), "on_ledge": coloured("rain_ledge", 0.85), "on_glass": glazing("window_glass", False),
        "on_shopglass": glazing("shop_glass", True), "on_cage": coloured("window_cage", 0.5, holes=True), "on_ac": cooler("air_conditioner"),
        "on_pipe": coloured("pipe", 0.6), "on_shutter": coloured("shutter", 0.45, 0.3, 0.05), "on_door": coloured("door", 0.4), "on_sheet": coloured("awning", 0.5),
        "on_dark": coloured("opening", 0.9), "on_board": picture("sign_board", folder / "boards.png", 4, 6), "on_fin": picture("sign_fin", folder / "fins.png", 12, 2),
        "wall": wall("wall_tile", True), "wall_plain": wall("wall_plain", False), "column": wall("column", False),
        "sheet": tinted("wall_sheet", 0.85, 0.15, 0.6, True), "roof": tinted("roof_flat", 1.0, 0.25, 0.9),
        "sheet_roof": tinted("roof_sheet", 1.0, 0.12, 0.5, True), "walk": plain("arcade_floor", (0.30, 0.28, 0.26), 1.5, 0.15, 0.6),
        "tank": Nodes("steel_tank").done((0.55, 0.56, 0.57, 1), 0.3, 0.9),
        "road": plain("asphalt", (0.135, 0.133, 0.13), 0.6, 0.25), "ground": plain("ground", (0.20, 0.195, 0.18), 0.15), "strip": plain("concrete_strip", (0.36, 0.35, 0.32), 0.5, 0.15), "pavers": pavers("pavers"),
        "beyond": plain("beyond", (0.30, 0.31, 0.30), 0.002, 0.1),
        "green": plain("lawn", (0.075, 0.115, 0.035), 0.5, 0.4), "bed": plain("bed", (0.06, 0.09, 0.03), 1.0, 0.4),
        "bedside": plain("bed_wall", (0.40, 0.40, 0.38), 1.0, 0.2), "water": Nodes("water").done((0.03, 0.045, 0.04, 1), 0.08),
        "deck": plain("deck_concrete", (0.36, 0.36, 0.34), 0.3, 0.2), "deck_road": plain("deck_asphalt", (0.085, 0.085, 0.088), 0.6),
        "wire": Nodes("wire").done((0.02, 0.02, 0.02, 1), 0.6),
        "leaves": leaves("leaves", 0), "hedge": leaves("hedge", 0.2), "bark": plain("bark", (0.10, 0.075, 0.05), 3.0, 0.3),
        "kerb": plain("kerb", (0.42, 0.42, 0.40), 1.0, 0.2), "white": plain("paint_white", (0.72, 0.72, 0.70), 2.0, 0.2, 0.7),
        "yellow": plain("paint_yellow", (0.68, 0.46, 0.06), 2.0, 0.2, 0.7), "red": plain("paint_red", (0.42, 0.035, 0.03), 2.0, 0.2, 0.7),
        "pole": striped_pole(), "mast": plain("signal_mast", (0.45, 0.46, 0.46), 1.0, 0.15, 0.45), "housing": plain("signal_housing", (0.012, 0.016, 0.014), 1.0, 0.1, 0.5), "band": warning_band(), "lamp_case": plain("lamp_case", (0.30, 0.31, 0.32), 1.0, 0.1, 0.4),
        "walker_box": plain("walker_box", (0.01, 0.10, 0.045), 1.0, 0.1, 0.5),
        **{f"lamp_{n}": lamp(n, c, g) for n, c, g in (("red", (1.0, 0.03, 0.02), 6.0), ("yellow", (0.09, 0.06, 0.005), 0.0), ("green", (0.05, 1.0, 0.45), 5.0),
                                                     ("dark", (0.02, 0.02, 0.02), 0.0))}}


WALLS_OF_AREA = {"wall": "own_wall", "wall_plain": "own_wall", "column": "own_wall"}


def add_building(b, mats, where):
    ox, oy = b["volumes"][0]["rings"][0][0]
    verts, faces, uvs, slots, tint, names = [], [], [], [], [], []

    def slot(name):
        if name not in names:
            names.append(name)
        return names.index(name)
    for v in b["volumes"]:
        colour, z0, z1 = (*(v["colour"] or (0.33, 0.33, 0.31)), 1.0), v["z0"], v["z1"]
        w, r = slot(WALLS_OF_AREA.get(v["wall"], v["wall"]) if b["area"] else v["wall"]), slot(v["roof"])
        for ring in v["rings"]:
            run = 0.0
            for (x, y), (p, q) in zip(ring, ring[1:] + ring[:1]):
                n, length = len(verts), math.hypot(p - x, q - y)
                verts += [(x - ox, y - oy, z0), (p - ox, q - oy, z0), (p - ox, q - oy, z1), (x - ox, y - oy, z1)]
                faces.append((n, n + 1, n + 2, n + 3))
                uvs += [(run, z0 - b["base"]), (run + length, z0 - b["base"]), (run + length, z1 - b["base"]), (run, z1 - b["base"])]
                tint += [colour] * 4
                slots.append(w)
                run += length
        (ax, ay), (bx, by) = max(zip(v["rings"][0], v["rings"][0][1:] + v["rings"][0][:1]), key=lambda e: math.dist(*e))
        d = math.dist((ax, ay), (bx, by)) or 1.0
        for tri in v["cap"]:
            for z, order in ((z1, tri), (z0, tri[::-1])) if v["under"] else ((z1, tri),):
                n = len(verts)
                verts += [(x - ox, y - oy, z) for x, y in order]
                faces.append((n, n + 1, n + 2))
                uvs += [((x - ox) * (bx - ax) / d + (y - oy) * (by - ay) / d, 0.0) for x, y in order]  # ribs across the long side
                tint += [colour] * 3
                slots.append(r)
    me = bpy.data.meshes.new(b["id"])
    me.from_pydata(verts, [], faces)
    me.uv_layers.new(name="metres").data.foreach_set("uv", np.array(uvs, np.float32).ravel())
    me.color_attributes.new("tint", "FLOAT_COLOR", "CORNER").data.foreach_set("color", np.array(tint, np.float32).ravel())
    for name in names:
        me.materials.append(mats[name])
    me.polygons.foreach_set("material_index", slots)
    ob = bpy.data.objects.new(b["id"], me)
    ob.location = (ox, oy, 0)
    ob["storey_m"], ob["wall_rgb"] = b["storey_m"], b["wall_rgb"]
    ob["class"], ob["building_id"], ob["height_from"] = "building", b["id"], b["height_from"] or ""
    ob["height_confidence"], ob["volumes_from"] = b["height_confidence"] or "", ",".join(sorted({v["why"] for v in b["volumes"]}))
    where.objects.link(ob)


def add_tanks(buildings, mats, where):
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.55, depth=1.5)
    ob = bpy.context.object
    me = ob.data
    bpy.data.objects.remove(ob)
    me.name = "water_tank"
    me.materials.append(mats["tank"])
    for b in buildings:
        for x, y, z in b["tanks"]:
            ob = bpy.data.objects.new("tank_" + b["id"], me)
            ob.location, ob["class"], ob["assumed"] = (x, y, z + 1.05), "water_tank", True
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
    mats = materials(folder)
    base, near, far, poles = (collection(n) for n in ("ground", "buildings", "backdrop", "poles"))
    for name, mat, smooth in (("ground", "ground", True), ("walkway", "pavers", True), ("strip", "strip", True), ("road", "road", True), ("kerb", "kerb", False), ("green", "green", True),
                              ("water", "water", True), ("bed", "bed", True), ("bedside", "bedside", False),
                              ("paint_white", "white", True), ("paint_yellow", "yellow", True), ("paint_red", "red", True),
                              ("paint_white_yard", "white", True), ("paint_yellow_yard", "yellow", True), ("paint_red_yard", "red", True)):
        ob = mesh_object(name, arr[f"{name}_v"], arr[f"{name}_f"], mats[mat], base, smooth)
        ob["class"] = name
    low, ring = float(arr["ground_v"][:, 2].min()) - 1.0, [(math.cos(a), math.sin(a)) for a in (2 * math.pi * i / 64 for i in range(64))]
    mid = (arr["ground_v"][:, :2].min(0) + arr["ground_v"][:, :2].max(0)) / 2
    ob = mesh_object("beyond", [(mid[0] + 20000 * x, mid[1] + 20000 * y, low) for x, y in ring], [tuple(range(64))], mats["beyond"], base)
    ob["class"] = "beyond"  # no data out there: a plain disc up to the horizon
    if "deck_v" in arr:
        ob = mesh_object("viaduct", arr["deck_v"], arr["deck_f"], mats["deck"], base)
        ob.data.materials.append(mats["deck_road"])
        ob.data.polygons.foreach_set("material_index", arr["deck_top"].astype(np.int32))
        ob["class"] = "viaduct"
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.9, depth=1)
        pier = bpy.context.object.data
        bpy.data.objects.remove(bpy.context.object)
        pier.materials.append(mats["deck"])
        for i, (x, y, z0, z1) in enumerate(data["piers"]):
            ob = bpy.data.objects.new(f"pier_{i:03d}", pier)
            ob.location, ob.scale, ob["class"], ob["assumed"] = (x, y, (z0 + z1) / 2), (1, 1, z1 - z0), "pier", True
            base.objects.link(ob)
    add_trees(data, mats, collection("plants"))
    for b in data["buildings"]:
        add_building(b, mats, near if b["area"] else far)
    add_tanks(data["buildings"], mats, near)
    add_facades(folder, mats, near)
    blender_fronts.add(folder, Nodes, near)
    add_signals(data["signals"], mats, poles)
    blender_furniture.add(data["furniture"], folder / "plates.png", {"mast": mats["mast"], "band": mats["band"], "head": mats["lamp_case"], "green_box": mats["walker_box"]}, poles)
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
    cu = bpy.data.curves.new("wires", "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution = "3D", 0.014, 0
    for path in data["wires"]:
        sp = cu.splines.new("POLY")
        sp.points.add(len(path) - 1)
        sp.points.foreach_set("co", np.array([(*p, 1.0) for p in path], np.float32).ravel())
    cu.materials.append(mats["wire"])
    ob = bpy.data.objects.new("wires", cu)
    ob["class"], ob["inferred"] = "wire", True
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
    s.view_settings.exposure = 0.0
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
