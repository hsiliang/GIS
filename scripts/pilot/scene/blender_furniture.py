"""Blender side of furniture.py: two meshes for the whole area, one of tubes and boxes, one of sign faces."""
import math

import bpy
import numpy as np

SIDES = 10


def tubes(rows, slots):
    """Open cylinders with a cap at the far end, all at once."""
    a, b = np.array([r[:3] for r in rows]), np.array([r[3:6] for r in rows])
    r = np.array([r[6] for r in rows])
    w = (b - a) / np.linalg.norm(b - a, axis=1)[:, None]
    u = np.cross(w, np.where(np.abs(w[:, 2:]) > 0.9, [[1.0, 0, 0]], [[0, 0, 1.0]]))
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(w, u)
    t = np.arange(SIDES) * 2 * math.pi / SIDES
    ring = (u[:, None] * np.cos(t)[:, None] + v[:, None] * np.sin(t)[:, None]) * r[:, None, None]
    verts = np.concatenate([a[:, None] + ring, b[:, None] + ring], 1).reshape(-1, 3)
    i = np.arange(SIDES)
    quad = np.stack([i, (i + 1) % SIDES, SIDES + (i + 1) % SIDES, SIDES + i], 1)
    at = np.arange(len(rows))[:, None, None] * 2 * SIDES
    faces = [tuple(f) for f in (quad[None] + at).reshape(-1, 4).tolist()]
    caps = [tuple(range(k * 2 * SIDES + SIDES, (k + 1) * 2 * SIDES)) for k in range(len(rows))]
    mat = [slots[x[7]] for x in rows]
    return verts, faces + caps, np.concatenate([np.repeat(mat, SIDES), mat]), [True] * len(faces) + [False] * len(caps)


def corners(rows):
    """Right, up and out vectors of things that face (tx, ty)."""
    c, t = np.array([r[:3] for r in rows]), np.array([[*r[3:5], 0.0] for r in rows])
    return c, np.stack([-t[:, 1], t[:, 0], 0 * t[:, 0]], 1), np.array([0, 0, 1.0]), t


def boxes(rows, slots):
    c, right, up, out = corners(rows)
    w, h, d = (np.array([r[k] for r in rows])[:, None] / 2 for k in (5, 6, 7))
    verts = np.stack([c + right * w * x + up * h * y + out * d * z for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], 1).reshape(-1, 3)
    six = np.array([(4, 5, 7, 6), (1, 0, 2, 3), (5, 1, 3, 7), (0, 4, 6, 2), (6, 7, 3, 2), (0, 1, 5, 4)])
    faces = [tuple(f) for f in (six[None] + np.arange(len(rows))[:, None, None] * 8).reshape(-1, 4).tolist()]
    return verts, faces, np.repeat([slots[r[8]] for r in rows], 6), [False] * len(faces)


def sign_material(file):
    m = bpy.data.materials.new("sign_faces")
    m.use_nodes = True
    n, link = m.node_tree.nodes, m.node_tree.links.new
    bsdf = next(x for x in n if x.type == "BSDF_PRINCIPLED")
    tex, geo, mix = n.new("ShaderNodeTexImage"), n.new("ShaderNodeNewGeometry"), n.new("ShaderNodeMix")
    tex.image, mix.data_type = bpy.data.images.load(str(file)), "RGBA"
    link(geo.outputs["Backfacing"], mix.inputs[0])
    link(tex.outputs["Color"], mix.inputs[6])
    mix.inputs[7].default_value = (0.35, 0.35, 0.35, 1)  # bare metal behind
    link(mix.outputs[2], bsdf.inputs["Base Color"])
    link(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = 0.4
    return m


def add(data, file, mats, where):
    """data: furniture.Parts.done(); mats: {"mast", "band", "head", "green_box"} -> material."""
    names = list(mats)
    slots = {k: i for i, k in enumerate(names)}
    for name, rows, make in (("furniture_tubes", data["tubes"], tubes), ("furniture_boxes", data["boxes"], boxes)):
        if not rows:
            continue
        v, f, slot, smooth = make(rows, slots)
        me = bpy.data.meshes.new(name)
        me.from_pydata(v.tolist(), [], f)
        for k in names:
            me.materials.append(mats[k])
        me.polygons.foreach_set("material_index", np.asarray(slot, np.int32))
        me.polygons.foreach_set("use_smooth", np.asarray(smooth, bool))
        if make is tubes:  # turns and metres along the tube, for the stripes
            long = np.array([math.dist(r[:3], r[3:6]) for r in rows])
            i, n = np.arange(SIDES) / SIDES, len(rows)
            uv = np.stack([np.stack([i, i + 1 / SIDES, i + 1 / SIDES, i], 1).repeat(1, 0)[None].repeat(n, 0),
                           np.array([0, 0, 1, 1.0]) * long[:, None, None] * np.ones((n, SIDES, 1))], 3).reshape(-1, 2)
            uv = np.concatenate([uv, np.zeros((n * SIDES, 2))])
            me.uv_layers.new(name="along").data.foreach_set("uv", uv.astype(np.float32).ravel())
        ob = bpy.data.objects.new(name, me)
        ob["class"] = "street_furniture"
        where.objects.link(ob)
    if data["plates"]:
        rows, (cols, lines) = data["plates"], data["sheet"]
        c, right, up, _ = corners(rows)
        w, h = (np.array([r[k] for r in rows])[:, None] / 2 for k in (5, 6))
        v = np.stack([c - right * w - up * h, c + right * w - up * h, c + right * w + up * h, c - right * w + up * h], 1).reshape(-1, 3)
        me = bpy.data.meshes.new("sign_faces")
        me.from_pydata(v.tolist(), [], [tuple(range(4 * i, 4 * i + 4)) for i in range(len(rows))])
        cell, e = np.array([r[7] for r in rows]), 0.004
        x, y = np.array([e, 1 - e, 1 - e, e]), np.array([e, e, 1 - e, 1 - e])
        uv = np.stack([(cell[:, None] % cols + x) / cols, 1 - (cell[:, None] // cols + 1 - y) / lines], 2)
        me.uv_layers.new(name="sheet").data.foreach_set("uv", uv.astype(np.float32).ravel())
        me.materials.append(sign_material(file))
        ob = bpy.data.objects.new("sign_faces", me)
        ob["class"] = "sign"
        where.objects.link(ob)
