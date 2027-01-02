"""Blender side of furniture.py: one mesh per kind of part for the whole area."""
import math

import bpy
import numpy as np

SIDES = 14
# colour, roughness, metallic
PAINT = {"steel": ((0.42, 0.44, 0.45), 0.42, 0.75), "stainless": ((0.48, 0.46, 0.43), 0.28, 0.9), "aluminium": ((0.55, 0.56, 0.57), 0.45, 0.6),
         "cap": ((0.20, 0.27, 0.31), 0.45, 0.3), "housing": ((0.006, 0.012, 0.010), 0.5, 0.0), "dark": ((0.012, 0.012, 0.013), 0.4, 0.0),
         "blue": ((0.06, 0.25, 0.50), 0.4, 0.0), "yellow_post": ((0.62, 0.24, 0.008), 0.4, 0.0), "violet_post": ((0.42, 0.40, 0.48), 0.45, 0.1)}


def paint(name):
    """Plain coat; the surface of the parts is small, so no texture."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    rgb, rough, metal = PAINT[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Roughness"].default_value, bsdf.inputs["Metallic"].default_value = rough, metal
    return m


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


def slabs(rows, slots, outlines):
    """Plates and housings: an outline pushed back from its front. Sign plates get no front here: the printed face is there."""
    c, right, up, out = corners(rows)
    verts, faces, mat, n = [], [], [], 0
    for i, r in enumerate(rows):
        p = np.array(outlines[r[5]])
        front = c[i] + p[:, :1] * right[i] + p[:, 1:] * up
        verts += [front, front - out[i] * r[6]]
        k = len(p)
        own = ([] if r[7] == "aluminium" else [tuple(range(n, n + k))]) + [tuple(range(n + 2 * k - 1, n + k - 1, -1)), *((n + j, n + k + j, n + k + (j + 1) % k, n + (j + 1) % k) for j in range(k))]
        faces += own
        mat += [slots[r[7]]] * len(own)
        n += 2 * k
    return np.concatenate(verts), faces, mat, [False] * len(faces)


def visors(rows, slots):
    """Long hoods over the lenses: round above, open below, cut back at the sides, 5 degrees down."""
    c, right, up, out = corners(rows)
    a = np.radians(np.linspace(-35, 215, 22))
    reach = 0.09 + 0.20 * np.clip(np.sin(a) * 0.6 + 0.4, 0, 1)
    verts, faces, n = [], [], 0
    for i, r in enumerate(rows):
        ring = (np.cos(a)[:, None] * right[i] + np.sin(a)[:, None] * up)
        for rad in (r[5], r[5] + 0.006):   # inner and outer skin
            near = c[i] + ring * rad
            verts += [near, near + reach[:, None] * (out[i] - up * 0.087)]
        k = len(a)
        for j in range(k - 1):
            faces += [(n + j, n + j + 1, n + k + j + 1, n + k + j), (n + 2 * k + j + 1, n + 2 * k + j, n + 3 * k + j, n + 3 * k + j + 1), (n + k + j, n + k + j + 1, n + 3 * k + j + 1, n + 3 * k + j)]
        n += 4 * k
    return np.concatenate(verts), faces, [slots["housing"]] * len(faces), [True] * len(faces)


def sign_material(file, glow=0.0):
    m = bpy.data.materials.new("lamp_faces" if glow else "sign_faces")
    m.use_nodes = True
    n, link = m.node_tree.nodes, m.node_tree.links.new
    bsdf = next(x for x in n if x.type == "BSDF_PRINCIPLED")
    tex = n.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(file), check_existing=True)
    bsdf.inputs["Roughness"].default_value = 0.35
    if glow:            # the light comes out of the lens: dark glass, so that the sun does not bleach it
        bsdf.inputs["Base Color"].default_value = (0.02, 0.02, 0.02, 1)
        link(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = glow
    else:
        link(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def mesh(name, made, mats, kind, where):
    v, f, slot, smooth = made
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(v).tolist(), [], f)
    for m in mats:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", np.asarray(slot, np.int32))
    me.polygons.foreach_set("use_smooth", np.asarray(smooth, bool))
    ob = bpy.data.objects.new(name, me)
    ob["class"] = kind
    where.objects.link(ob)
    return me


def add(data, file, mats, where):
    """data: furniture.Parts.done(); mats: {"mast", "band", "head", "green_box"} -> material; the other coats are made here."""
    mats = {**mats, **{k: paint(k) for k in PAINT}}
    slots, coats = {k: i for i, k in enumerate(mats)}, list(mats.values())
    if data["tubes"]:
        rows = data["tubes"]
        me = mesh("furniture_tubes", tubes(rows, slots), coats, "street_furniture", where)
        long = np.array([math.dist(r[:3], r[3:6]) for r in rows])  # turns and metres along the tube, for the stripes
        i, n = np.arange(SIDES) / SIDES, len(rows)
        uv = np.stack([np.stack([i, i + 1 / SIDES, i + 1 / SIDES, i], 1)[None].repeat(n, 0), np.array([0, 0, 1, 1.0]) * long[:, None, None] * np.ones((n, SIDES, 1))], 3).reshape(-1, 2)
        me.uv_layers.new(name="along").data.foreach_set("uv", np.concatenate([uv, np.zeros((n * SIDES, 2))]).astype(np.float32).ravel())
    if data["boxes"]:
        mesh("furniture_boxes", boxes(data["boxes"], slots), coats, "street_furniture", where)
    if data["slabs"]:
        mesh("furniture_slabs", slabs(data["slabs"], slots, data["outlines"]), coats, "street_furniture", where)
    if data["visors"]:
        mesh("signal_visors", visors(data["visors"], slots), coats, "signal", where)
    if data["plates"]:
        rows = data["plates"]
        c, right, up, out = corners(rows)
        verts, faces, uvs, slot, n = [], [], [], [], 0
        for i, r in enumerate(rows):
            f = data["faces"][r[5]]
            p, (w, h), (x0, y0, x1, y1) = np.array(f["outline"]), f["size"], f["uv"]
            verts.append(c[i] + out[i] * 0.0004 + p[:, :1] * right[i] + p[:, 1:] * up)
            uvs.append(np.column_stack([x0 + (p[:, 0] / w + 0.5) * (x1 - x0), y0 + (p[:, 1] / h + 0.5) * (y1 - y0)]))
            faces.append(tuple(range(n, n + len(p))))
            slot.append(int(f["glow"]))
            n += len(p)
        me = mesh("sign_faces", (np.concatenate(verts), faces, slot, [False] * len(faces)), [sign_material(file), sign_material(file, 1.0)], "sign", where)
        me.uv_layers.new(name="sheet").data.foreach_set("uv", np.concatenate(uvs).astype(np.float32).ravel())
