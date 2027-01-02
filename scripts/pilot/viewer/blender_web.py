"""Blender side of the viewer: the built scene as plain triangles for the browser, in tiles of CELL metres.

Blender's procedural materials do not exist in a browser. Each becomes a `kind` (a small drawn pattern or a sign
sheet, see index.html) and a colour per corner. Run through build.py.
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scene"))
import blender_mvp as mvp  # noqa: E402

CELL, STEP = 120.0, 1.0
GLASS = np.array([(0.03, 0.037, 0.04), (0.05, 0.06, 0.06), (0.17, 0.165, 0.15), (0.035, 0.05, 0.047), (0.08, 0.085, 0.085), (0.24, 0.23, 0.20)])
FRONT_GLASS = {"glass": (0.10, 0.12, 0.125), "glass_dark": (0.022, 0.027, 0.03), "glass_frosted": (0.42, 0.46, 0.47), "glass_mirror": (0.10, 0.14, 0.18)}
SMALL = {"window_frame", "rain_ledge", "pipe", "window_cage", "air_conditioner"}  # not drawn from far away


def base_colour(mat):
    """The colour a material starts from, before noise; None when it comes with the mesh."""
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    s = bsdf.inputs["Base Color"]
    while s.is_linked:
        n = s.links[0].from_node
        if n.type == "VECT_MATH":
            s = n.inputs[0]
        elif n.type == "MIX":
            s = n.inputs[6]
        elif n.type == "TEX_BRICK":
            s = n.inputs["Color1"]
        else:
            return None
    return tuple(s.default_value)[:3]


def layer(me, name, tri, poly, width):
    """Values of an attribute per triangle corner, or None."""
    a = me.attributes.get(name)
    if a is None:
        return None
    key = {"FLOAT": "value", "FLOAT_VECTOR": "vector", "FLOAT2": "vector"}.get(a.data_type, "color")
    size = {"FLOAT": 1, "FLOAT2": 2, "FLOAT_VECTOR": 3}.get(a.data_type, 4)
    v = np.empty(len(a.data) * size, np.float32)
    a.data.foreach_get(key, v)
    v = v.reshape(-1, size)[:, :width]
    return v[tri] if a.domain == "CORNER" else v[poly][:, None].repeat(3, 1)


def look(ob, me, mat, at, tri, poly):
    """(kind, uv, rgb) for the triangles of one material. at: world corners (n, 3, 3)"""
    name, n = mat.name.split(".")[0], len(tri)
    uv = layer(me, "metres", tri, poly, 2)
    uv = np.zeros((n, 3, 2), np.float32) if uv is None else uv.copy()
    tint, cell = layer(me, "tint", tri, poly, 3), layer(me, "cell", tri, poly, 1)
    rgb, kind = base_colour(mat), "plain"
    if rgb is None:
        rgb = tint if tint is not None else (0.4, 0.4, 0.4)
    if name == "wall_own":
        rgb = tuple(ob["wall_rgb"])
        kind = ob.get("skin") if ob.get("skin") in ("tileV", "mosaic", "brick", "metal") else "slab"
        if kind == "slab":
            uv[..., 1] /= ob["storey_m"]
    elif name in ("wall_tile", "wall_plain", "column"):
        rgb = mvp.TILE[zlib.crc32(ob.name.encode()) % len(mvp.TILE)]
        if name == "wall_tile":
            kind, uv = "windows", uv / np.array([3.1, ob["storey_m"]], np.float32)
    elif name == "window_glass":
        kind, rgb = "glass", GLASS[(cell[..., 0].astype(np.int64) * 7919 % 101) % len(GLASS)]
    elif name == "shop_glass":
        kind, rgb = "glass", (0.10, 0.09, 0.075)
    elif name.startswith("front_glass"):
        kind, rgb = "glass", FRONT_GLASS[name[6:]]
    elif name.startswith("front_signs") or name in ("sign_faces", "lamp_faces"):
        tex = next(x for x in mat.node_tree.nodes if x.type == "TEX_IMAGE")
        kind, uv, rgb = ("glow:" if name == "lamp_faces" else "image:") + Path(tex.image.filepath).name, layer(me, "sheet", tri, poly, 2), (1, 1, 1)
    elif name in ("sign_board", "sign_fin"):
        cols, rows = (4, 6) if name == "sign_board" else (12, 2)
        c = np.floor(cell[..., 0] + 0.01)
        kind, back = "image:" + ("boards.png" if cols == 4 else "fins.png"), uv[..., 0] < -0.5
        uv = np.stack([(c % cols + uv[..., 0]) / cols, 1 - (c // cols + 1 - uv[..., 1]) / rows], 2)
        uv[back] = -9  # drawn plain grey
        rgb = (1, 1, 1)
    elif name in ("front_tile", "front_brick", "front_stone", "front_paint", "front_concrete"):
        t = layer(me, "tile", tri, poly, 2)
        has = t[:, 0, 0] > 0.005
        uv = np.where(has[:, None, None], uv / np.maximum(t, 0.001), 0.5)
        if has.any():
            kind = "bond" if np.median(t[has, 0, 0] / np.maximum(t[has, 0, 1], 0.001)) > 1.8 else "tile"
        uv[..., 1] /= 2 if kind == "bond" else 1
    elif name == "pavers":
        kind, uv = "bond", at[..., :2] / np.array([0.6, 0.6], np.float32)
    elif name == "window_cage":
        kind, uv = "cage", uv / np.array([0.12, 0.42], np.float32)
    elif name == "shutter":
        kind, uv = "ribs", uv[..., ::-1] / 0.1
    elif name in ("wall_sheet", "roof_sheet"):
        kind, uv = "ribs", uv / 0.4
    elif name == "front_sheet":
        kind, uv = "ribs", uv / 0.08
    elif name == "air_conditioner":
        kind = "fan"
    elif name == "warning_band":
        a = layer(me, "along", tri, poly, 2)
        kind, uv, rgb = "stripes", np.stack([a[..., 0] + a[..., 1] / 0.4, a[..., 1]], 2), (1, 1, 1)
    elif name == "pole_concrete":
        kind, rgb = "pole", (1, 1, 1)
        uv = np.stack([at[..., 0] * 0, (at[..., 2] - ob.location.z) / 10.3], 2)
    elif name.startswith("lamp_") and name in ("lamp_red", "lamp_green"):
        kind = "glow"
    elif name == "front_clear_plastic":
        kind = "clear"
    if name in SMALL:
        kind = "small " + kind
    return kind, uv, np.broadcast_to(np.asarray(rgb, np.float32), (n, 3, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    out = Path(args.out)
    mvp.build(Path(args.scene).resolve())
    graph = bpy.context.evaluated_depsgraph_get()
    tiles, floor_v, floor_f, floor_n = {}, [], [], 0
    for ob in list(bpy.data.objects):
        if ob.type not in ("MESH", "CURVE") or ob.get("class") in ("plant", "beyond"):
            continue
        me = ob.data if ob.type == "MESH" else ob.evaluated_get(graph).to_mesh()
        me.calc_loop_triangles()
        n = len(me.loop_triangles)
        if not n:
            continue
        tri, poly, slot, own = np.empty(3 * n, np.int32), np.empty(n, np.int32), np.empty(n, np.int32), np.empty(3 * n, np.int32)
        me.loop_triangles.foreach_get("loops", tri)
        me.loop_triangles.foreach_get("polygon_index", poly)
        me.loop_triangles.foreach_get("material_index", slot)
        me.loop_triangles.foreach_get("vertices", own)
        co = np.empty(3 * len(me.vertices), np.float32)
        me.vertices.foreach_get("co", co)
        m = np.array(ob.matrix_basis, np.float64)
        co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        at, tri = co[own.reshape(-1, 3)], tri.reshape(-1, 3)
        if ob.get("class") in ("ground", "walkway", "strip", "road"):
            floor_v.append(co)
            floor_f.append(own.reshape(-1, 3) + floor_n)
            floor_n += len(co)
        where = np.floor(at.mean(1)[:, :2] / CELL).astype(int)
        for s in np.unique(slot):
            pick = slot == s
            kind, uv, rgb = look(ob, me, me.materials[int(s)], at[pick], tri[pick], poly[pick])
            for c in np.unique(where[pick], axis=0):
                h = (where[pick] == c).all(1)
                tiles.setdefault((kind, *map(int, c)), []).append((at[pick][h].astype(np.float32), np.asarray(uv)[h].astype(np.float32), rgb[h]))
    index, offset = [], 0
    with open(out / "scene.bin", "wb") as f:
        for (kind, cx, cy), parts in sorted(tiles.items()):
            v, uv, rgb = (np.concatenate([p[i] for p in parts]).reshape(-1, w) for i, w in ((0, 3), (1, 2), (2, 3)))
            c = np.column_stack([np.sqrt(np.clip(rgb, 0, 1)) * 255, np.full(len(v), 255)]).round().astype(np.uint8)  # square root keeps dark tones apart
            index.append({"kind": kind, "count": len(v), "offset": offset})
            for a in (v, uv, c):
                f.write(a.tobytes())
                offset += a.nbytes
    v, tree = np.concatenate(floor_v), None
    tree = BVHTree.FromPolygons(v.tolist(), np.concatenate(floor_f).tolist())
    lo, hi = np.floor(v[:, :2].min(0)), np.ceil(v[:, :2].max(0))
    nx, ny = (int(x) + 1 for x in (hi - lo) / STEP)
    down, grid = Vector((0, 0, -1)), np.full((ny, nx), np.nan, np.float32)
    for j in range(ny):
        for i in range(nx):
            hit = tree.ray_cast(Vector((lo[0] + i * STEP, lo[1] + j * STEP, 500.0)), down)[0]
            if hit:
                grid[j, i] = hit.z
    grid[np.isnan(grid)] = float(np.nanmin(grid))
    (out / "ground.bin").write_bytes(grid.tobytes())
    (out / "web.json").write_text(json.dumps({"tiles": index, "ground": {"x": lo[0], "y": lo[1], "nx": nx, "ny": ny, "step": STEP}}))
    print("viewer", len(index), "tiles", sum(t["count"] for t in index) // 3, "triangles", offset // 2 ** 20, "MB")


main()
