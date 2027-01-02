"""Front records of all buildings -> arrays for Blender and sheets with the drawn signs."""
import math
from pathlib import Path

import numpy as np

from pilot.common.atomic import read_json

from . import front_record, signart
from .facade import linear

PX = 260          # pixels per metre of a sign
GROUND_FLOOR = 4.2


def load(folder, packs):
    """{building: record with "a", "b" (the wall on the map) and "map_height"}; unsound records are named and left out."""
    out, bad = {}, {}
    for f in sorted(Path(folder).glob("*.json")) if Path(folder).exists() else []:
        r, p = read_json(f), read_json(Path(packs) / f.stem / "pack.json")
        w = p["walls"][r.get("wall", 0)]
        wrong = front_record.problems(r, w["length"], p["height"])
        if wrong:
            bad[f.stem] = wrong[:3]
        else:
            out[f.stem] = {**r, "a": tuple(w["a"]), "b": tuple(w["b"]), "length": w["length"]}
    return out, bad


def same_wall(r, a, b, near=0.5):
    """Does the wall a-b lie on the wall that the record describes?"""
    ux, uy = ((r["b"][k] - r["a"][k]) / r["length"] for k in (0, 1))
    for p in (a, b):
        x, y = p[0] - r["a"][0], p[1] - r["a"][1]
        if abs(x * uy - y * ux) > near or not -near <= x * ux + y * uy <= r["length"] + near:
            return False
    return True


def lifted(record, top):
    """Function from ruled heights to heights above the pavement. The record's own scale counts up to the first
    storey; above it the front is stretched to the height that the model has for the building, unless the
    record corrects that height ("massing")."""
    real = lambda z: front_record.real_height(record, z)  # noqa: E731
    roof = max((real(f["z1"]) for f in record["surface"]), default=top)
    if record.get("massing") or roof <= GROUND_FLOOR + 1 or top <= GROUND_FLOOR + 1 or not 0.7 < top / roof < 1.4:
        return real
    k = (top - GROUND_FLOOR) / (roof - GROUND_FLOOR)
    return lambda z: real(z) if real(z) <= GROUND_FLOOR else GROUND_FLOOR + (real(z) - GROUND_FLOOR) * k


def arrays(records, builds):
    """({name: array}, [sheets], counts). builds: {id: {"ground": z of the pavement, "top": z of the roof}}"""
    verts, uv, rgb, mat, tile, joint, arts, quads, lit = [], [], [], [], [], [], {}, [], []
    for ident, r in records.items():
        solid, mine = front_record.build(r)
        ground, up = builds[ident]["ground"], lifted(r, builds[ident]["top"] - builds[ident]["ground"])
        ux, uy = ((r["b"][k] - r["a"][k]) / r["length"] for k in (0, 1))
        place = lambda p: (r["a"][0] + ux * p[0] + uy * p[2], r["a"][1] + uy * p[0] - ux * p[2], ground + up(p[1]))  # noqa: E731
        for m, c, pts, st, t in solid.faces:
            verts += [place(p) for p in pts]
            uv += st
            rgb.append(c)
            mat.append(front_record.MATERIALS.index(m))
            tile.append(t[:2] if t else (0, 0))
            joint.append(t[2:5] if t and len(t) > 4 else (130, 128, 122))
        arts.update({k: signart.draw(a, w, h, PX) for k, (a, w, h) in mine.items()})
        quads += [(n, [place(p) for p in pts], glow) for n, pts, glow in solid.arts]
    sheets, where = signart.pack(arts) if arts else ([], {})
    out = {"v": np.array(verts, float).reshape(-1, 3), "uv": np.array(uv, np.float32).reshape(-1, 2), "rgb": linear(np.array(rgb, float).reshape(-1, 3)).astype(np.float32),
           "mat": np.array(mat, np.int32), "tile": np.array(tile, np.float32).reshape(-1, 2), "joint": linear(np.array(joint, float).reshape(-1, 3)).astype(np.float32),
           "sign_v": np.array([q[1] for q in quads], float).reshape(-1, 3), "sign_sheet": np.array([where[q[0]][0] for q in quads], np.int32), "sign_lit": np.array([q[2] for q in quads], bool),
           "sign_uv": np.array([[(u0, v0), (u1, v0), (u1, v1), (u0, v1)] for _, u0, v0, u1, v1 in (where[q[0]] for q in quads)], np.float32).reshape(-1, 2)}
    return out, sheets, {"fronts": len(records), "parts": sum(len(r["parts"]) for r in records.values()), "signs": len(arts), "faces": len(mat), "sheets": len(sheets)}


def walk(records, longest=200.0, step=10.0):
    """[(x, y)] down the middle of the street between the two rows of recorded fronts, where most signs are; None
    without two rows. Every point is as far from the fronts on the left as from those on the right."""
    if len(records) < 4:
        return None
    mid = np.array([((r["a"][0] + r["b"][0]) / 2, (r["a"][1] + r["b"][1]) / 2) for r in records.values()])
    out, signs = np.array([outward(r) for r in records.values()]), np.array([len(r["signs"]) for r in records.values()])
    axis = np.linalg.svd(mid - mid.mean(0))[2][0]
    side = np.array([-axis[1], axis[0]])
    t, off, left = (mid - mid.mean(0)) @ axis, (mid - mid.mean(0)) @ side, out @ side < 0
    if left.all() or not left.any():
        return None
    at = np.arange(max(t[left].min(), t[~left].min()), min(t[left].max(), t[~left].max()), step)
    rows = []
    for row in (left, ~left):
        k = np.argsort(t[row])
        rows.append(np.interp(at, t[row][k], off[row][k]))
    middle = (rows[0] + rows[1]) / 2
    n = min(len(at), int(longest / step) + 1)
    if n < 4:
        return None
    first = max(range(len(at) - n + 1), key=lambda i: signs[(t >= at[i]) & (t <= at[i + n - 1])].sum())
    middle = np.convolve(np.pad(middle, 2, mode="edge"), np.ones(5) / 5, "valid")[first:first + n]
    return [tuple(mid.mean(0) + axis * a + side * m) for a, m in zip(at[first:first + n], middle)]


def outward(r):
    ux, uy = ((r["b"][k] - r["a"][k]) / math.dist(r["a"], r["b"]) for k in (0, 1))
    return uy, -ux
