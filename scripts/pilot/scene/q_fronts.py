"""Moves the wall parts of the owner's earlier model (q_extract.py) onto the walls of this one, wall by wall.

Only walls whose look was made up by facade.py until now are dressed; fronts read from a video stay as they are. The
earlier model was made at low accuracy, so places and sizes are rough: everything from it is marked `q_model`.
"""
import json
import math
import random
from collections import Counter, defaultdict

import numpy as np
import shapely
from shapely.geometry import LineString

from pilot.scene import facade

NEAR, TURN, COVER = 2.2, math.cos(math.radians(14)), 0.6  # m between the walls, angle, share of our wall that must be covered
LOOSE = {"plant", "bush", "tree0", "tree1", "dome", "drum"}   # plants and goods are not built, see docs/09
BLANK_BOARDS = {"#c8372d", "#e0a526", "#2f6fb0", "#2f8f5b", "#f0efe9", "#d9662b", "#7a3b8f", "#e9e4d2", "#16455e"}  # boards without a name, put there by chance
SKINS = ("tileV", "mosaic", "brick", "metal", "plaster")


def rgb(text):
    return tuple(int(text[i:i + 2], 16) for i in (1, 3, 5)) if len(text) == 7 else tuple(17 * int(c, 16) for c in text[1:4])


class Side:
    """One wall of the earlier model with its parts: rows of (type, along, out, height, width, tall, deep, colour)."""

    def __init__(self, a, b, unit):
        self.a, self.b, self.unit, self.length = a, b, unit, math.dist(a, b)
        self.u = ((b[0] - a[0]) / self.length, (b[1] - a[1]) / self.length)
        self.parts, self.signs = [], []

    def local(self, x, y):
        dx, dy = x - self.a[0], y - self.a[1]
        return dx * self.u[0] + dy * self.u[1], dx * self.u[1] - dy * self.u[0]


def read(folder, shift):
    """[Side] of all units, in scene coordinates; empty without the file."""
    file, out = folder / "parts.json", []
    if not file.exists():
        return out
    dx, dy = shift
    for unit in json.loads(file.read_text())["units"]:
        p = [(x + dx, y + dy) for x, y in unit["p"]]
        skins = Counter(q[1] for q in unit["parts"] if q[0] == "wall" and q[1] in SKINS)
        tones = Counter()
        for q in unit["parts"]:
            if q[0] == "wall" and q[1] in SKINS and q[7] - q[6] > 2:
                tones[q[8]] += math.dist(q[2:4], q[4:6])
        about = {"colour": tones.most_common(1)[0][0] if tones else None, "id": unit["i"], "height": unit["H"], "skin": skins.most_common(1)[0][0] if skins else None, "arcade": bool(unit["a"]) or bool(unit["shop"] and unit["shop"]["back"] != "post"),
                 "depth": (unit["shop"] or {}).get("depth", 3.0), "shop_edges": (unit["shop"] or {}).get("edges", []), "facing": unit.get("d")}
        sides = [Side(a, b, about) for a, b in zip(p, p[1:] + p[:1]) if math.dist(a, b) > 0.3]
        for s, k in zip(sides, [k for k, (a, b) in enumerate(zip(p, p[1:] + p[:1])) if math.dist(a, b) > 0.3]):
            s.index = k
        for q in unit["parts"]:
            if q[0] == "put" and q[1] not in LOOSE:
                _, kind, x, y, z, yaw, w, h, d, c = q
                c0, s0 = math.cos(yaw), math.sin(yaw)
                best = None
                for s in sides:
                    along = c0 * s.u[0] + s0 * s.u[1]
                    if along < 0.99:
                        continue
                    u, v = s.local(x + dx, y + dy)
                    if -0.6 < u < s.length + 0.6 and -4.4 < v < 2.6 and (best is None or abs(v) < abs(best[2])):
                        best = (s, u, v)
                if best:
                    best[0].parts.append((kind, best[1], best[2], z, w, h, d, c))
            elif q[0] == "tri":
                pts = np.array(q[2:11]).reshape(3, 3) + (dx, dy, 0)
                mid, best = pts.mean(0), None
                for s in sides:
                    u, v = s.local(mid[0], mid[1])
                    if -1 < u < s.length + 1 and -4.4 < v < 3 and (best is None or abs(v) < abs(best[1])):
                        best = (s, v)
                if best:
                    local = [(*best[0].local(x, y), z) for x, y, z in pts]
                    best[0].signs.append((q[1], local, np.array(q[11:17]).reshape(3, 2)))
        out += sides
    return out


class Lender:
    def __init__(self, sides):
        self.sides = [s for s in sides if s.parts]
        self.tree = shapely.STRtree([LineString([s.a, s.b]) for s in self.sides])
        self.signs, self.count = [], Counter()

    def beside(self, a, b):
        """[(side, place of its start along a-b)] of the walls that are the wall a-b in the earlier model."""
        length = math.dist(a, b)
        u, out = ((b[0] - a[0]) / length, (b[1] - a[1]) / length), []
        for i in self.tree.query(LineString([a, b]), predicate="dwithin", distance=NEAR):
            s = self.sides[i]
            if s.u[0] * u[0] + s.u[1] * u[1] < TURN:
                continue
            m = ((s.a[0] + s.b[0]) / 2 - a[0], (s.a[1] + s.b[1]) / 2 - a[1])
            at, off = m[0] * u[0] + m[1] * u[1], m[0] * u[1] - m[1] * u[0]
            lap = min(length, at + s.length / 2) - max(0, at - s.length / 2)
            if abs(off) <= NEAR and lap > 0.5 * min(length, s.length):
                out.append((s, at - s.length / 2))
        return out

    def arcades(self, outline):
        """Walls of an outline where the earlier model has a covered walkway: [(a, b, outward normal)]"""
        ring, out = list(shapely.geometry.polygon.orient(outline).exterior.coords), []
        for a, b in zip(ring, ring[1:]):
            length = math.dist(a, b)
            if length < 3:
                continue
            good = sum(min(s.length, length) for s, _ in self.beside(a, b) if s.unit["arcade"] and (s.index in s.unit["shop_edges"] or any(p[2] < -1.5 and p[3] < 1 for p in s.parts)))
            if good > COVER * length:
                out.append((a, b, ((b[1] - a[1]) / length, (a[0] - b[0]) / length)))
        return out

    def dress(self, rows, e, base, ident):
        """Puts the parts for the wall e on the list `rows` and returns the height up to which there are windows; None: nothing known."""
        length = math.dist(e["a"], e["b"])
        found = [] if e["above"] > 1 else [(s, at) for s, at in self.beside(e["a"], e["b"]) if 0.62 < (e["top"] - 3.2) / max(s.unit["height"] - 3.2, 0.5) < 1.6 or abs(e["top"] - s.unit["height"]) < 1.2]
        covered = np.zeros(max(1, round(length * 4)), bool)
        for s, at in found:
            covered[max(0, round(at * 4)):max(0, round((at + s.length) * 4))] = True
        if covered.mean() < COVER:
            return None
        wall, dice = facade.Wall(rows, e["a"], e["b"], base), random.Random(f"q{ident}{e['a']}")
        taken, first = np.zeros(len(covered), bool), len(rows)
        for s, at in sorted(found, key=lambda f: -f[0].length):
            span = slice(max(0, round(at * 4)), max(0, round((at + s.length) * 4)))
            if taken[span].mean() > 0.5:
                continue  # the same wall twice
            taken[span] = True
            k = min(1.6, max(0.62, (e["top"] - 3.2) / max(s.unit["height"] - 3.2, 0.5))) if s.unit["height"] > 4.5 else 1.0

            def level(z):
                return z if z < 3.2 else 3.2 + (z - 3.2) * k
            panes = [p[2] + p[6] / 2 for p in s.parts if p[0] == "glass" and p[2] > -0.6]
            lift = min(0.3, max(0.0, 0.03 - float(np.percentile(panes, 10)))) if panes else 0.0  # panes set into the wall come to its face
            for kind, u, v, z, w, h, d, c in s.parts:
                u, z0, z1 = u + at, level(z), level(z + h)
                inner = v < -0.6 and z < 3.6
                if inner and e["arcade"]:
                    v = max(v, -e["arcade"] + 0.06)
                elif v < -0.6:  # a shop or a storey behind the outline, where our body is solid: flat on the wall, in the same order
                    v, d = 0.05 + 0.08 * max(0.0, min(1.0, (v + (s.unit["depth"] if inner else 1.5) + 0.6) / 0.8)), min(d, 0.05)
                else:
                    v += lift
                front = v + (d if kind in ("cage", "awn") else d / 2)
                if z0 > e["top"] - 0.15 or front < 0.005 and not (inner and e["arcade"]) or kind == "box" and c in BLANK_BOARDS and z > 2.4 and h > 0.7:
                    continue
                u0, u1, z1 = max(0.0, u - w / 2), min(length, u + w / 2), min(z1, e["top"] + 1.0)
                if u1 - u0 < 0.02:
                    continue
                self.part(wall, dice, kind, u0, u1, max(z0, 0.02), z1, v - d / 2, v + d / 2, v, d, rgb(c))
            for sheet, pts, uv in s.signs:
                p = np.array([(u + at, v + lift + 0.01 if v >= -0.6 or e["arcade"] else 0.17, level(z)) for u, v, z in pts])
                if p[:, 2].max() < e["top"] + 3 and p[:, 0].min() > -1.2 and p[:, 0].max() < length + 1.2:
                    x = wall.a[0] + p[:, 0] * wall.u[0] + p[:, 1] * wall.u[1]
                    y = wall.a[1] + p[:, 0] * wall.u[1] - p[:, 1] * wall.u[0]
                    self.signs.append((sheet, np.column_stack([x, y, base + p[:, 2]]), uv))
        self.count["walls"] += 1
        pane = facade.MATERIALS.index("glass")
        return max((r[9] for r in rows[first:] if r[0] == pane), default=0.0)

    @staticmethod
    def part(wall, dice, kind, u0, u1, z0, z1, w0, w1, v, d, c):
        if kind == "glass":
            wall.box("glass", u0, u1, z0, z1, max(w0, 0.0) if v > -0.6 else w0, w1, (255, 255, 255), cell=dice.randrange(64))
        elif kind in ("frame", "sframe"):
            t, mid = min(0.05, (u1 - u0) / 8), (u0 + u1) / 2
            for a, b, p, q in ((u0, u1, z0, z0 + t), (u0, u1, z1 - t, z1), (u0, u0 + t, z0 + t, z1 - t), (u1 - t, u1, z0 + t, z1 - t), (mid - t / 2, mid + t / 2, z0 + t, z1 - t)):
                wall.box("frame", a, b, p, q, w1, w1, c)  # without depth: only the front is drawn
        elif kind == "cage":
            wall.box("cage", u0, u1, z0, z1, v, v + d, c)
        elif kind == "awn":
            wall.box("sheet", u0, u1, z1 - 0.03, z1, v, v + d, c, drop=(z1 - z0) * 0.9)
        elif kind == "ac":
            wall.box("ac", u0, u1, z0, z1, w0, w1, c)
        elif kind == "rail":
            wall.box("cage", u0, u1, z0, z1, w0, w1, c)
        elif kind == "cyl":
            wall.box("pipe", u0, u1, z0, z1, w0, w1, c)
        elif kind == "box":
            wall.box("ledge", u0, u1, z0, z1, w0, w1, c)


def skins(shapes, sides, what="skin"):
    """{building id: surface, or "colour"} from the longest walls of the earlier model beside each outline."""
    lines = [s for s in sides if s.unit[what]]
    tree, out = shapely.STRtree([LineString([s.a, s.b]) for s in lines]), {}
    for ident, g in shapes:
        votes, inner = defaultdict(float), g.buffer(0.8)
        for i in tree.query(g):
            votes[lines[i].unit[what]] += inner.intersection(LineString([lines[i].a, lines[i].b])).length
        if votes and max(votes.values()) > 0.3 * g.exterior.length:
            out[ident] = max(votes, key=votes.get)
    return out


def add_signs(table, images, signs, folder):
    """Appends the lettered boards to the arrays of front_mesh.arrays; returns the further sheets [(number, file)]."""
    sheets = sorted({s for s, _, _ in signs})
    if not sheets:
        return []
    first = len(images)
    v = np.array([p[[0, 1, 2, 2]] for _, p, _ in signs]).reshape(-1, 3)
    uv = np.array([q[[0, 1, 2, 2]] for _, _, q in signs], np.float32).reshape(-1, 2)
    table["sign_v"] = np.concatenate([table["sign_v"], v])
    table["sign_uv"] = np.concatenate([table["sign_uv"], uv])
    table["sign_sheet"] = np.concatenate([table["sign_sheet"], np.array([first + sheets.index(s) for s, _, _ in signs], np.int32)])
    table["sign_lit"] = np.concatenate([table["sign_lit"], np.zeros(len(signs), bool)])
    return [(first + i, folder / f"{s}.png") for i, s in enumerate(sheets)]
