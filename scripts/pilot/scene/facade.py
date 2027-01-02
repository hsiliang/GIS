"""Windows, shop fronts, signs, air conditioners and the like on the outer walls, as plain boxes.

What is known: the walls, the number of storeys, which walls face a street, where arcades were seen, and the wall
colour of the fronts read from the walk video (footage/fronts.py). Fronts with a record (front_record.py) are not drawn here. What is NOT known is where each window, sign or
air conditioner hangs: they are drawn by chance (fixed per building) with the shares counted on 47 straightened fronts
of one main street. Signs with common trade words can be switched on (INVENTED_SIGNS); real signs come from the records.

Everything is a box in the frame of its wall: u along the wall (left to right from outside), v up, w outwards.
"""
import math
import random

import numpy as np
import shapely

# shares counted by eye on the straightened fronts of the walk
INVENTED_SIGNS = False  # the scene is meant as a record: a house that no video shows gets no sign at all
SHARE = {"board": 0.85, "fin": 0.45, "ac": 0.35, "cage": 0.30}
# wall colours read there (sRGB); used for the buildings that no video shows
WALLS = [(203, 196, 186), (186, 181, 172), (150, 148, 140), (222, 222, 220), (190, 168, 158), (158, 150, 142), (176, 170, 150), (142, 136, 132), (208, 190, 176), (160, 160, 162)]
SHUTTERS = [(150, 152, 152), (120, 128, 132), (176, 174, 166), (96, 116, 130), (140, 130, 112)]
DOORS = [(112, 34, 30), (150, 152, 155), (70, 48, 36), (52, 78, 66)]
SHEETS = [(70, 120, 92), (176, 178, 176), (60, 92, 130), (150, 60, 48)]
WIDE, TALL = 24, 24  # words on the sign sheet, see signs.py
COLUMNS = ("material", "ox", "oy", "ux", "uy", "z", "u0", "u1", "v0", "v1", "w0", "w1", "drop", "r", "g", "b", "cell")
MATERIALS = ("frame", "glass", "ledge", "cage", "ac", "pipe", "shutter", "door", "shopglass", "board", "fin", "sheet", "dark")


def linear(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class Wall:
    """One outer wall: a to b as seen from outside, left to right."""

    def __init__(self, rows, a, b, base):
        self.rows, self.a, self.base, self.signs = rows, a, base, []
        self.length = math.dist(a, b)
        self.u = ((b[0] - a[0]) / self.length, (b[1] - a[1]) / self.length)

    def free(self, u0, u1, v0, v1):
        """No sign hangs in this part of the wall."""
        return all(u1 <= a or u0 >= b or v1 <= c or v0 >= d for a, b, c, d in self.signs)

    def box(self, material, u0, u1, v0, v1, w0, w1, colour=(200, 200, 200), drop=0.0, cell=-1):
        if u1 - u0 > 0.005 and v1 - v0 > 0.005:
            if material in ("board", "fin"):
                self.signs.append((u0, u1, v0, v1))
            self.rows.append((MATERIALS.index(material), *self.a, *self.u, self.base, u0, u1, v0, v1, w0, w1, drop, *colour, cell))


def window(wall, u0, u1, v0, v1, fine, dice, style, w=0.0):
    """Sliding window in an aluminium frame that stands a little before the wall."""
    tone = style["frame"]
    wall.box("glass", u0, u1, v0, v1, w, w + 0.03, (255, 255, 255), cell=dice.randrange(64))
    t = 0.07
    if fine:
        wall.box("frame", u0 - t, u0, v0 - t, v1 + t, w, w + 0.08, tone)
        wall.box("frame", u1, u1 + t, v0 - t, v1 + t, w, w + 0.08, tone)
        wall.box("frame", u0, u1, v1, v1 + t, w, w + 0.08, tone)
        wall.box("frame", u0, u1, v0 - t, v0, w, w + 0.08, tone)
        panes = max(2, round((u1 - u0) / 0.9))
        for i in range(1, panes):
            m = u0 + (u1 - u0) * i / panes
            wall.box("frame", m - 0.025, m + 0.025, v0, v1, w, w + 0.05, tone)
        if style["ledge"]:
            wall.box("ledge", u0 - 0.15, u1 + 0.15, v1 + 0.12, v1 + 0.20, w, w + 0.38, style["wall"])
    else:
        wall.box("frame", (u0 + u1) / 2 - 0.03, (u0 + u1) / 2 + 0.03, v0, v1, w, w + 0.05, tone)
        wall.box("ledge", u0 - 0.08, u1 + 0.08, v0 - 0.14, v0, w, w + 0.10, style["wall"])


def cooler(wall, u, v):
    if not wall.free(u - 0.05, u + 0.87, v - 0.1, v + 0.63):
        return
    wall.box("ac", u, u + 0.82, v, v + 0.58, 0.12, 0.46, (214, 212, 204))
    wall.box("pipe", u + 0.08, u + 0.13, v - 0.06, v, 0.0, 0.46, (120, 120, 120))
    wall.box("pipe", u + 0.69, u + 0.74, v - 0.06, v, 0.0, 0.46, (120, 120, 120))


def style_of(ident, wall_rgb):
    dice = random.Random("style" + ident)
    return {"wall": wall_rgb, "frame": dice.choice([(176, 178, 180), (92, 92, 92), (222, 222, 220), (70, 62, 56)]), "ledge": dice.random() < 0.6,
            "bay": dice.uniform(3.9, 4.9), "share": dice.uniform(0.58, 0.8), "sill": dice.uniform(0.75, 1.0), "head": dice.uniform(0.72, 0.84),
            "cage": dice.random() < SHARE["cage"] * 1.3, "cage_tone": dice.choice([(226, 226, 222), (150, 152, 152), (70, 104, 84)]),
            "ac": dice.uniform(0.3, 1.7) * SHARE["ac"]}


def upper_storeys(wall, style, dice, storeys, storey, first, top, kind, above):
    """Windows of the storeys from `first` on. `above`: height of the house that stands against this wall."""
    fine = top <= 24
    low = storeys <= 7
    if kind == "blank":  # wall at a narrow gap: almost no windows
        for s in range(first, storeys):
            if wall.length > 4 and dice.random() < 0.3 and s * storey > above + 0.5:
                u = dice.uniform(0.8, wall.length - 1.6)
                window(wall, u, u + 0.7, s * storey + 1.3, s * storey + 1.9, False, dice, style)
        return
    bay = style["bay"] if low else 3.3
    n = max(1, round(wall.length / bay))
    bay = wall.length / n
    if bay < 1.7:
        return
    share = style["share"] if kind == "front" else style["share"] * 0.72
    for s in range(first, storeys):
        z = s * storey
        if z < above + 0.3 or z + style["head"] * storey > top - 0.1:
            continue
        for i in range(n):
            m, half = (i + 0.5) * bay, min(bay * share, 3.4) / 2
            u0, u1, v0, v1 = m - half, m + half, z + style["sill"], z + style["head"] * storey
            window(wall, u0, u1, v0, v1, fine, dice, style)
            if fine and style["cage"] and dice.random() < 0.7:
                wall.box("cage", u0 - 0.1, u1 + 0.1, v0 - 0.15, v1 + 0.1, 0.06, 0.55, style["cage_tone"])
                wall.box("sheet", u0 - 0.15, u1 + 0.15, v1 + 0.12, v1 + 0.15, 0.0, 0.72, dice.choice(SHEETS), drop=0.14)
            elif dice.random() < style["ac"] and bay - 2 * half > 0.95 and i < n - 1:
                cooler(wall, m + half + (bay - 2 * half - 0.82) / 2, z + style["sill"])
            elif dice.random() < style["ac"] * 0.6 and v0 - z > 0.72:
                cooler(wall, m - 0.41, v0 - 0.68)


def shop_front(wall, style, dice, head, back, shops, fin_room):
    """Ground floor: shutters or glass for shops, a door and a shutter for homes. `back`: depth of the arcade."""
    n = max(1, round(wall.length / 4.6))
    bay = wall.length / n
    w = -back
    for i in range(n):
        u0, u1 = i * bay + 0.28, (i + 1) * bay - 0.28
        if u1 - u0 < 0.9:
            continue
        top = min(head - 0.35, 3.1)
        shop = dice.random() < shops
        if shop and dice.random() < 0.72:
            wall.box("dark", u0, u1, 0.05, top, w, w + 0.01, (20, 20, 20))
            wall.box("shopglass", u0, u1, 0.12, top, w + 0.01, w + 0.05, (255, 255, 255), cell=dice.randrange(64))
            k = max(2, round((u1 - u0) / 1.2))
            for j in range(k + 1):
                m = u0 + (u1 - u0) * j / k
                wall.box("frame", m - 0.03, m + 0.03, 0.05, top, w + 0.02, w + 0.10, style["frame"])
            wall.box("frame", u0, u1, 2.15, 2.22, w + 0.02, w + 0.10, style["frame"])
        elif shop or u1 - u0 < 2.6:
            wall.box("shutter", u0, u1, 0.03, top, w, w + 0.05, dice.choice(SHUTTERS))
            wall.box("frame", u0, u1, top, top + 0.28, w, w + 0.28, (150, 150, 148))
        else:
            wall.box("door", u0, u0 + 1.0, 0.03, 2.15, w, w + 0.06, dice.choice(DOORS))
            wall.box("frame", u0 - 0.06, u0 + 1.06, 2.15, 2.25, w, w + 0.08, style["frame"])
            wall.box("shutter", u0 + 1.3, u1, 0.03, min(top, 2.75), w, w + 0.05, dice.choice(SHUTTERS))
            wall.box("frame", u0 + 1.3, u1, min(top, 2.75), min(top, 2.75) + 0.25, w, w + 0.25, (150, 150, 148))
            if not back and dice.random() < 0.45:
                wall.box("sheet", u0 - 0.1, u1 + 0.1, top + 0.02, top + 0.05, 0.0, 0.95, dice.choice(SHEETS), drop=0.3)
        if shop and dice.random() < SHARE["board"] and INVENTED_SIGNS:
            v0 = head - 0.15
            wall.box("board", i * bay + 0.12, (i + 1) * bay - 0.12, v0, v0 + min(1.05, bay / 4), 0.0, 0.22, (255, 255, 255), cell=dice.randrange(WIDE))
            if fin_room > v0 + 4.2 and dice.random() < SHARE["fin"]:
                u, tall = (i + dice.choice((0.12, 0.88))) * bay, min(fin_room - v0 - 1.5, dice.uniform(2.6, 3.8))
                low = max(4.6, v0 + 1.35)  # clear height over a road, sign rules article 18
                if low + tall < fin_room:
                    wall.box("fin", u - 0.09, u + 0.09, low, low + tall, 0.25, 0.25 + tall / 4, (255, 255, 255), cell=dice.randrange(TALL))
                    for v in (low + 0.3, low + tall - 0.3):
                        wall.box("pipe", u - 0.02, u + 0.02, v - 0.02, v + 0.02, 0.0, 0.25, (90, 90, 90))


def dress(rows, ident, walls, wall_rgb, base, storeys, storey, top):
    """walls: [{"a", "b", "kind": front | back | blank, "above", "shops", "arcade", "top"}]. Heights count from `base`."""
    style = style_of(ident, wall_rgb)
    for k, e in enumerate(walls):
        dice = random.Random(f"{ident}/{k}")
        wall = Wall(rows, e["a"], e["b"], base)
        here = max(1, min(storeys, round(e["top"] / storey)))
        head = min(3.9, max(3.0, storey))
        ground = e["kind"] == "front" and wall.length > 2.2 and e["above"] < 1
        if ground:
            shop_front(wall, style, dice, head, e["arcade"], e["shops"], e["top"])
        upper_storeys(wall, style, dice, here, storey, 1 if ground or e["kind"] != "back" else 0, e["top"], e["kind"], e["above"])
        if e["kind"] != "blank" and top < 30 and wall.length > 3 and e["above"] < 1 and dice.random() < 0.6:
            u = dice.choice((0.12, wall.length - 0.2))
            wall.box("pipe", u, u + 0.09, 0.2 if not e["arcade"] else head + 0.1, e["top"], 0.02, 0.11, dice.choice([(190, 190, 184), (120, 120, 116), style["wall"]]))


def bare_storeys(rows, ident, wall, wall_rgb, base, storeys, storey, height):
    """Windows for the storeys above `height`, for a wall whose lower part is known from elsewhere."""
    here, first = max(1, min(storeys, round(wall["top"] / storey))), max(1, math.ceil(height / storey - 0.3))
    if here - first >= 2:
        upper_storeys(Wall(rows, wall["a"], wall["b"], base), style_of(ident, wall_rgb), random.Random(f"{ident}/up"), here, storey, first, wall["top"], wall["kind"], wall["above"])


LOWER = 12.0  # m: row houses keep blank party walls above a lower neighbour, towers have windows there


class Around:
    """What stands next to the walls: other houses, roads."""

    def __init__(self, polys, tops, road, streets):
        self.polys, self.tops, self.road = np.array(polys), np.array(tops), road
        self.tree = shapely.STRtree(self.polys)
        self.streets, self.kinds = np.array([g for g, _ in streets]), [k for _, k in streets]
        self.lines = shapely.STRtree(self.streets)
        shapely.prepare(road)

    def walls(self, me, outline, arcades, least=1.3):
        """Outer walls of house number `me` with their kind. arcades: [(a, b, depth)]"""
        ring = shapely.get_coordinates(shapely.geometry.polygon.orient(outline).exterior)
        out = []
        for a, b in zip(ring, ring[1:]):
            length = math.dist(a, b)
            if length < least:
                continue
            n = np.array([b[1] - a[1], a[0] - b[0]]) / length
            m = (a + b) / 2
            steps = np.array([0.4, 1.0, 1.6, 2.4, 3.5, 5.0, 7.0, 9.0, 12.0])
            points = shapely.points(m + n * steps[:, None])
            hit = self.tree.query(points, predicate="intersects")
            hit = hit[:, hit[1] != me]
            # a much lower house hides only the storeys up to its roof; the wall above it looks out freely
            low = self.tops[hit[1]] < self.tops[me] - LOWER
            near = hit[1][(steps[hit[0]] <= 0.4) | (low & (steps[hit[0]] < 1.7))]
            above = float(self.tops[near].max()) if near.size else -99.0
            clear = steps[hit[0][~low].min()] if (~low).any() else 15.0
            on_road = [s for s, p in zip(steps, points) if s < clear and s <= 7 and shapely.intersects(self.road, p)]
            kind = "blank" if clear < 1.7 else "front" if on_road and clear > 2.4 else "back" if clear > 2.4 else "blank"
            shops = 0.0
            if kind == "front":
                k = int(self.lines.nearest(shapely.Point(m + n * (on_road[0] + 2))))
                road_kind = self.kinds[k]
                shops = {"main": 0.95, "street": 0.6}.get(road_kind, 0.14)
            deep = next((d for p, q, d in arcades if math.dist(p, a) + math.dist(q, b) < 0.1 or math.dist(p, b) + math.dist(q, a) < 0.1), 0.0)
            out.append({"a": tuple(a), "b": tuple(b), "kind": kind, "above_z": above, "shops": shops, "arcade": deep})
        return out


CORNERS = {  # seen from outside: lower left, lower right, upper right, upper left, as (u, v, w) choices of 0 or 1
    "front": ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)), "right": ((1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
    "left": ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)), "top": ((0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)),
    "bottom": ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))}
FLAT = ("glass", "dark", "shopglass")       # only the front is ever seen


def meshes(rows):
    """{material: {"v": (n*4, 3), "uv": (n*4, 2), "rgb": (n, 3), "cell": (n,)}} with four corners per face."""
    table, out = np.array(rows, float).reshape(-1, len(COLUMNS)), {}
    for i, name in enumerate(MATERIALS):
        t = table[table[:, 0] == i]
        if not len(t):
            continue
        c = {k: t[:, j] for j, k in enumerate(COLUMNS)}
        vs, uvs, kept = [], [], []
        names = ("front",) if name in FLAT else tuple(CORNERS)
        for side in names:
            u, v, w = (np.stack([np.where(p[k], c[a + "1"], c[a + "0"]) for p in CORNERS[side]], 1) for k, a in enumerate("uvw"))
            v = v - c["drop"][:, None] * np.array([p[2] for p in CORNERS[side]])
            x = c["ox"][:, None] + u * c["ux"][:, None] + w * c["uy"][:, None]
            y = c["oy"][:, None] + u * c["uy"][:, None] - w * c["ux"][:, None]
            wide = (c["w1"] - c["w0"]) if side in ("left", "right") else c["u1"] - c["u0"]
            high = (c["w1"] - c["w0"]) if side in ("top", "bottom") else c["v1"] - c["v0"]
            s, r = np.array([0, 1, 1, 0.0]), np.array([0, 0, 1, 1.0])
            if name in ("board", "fin", "ac"):  # a picture over the whole face
                show = {"board": ("front",), "fin": ("left", "right"), "ac": ("front",)}[name]
                uv = np.stack(np.broadcast_arrays(s[None], r[None]), 2).repeat(len(t), 0) if side in show else np.full((len(t), 4, 2), -1.0)
            else:
                uv = np.stack([wide[:, None] * s, high[:, None] * r], 2)
            keep = (np.abs(wide * high) > 1e-6) | (side == "front")  # parts without depth have no sides
            vs.append(np.stack([x, y, c["z"][:, None] + v], 2)[keep])
            uvs.append(uv[keep])
            kept.append(np.flatnonzero(keep))
        one = np.concatenate(kept)
        out[name] = {"v": np.concatenate(vs).reshape(-1, 3), "uv": np.concatenate(uvs).reshape(-1, 2).astype(np.float32),
                     "rgb": linear(np.stack([c["r"], c["g"], c["b"]], 1))[one].astype(np.float32), "cell": c["cell"][one].astype(np.int16)}
    return out
