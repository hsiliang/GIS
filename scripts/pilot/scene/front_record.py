"""A building front as it was read from the videos (one JSON file per building, private) -> solid parts.

Frame of a wall: u along the wall from its left end as seen from the street, z up from the pavement, w outwards from the
face of the wall (negative: behind it, as in an arcade); metres. docs/09-front-records.md describes the file.
Everything becomes flat four-sided faces with a colour, a material and, for signs, a place on a sheet of drawn signs.
"""
import math

from . import signart

MATERIALS = ("paint", "tile", "brick", "stone", "concrete", "metal", "sheet", "plastic", "wood", "glass", "glass_dark", "glass_frosted", "glass_mirror", "light", "dark", "cloth", "clear_plastic")
GLASS = {"clear": "glass", "dark": "glass_dark", "frosted": "glass_frosted", "mirror": "glass_mirror"}
FORMS = ("board", "fin", "panel", "letters")
SEEN = ("seen", "partly", "inferred")


def rgb(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


class Solid:
    """Collects faces: (material, colour, [four (u, z, w)], [four (s, t)] in metres or sheet places, extra)."""

    def __init__(self):
        self.faces, self.arts = [], []

    def quad(self, mat, colour, pts, uv=None, tile=None):
        if mat not in MATERIALS:
            raise ValueError(f"material {mat}")
        if tile and len(tile) == 2:
            tile = [*tile, 130, 128, 122]  # joints of plain mortar
        if uv is None:
            a, b, d = pts[0], pts[1], pts[3]
            uv = [(0, 0), (math.dist(a, b), 0), (math.dist(a, b), math.dist(a, d)), (0, math.dist(a, d))]
        self.faces.append((mat, rgb(colour) if isinstance(colour, str) else colour, pts, uv, tile))

    def box(self, mat, colour, u0, u1, z0, z1, w0, w1, tile=None, back=False):
        if u1 - u0 < 1e-4 or z1 - z0 < 1e-4:
            return
        uv = lambda a0, a1, b0, b1: [(a0, b0), (a1, b0), (a1, b1), (a0, b1)]  # noqa: E731
        q = self.quad
        q(mat, colour, [(u0, z0, w1), (u1, z0, w1), (u1, z1, w1), (u0, z1, w1)], uv(u0, u1, z0, z1), tile)
        q(mat, colour, [(u1, z0, w1), (u1, z0, w0), (u1, z1, w0), (u1, z1, w1)], uv(0, w1 - w0, z0, z1), tile)
        q(mat, colour, [(u0, z0, w0), (u0, z0, w1), (u0, z1, w1), (u0, z1, w0)], uv(0, w1 - w0, z0, z1), tile)
        q(mat, colour, [(u0, z1, w1), (u1, z1, w1), (u1, z1, w0), (u0, z1, w0)], uv(u0, u1, 0, w1 - w0), tile)
        q(mat, colour, [(u0, z0, w0), (u1, z0, w0), (u1, z0, w1), (u0, z0, w1)], uv(u0, u1, 0, w1 - w0), tile)
        if back:
            q(mat, colour, [(u1, z0, w0), (u0, z0, w0), (u0, z1, w0), (u1, z1, w0)], uv(u0, u1, z0, z1), tile)

    def rod(self, colour, p, q, r, mat="metal", sides=6):
        """Round bar between two points (u, z, w)."""
        d = [b - a for a, b in zip(p, q)]
        n = math.sqrt(sum(x * x for x in d))
        if n < 1e-4:
            return
        d = [x / n for x in d]
        ref = (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0)
        a = (d[1] * ref[2] - d[2] * ref[1], d[2] * ref[0] - d[0] * ref[2], d[0] * ref[1] - d[1] * ref[0])
        m = math.sqrt(sum(x * x for x in a))
        a = [x / m for x in a]
        b = (d[1] * a[2] - d[2] * a[1], d[2] * a[0] - d[0] * a[2], d[0] * a[1] - d[1] * a[0])
        ring = [[r * (math.cos(t) * a[k] + math.sin(t) * b[k]) for k in range(3)] for t in (2 * math.pi * i / sides for i in range(sides))]
        for i in range(sides):
            e, f = ring[i], ring[(i + 1) % sides]
            self.quad(mat, colour, [tuple(p[k] + f[k] for k in range(3)), tuple(p[k] + e[k] for k in range(3)), tuple(q[k] + e[k] for k in range(3)), tuple(q[k] + f[k] for k in range(3))])

    def disc(self, colour, u, z, w, r, mat="metal", sides=14):
        """Flat disc that looks outwards, as four-sided slices."""
        ring = [(u + r * math.cos(t), z + r * math.sin(t), w) for t in (2 * math.pi * i / sides for i in range(sides))]
        for i in range(1, sides // 2):
            self.quad(mat, colour, [ring[i], ring[i - 1], ring[-i], ring[-i - 1]][::-1])


def _span(p, least=0.02):
    u0, u1, z0, z1 = (float(p[k]) for k in ("u0", "u1", "z0", "z1"))
    if u1 - u0 < least or z1 - z0 < least:
        raise ValueError(f"empty part {p}")
    return u0, u1, z0, z1


def part_box(s, p):
    w = p.get("w", 0.0)
    s.box(p.get("material", "paint"), p["colour"], *_span(p, 0.005), w + p.get("w0", 0.0), w + p.get("w1", 0.1), p.get("tile"), back=p.get("back", False))


def part_window(s, p):
    """Frame, sliding panes, transom. recess: how deep the glass sits behind the wall face."""
    u0, u1, z0, z1 = _span(p)
    w, frame, t = p.get("w", 0.0), p.get("frame", "#b4b6b8"), p.get("frame_width", 0.05)
    out = 0.05 - p.get("recess", 0.0)
    glass = GLASS[p.get("glass", "dark")]
    s.box(glass, p.get("tint", "#ffffff"), u0, u1, z0, z1, w - 0.02, w + 0.015)
    for a, b, c, d in ((u0 - 0, u0 + t, z0, z1), (u1 - t, u1, z0, z1), (u0, u1, z1 - t, z1), (u0, u1, z0, z0 + t)):
        s.box("metal", frame, a, b, c, d, w, w + max(0.03, out))
    for z in p.get("transoms", []):
        s.box("metal", frame, u0, u1, z - t / 2, z + t / 2, w, w + 0.045)
    cuts = p.get("mullions") or [u0 + (u1 - u0) * i / p.get("panes", 2) for i in range(1, p.get("panes", 2))]
    for i, u in enumerate(cuts):
        s.box("metal", frame, u - t * 0.45, u + t * 0.45, z0, z1, w, w + (0.045 if i % 2 else 0.035))
    if p.get("curtain"):
        a, b = p.get("curtain_span", [0.0, 1.0])
        s.box("cloth", p["curtain"], u0 + (u1 - u0) * a, u0 + (u1 - u0) * b, z0 + t, z1 - t, w + 0.014, w + 0.0165)
    if p.get("sill"):
        s.box("concrete", p["sill"] if isinstance(p["sill"], str) else "#a8a6a0", u0 - 0.06, u1 + 0.06, z0 - 0.08, z0, w, w + 0.10)
    if p.get("hood"):
        s.box("concrete", p.get("hood_colour", "#a8a6a0"), u0 - 0.1, u1 + 0.1, z1 + 0.05, z1 + 0.13, w, w + float(p["hood"]))


def part_cage(s, p):
    """Window guard. pattern: bars, grid, diamond, bars_rail (bars with cross rails); depth 0.03 lies flat on the wall."""
    u0, u1, z0, z1 = _span(p)
    w, c, d, step = p.get("w", 0.0), p.get("colour", "#d8d8d4"), p.get("depth", 0.5), p.get("pitch", 0.12)
    r, pattern = p.get("bar", 0.007), p.get("pattern", "bars")
    far = w + d
    frame = [((u0, z, far), (u1, z, far)) for z in (z0, z1)] + [((u, z0, far), (u, z1, far)) for u in (u0, u1)]
    if d > 0.08:
        frame += [((u, z, w), (u, z, far)) for u in (u0, u1) for z in (z0, z1)]
    for a, b in frame:
        s.rod(c, a, b, 0.014, sides=4)
    for z in p.get("rails", [z0 + (z1 - z0) * k / 4 for k in (1, 2, 3)] if pattern in ("bars", "bars_rail") else []):
        s.rod(c, (u0, z, far), (u1, z, far), r, sides=4)
    n = max(1, round((u1 - u0) / step))
    if pattern in ("bars", "bars_rail", "grid"):
        for i in range(1, n):
            u = u0 + (u1 - u0) * i / n
            s.rod(c, (u, z0, far), (u, z1, far), r, sides=4)
    if pattern == "grid":
        m = max(1, round((z1 - z0) / step))
        for i in range(1, m):
            z = z0 + (z1 - z0) * i / m
            s.rod(c, (u0, z, far), (u1, z, far), r, sides=4)
    if pattern == "diamond":
        big, h = max(step, 0.08) * 1.4, z1 - z0
        k = u0 - h
        while k < u1:
            for sign in (1, -1):
                a, b = max(k, u0), min(k + h, u1)
                if b > a:
                    za, zb = (z0 + a - k, z0 + b - k) if sign > 0 else (z1 - (a - k), z1 - (b - k))
                    s.rod(c, (a, za, far), (b, zb, far), r, sides=4)
            k += big
    if d > 0.08:
        k = max(1, round(d / step))
        for u in (u0, u1):
            for i in range(1, k):
                s.rod(c, (u, z0, w + d * i / k), (u, z1, w + d * i / k), r, sides=4)
        for i in range(1, max(2, round((u1 - u0) / 0.25))):  # floor of the guard
            u = u0 + (u1 - u0) * i / max(2, round((u1 - u0) / 0.25))
            s.rod(c, (u, z0, w), (u, z0, far), r, sides=4)
    if p.get("roof"):
        s.quad("sheet", p["roof"], [(u0 - 0.06, z1 + 0.03, far + 0.12), (u1 + 0.06, z1 + 0.03, far + 0.12), (u1 + 0.06, z1 + 0.18, w), (u0 - 0.06, z1 + 0.18, w)])


def part_railing(s, p):
    """Balcony or roof railing with uprights and rails in the plane w; ends: also along the sides back to the wall."""
    u0, u1, z0, z1 = _span(p)
    c, w, r, step = p.get("colour", "#e6e6e2"), p.get("w", 0.0), p.get("bar", 0.009), p.get("pitch", 0.12)
    for z in [z0, z1, *p.get("rails", [])]:
        s.rod(c, (u0, z, w), (u1, z, w), max(r, 0.016), sides=6)
    n = max(1, round((u1 - u0) / step))
    for i in range(n + 1):
        u = u0 + (u1 - u0) * i / n
        s.rod(c, (u, z0, w), (u, z1, w), r, sides=4)
    for u in (u0, u1) if p.get("ends") else ():
        for z in (z0, z1):
            s.rod(c, (u, z, 0.0), (u, z, w), 0.016, sides=6)


def part_balcony(s, p):
    """Slab and solid parapet standing out of the wall; z0..z1 is the parapet, the slab is under it."""
    u0, u1, z0, z1 = _span(p)
    d, c, m = p.get("depth", 1.0), p["colour"], p.get("material", "paint")
    t = p.get("tile")
    s.box(m, c, u0, u1, z0 - 0.15, z0, 0.0, d, t)
    s.box(m, c, u0, u1, z0, z1, d - 0.12, d, t, back=True)
    for a, b in ((u0, u0 + 0.12), (u1 - 0.12, u1)):
        s.box(m, c, a, b, z0, z1, 0.0, d - 0.12, t, back=True)


def part_awning(s, p):
    """Sloping roof over a front: from z1 at the wall down to z0 at its edge. stripes: second colour."""
    u0, u1, z0, z1 = float(p["u0"]), float(p["u1"]), float(p["z0"]), float(p["z1"])
    w, d, m = p.get("w", 0.0), p.get("depth", 1.0), p.get("material", "sheet")
    colours = [p["colour"], *([p["stripes"]] if p.get("stripes") else [])]
    n = max(1, round((u1 - u0) / p.get("stripe", 0.25))) if len(colours) > 1 else 1
    for i in range(n):
        a, b, c = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n, colours[i % len(colours)]
        s.quad(m, c, [(a, z0, w + d), (b, z0, w + d), (b, z1, w), (a, z1, w)])
        s.quad(m, c, [(b, z0 - 0.02, w + d), (a, z0 - 0.02, w + d), (a, z1 - 0.02, w), (b, z1 - 0.02, w)])
        if p.get("valance"):
            s.box(m, c, a, b, z0 - p["valance"], z0, w + d - 0.01, w + d)
    for u in (u0 + 0.05, u1 - 0.05):
        s.rod("#8c8e8e", (u, z0 - 0.04, w + d), (u, z1 - 0.04, w), 0.015)


def part_ac(s, p):
    """Outdoor unit: case, round grille with blades, feet or a rack."""
    u, z, b, h, d = float(p["u0"]), float(p["z0"]), p.get("wide", 0.8), p.get("tall", 0.56), p.get("deep", 0.3)
    w, c = p.get("w", 0.0) + 0.10, p.get("colour", "#dcdad2")
    s.box("plastic", c, u, u + b, z, z + h, w, w + d, back=True)
    fans = p.get("fans", 1)
    for k in range(fans):
        cz, r = z + h * (k + 0.5) / fans, min(b * 0.36, h / fans * 0.42)
        cu = u + b * 0.40
        s.disc("#2c2e2e", cu, cz, w + d + 0.004, r, "dark")
        for q in (1.0, 0.78, 0.56, 0.34, 0.14):
            pts = [(cu + r * q * math.cos(t), cz + r * q * math.sin(t), w + d + 0.014) for t in (math.pi * i / 6 for i in range(13))]
            for e, f in zip(pts, pts[1:]):
                s.rod(c, e, f, 0.005, "plastic", 3)
        for i in range(6):
            t = math.pi * i / 3
            s.rod(c, (cu, cz, w + d + 0.014), (cu + r * math.cos(t), cz + r * math.sin(t), w + d + 0.014), 0.004, "plastic", 3)
    s.box("plastic", "#c4c2ba", u + b * 0.82, u + b * 0.97, z + h * 0.15, z + h * 0.85, w + d, w + d + 0.01)
    for a in (u + 0.1, u + b - 0.14):
        s.box("metal", "#8c8e8e", a, a + 0.04, z - 0.05, z, w - 0.10, w + d)
    if p.get("rack"):
        part_cage(s, {"u0": u - 0.08, "u1": u + b + 0.08, "z0": z - 0.06, "z1": z + h + 0.1, "w": p.get("w", 0.0), "depth": d + 0.22, "colour": p["rack"], "pattern": "bars", "pitch": 0.13, "rails": []})
    s.rod("#e4e2da", (u + b * 0.9, z + 0.1, w), (u + b * 0.9, z - 0.35, w - 0.07), 0.018, "plastic")


def part_shutter(s, p):
    """Rolling shutter with real slats; open: share rolled up; box: height of the case above."""
    u0, u1, z0, z1 = _span(p)
    w, c, slat = p.get("w", 0.0), p.get("colour", "#a8aaa8"), p.get("slat", 0.08)
    low = z0 + (z1 - z0) * p.get("open", 0.0)
    if p.get("open"):
        s.quad("dark", "#101010", [(u0, z0, w - 0.02), (u1, z0, w - 0.02), (u1, low, w - 0.02), (u0, low, w - 0.02)])
    n = max(1, round((z1 - low) / slat))
    for i in range(n if z1 - low > 0.05 else 0):
        a, b = low + (z1 - low) * i / n, low + (z1 - low) * (i + 1) / n
        m = a + (b - a) * 0.55
        s.quad("metal", c, [(u0, a, w + 0.005), (u1, a, w + 0.005), (u1, m, w + 0.022), (u0, m, w + 0.022)])
        s.quad("metal", c, [(u0, m, w + 0.022), (u1, m, w + 0.022), (u1, b, w + 0.005), (u0, b, w + 0.005)])
    for a in (u0 - 0.05, u1):
        s.box("metal", p.get("rail", "#8c8e8e"), a, a + 0.05, z0, z1, w, w + 0.06)
    if p.get("box", 0.3):
        s.box("metal", p.get("box_colour", c), u0 - 0.05, u1 + 0.05, z1, z1 + p.get("box", 0.3), w, w + p.get("box_depth", 0.3))


def part_door(s, p):
    """style: glass (framed), metal, wood, gate (bars)."""
    u0, u1, z0, z1 = _span(p)
    w, style, c = p.get("w", 0.0), p.get("style", "metal"), p.get("colour", "#8a8c8c")
    n = p.get("leaves", 1)
    if style == "gate":
        part_cage(s, {**p, "depth": 0.04, "pattern": p.get("pattern", "bars")})
        return
    for i in range(n):
        a, b = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
        if style == "glass":
            s.box(GLASS[p.get("glass", "clear")], "#ffffff", a, b, z0, z1, w - 0.01, w + 0.01)
            t = p.get("frame_width", 0.06)
            for e in ((a, a + t, z0, z1), (b - t, b, z0, z1), (a, b, z1 - t, z1), (a, b, z0, z0 + 1.6 * t)):
                s.box("metal", c, *e, w, w + 0.04)
            s.rod("#c8caca", (b - 0.14, z0 + 0.8, w + 0.07), (b - 0.14, z0 + 1.3, w + 0.07), 0.013)
        else:
            s.box("wood" if style == "wood" else "metal", c, a + 0.01, b - 0.01, z0, z1, w, w + 0.05)
            for e in p.get("panels", [[0.15, 0.85, 0.08, 0.45], [0.15, 0.85, 0.55, 0.93]]):
                s.box("wood" if style == "wood" else "metal", c, a + (b - a) * e[0], a + (b - a) * e[1], z0 + (z1 - z0) * e[2], z0 + (z1 - z0) * e[3], w + 0.05, w + 0.065)
            s.rod("#c8caca", (b - 0.1, z0 + 1.0, w + 0.05), (b - 0.1, z0 + 1.0, w + 0.11), 0.022)
    for e in ((u0 - 0.05, u0, z0, z1 + 0.05), (u1, u1 + 0.05, z0, z1 + 0.05), (u0, u1, z1, z1 + 0.05)):
        s.box("metal", p.get("jamb", c), *e, w, w + 0.07)


def part_pipe(s, p):
    """points: [[u, z], ...]; at distance w from the wall."""
    w, r = p.get("w", 0.0) + p.get("r", 0.04) + 0.02, p.get("r", 0.04)
    for a, b in zip(p["points"], p["points"][1:]):
        s.rod(p.get("colour", "#b8b8b4"), (*a, w), (*b, w), r, p.get("material", "plastic"), 8)


def part_case(s, p):
    """Box fixed to the wall: letter box, meter, switch box, fire hydrant case, ATM, camera, lamp."""
    u0, u1, z0, z1 = _span(p)
    w, d, c = p.get("w", 0.0), p.get("depth", 0.12), p["colour"]
    what = p.get("what", "switch")
    s.box(p.get("material", "metal"), c, u0, u1, z0, z1, w, w + d)
    f, b, h = w + d, u1 - u0, z1 - z0
    if what == "letter":
        n = p.get("count", 1)
        for i in range(n):
            a = u0 + b * i / n
            s.box("dark", "#141414", a + b / n * 0.15, a + b / n * 0.85, z1 - h * 0.22, z1 - h * 0.14, f, f + 0.002)
            s.box("metal", c, a + b / n * 0.08, a + b / n * 0.92, z0 + h * 0.06, z0 + h * 0.62, f, f + 0.008)
    elif what == "meter":
        s.disc("#e8e8e4", (u0 + u1) / 2, z0 + h * 0.62, f + 0.02, min(b, h) * 0.34, "glass_frosted")
    elif what == "atm":
        s.box("glass_dark", "#ffffff", u0 + b * 0.25, u0 + b * 0.75, z0 + h * 0.58, z0 + h * 0.76, f, f + 0.01)
        s.box("metal", "#b8babc", u0 + b * 0.25, u0 + b * 0.75, z0 + h * 0.46, z0 + h * 0.50, f, f + 0.14)
        for k in (0.40, 0.34):
            s.box("dark", "#101010", u0 + b * 0.3, u0 + b * 0.7, z0 + h * k, z0 + h * (k + 0.015), f, f + 0.006)
    elif what == "lamp":
        s.box("light", p.get("glow", "#fff4dc"), u0 + b * 0.1, u1 - b * 0.1, z0 + h * 0.1, z1 - h * 0.1, f, f + 0.01)
    elif what in ("switch", "vent"):
        for i in range(6 if what == "vent" else 1):
            z = z0 + h * (0.15 + 0.13 * i)
            s.box("dark", "#1c1c1c", u0 + b * 0.15, u1 - b * 0.15, z, z + 0.012, f, f + 0.002)


def part_column(s, p):
    """Arcade column: face at w, going back by depth."""
    u0, u1, z0, z1 = _span(p)
    s.box(p.get("material", "tile"), p["colour"], u0, u1, z0, z1, p.get("w", 0.0) - p.get("depth", 0.6), p.get("w", 0.0) + 0.02, p.get("tile"), back=True)


def part_steps(s, p):
    """Steps from the pavement up to z1, going back from w1."""
    n, h = p.get("count", 1), float(p["z1"])
    for i in range(n):
        s.box(p.get("material", "stone"), p.get("colour", "#9a9892"), p["u0"], p["u1"], h * i / n, h * (i + 1) / n, p.get("w0", 0.0), p["w1"] - (p["w1"] - p.get("w0", 0.0)) * i / n)


def part_tank(s, p):
    """Steel water tank on the roof: standing cylinder with a dome, or lying. w negative: behind the front."""
    u, z, w, r, h = float(p["u0"]), float(p["z0"]), p.get("w", -1.5), p.get("r", 0.5), p.get("tall", 1.4)
    c = p.get("colour", "#c8caca")
    s.rod(c, (u, z + 0.5, w), (u, z + 0.5 + h, w), r, sides=18)
    for k in range(3):
        a, b = math.pi / 2 * k / 3, math.pi / 2 * (k + 1) / 3
        za, zb, ra, rb = (z + 0.5 + h + 0.35 * r * math.sin(a), z + 0.5 + h + 0.35 * r * math.sin(b), r * math.cos(a), r * math.cos(b))
        for i in range(18):
            t, q = 2 * math.pi * i / 18, 2 * math.pi * (i + 1) / 18
            s.quad("metal", c, [(u + ra * math.cos(t), za, w - ra * math.sin(t)), (u + ra * math.cos(q), za, w - ra * math.sin(q)), (u + rb * math.cos(q), zb, w - rb * math.sin(q)), (u + rb * math.cos(t), zb, w - rb * math.sin(t))])
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        s.rod("#70706c", (u + a * r * 0.65, z, w + b * r * 0.65), (u + a * r * 0.65, z + 0.5, w + b * r * 0.65), 0.03)


PARTS = {k[5:]: v for k, v in list(globals().items()) if k.startswith("part_")}


def disc_art(art, wide, high):
    """Is this the drawing of a round sign: nothing behind a circle that fills it?"""
    ground, first = art.get("ground"), (art.get("ops") or [{}])[0]
    clear = not ground or isinstance(ground, str) and len(ground) == 9 and ground.endswith("00")
    return clear and abs(wide - high) < 0.1 * high and first.get("op") == "ellipse" and min(first.get("w", 0), first.get("h", 0)) > 85 * min(wide, high)


def add_sign(s, g, name):
    """Body, drawn faces and brackets of one sign. Forms: board (flat on the wall), fin (stands out, both sides drawn),
    panel (thin sheet or film), letters (drawn on nothing: the art's ground is left open)."""
    z0, z1, side, form = float(g["z0"]), float(g["z1"]), g.get("side", "#c8c8c4"), g["form"]
    w = g.get("w", 0.0)
    if form == "fin":
        u, t, a, b = float(g["u"]), g.get("thick", 0.25) / 2, w + g.get("out0", 0.15), w + float(g["out1"])
        if disc_art(g["art"], b - a, z1 - z0):
            s.rod(side, (u - t, (z0 + z1) / 2, (a + b) / 2), (u + t, (z0 + z1) / 2, (a + b) / 2), min(b - a, z1 - z0) / 2 * 0.985, "plastic", 28)
        elif t > 0.01:
            s.box("plastic", side, u - t, u + t, z0, z1, a, b, back=True)
        # left face is read from the left: outer edge on its left
        s.arts.append((name, [(u - t - 0.004, z0, a), (u - t - 0.004, z0, b), (u - t - 0.004, z1, b), (u - t - 0.004, z1, a)], g.get("lit", False)))
        s.arts.append((name, [(u + t + 0.004, z0, b), (u + t + 0.004, z0, a), (u + t + 0.004, z1, a), (u + t + 0.004, z1, b)], g.get("lit", False)))
        for z in (z0 + 0.15 * (z1 - z0), z1 - 0.15 * (z1 - z0)):
            s.rod("#6c6e6e", (u, z, w), (u, z, a), 0.025, sides=4)
        return b - a, z1 - z0
    u0, u1 = float(g["u0"]), float(g["u1"])
    d = {"board": 0.18, "panel": 0.02, "letters": 0.05}[form]
    a, b = w + g.get("out0", 0.0), w + g.get("out1", g.get("out0", 0.0) + d)
    if form != "letters":
        s.box("plastic" if form == "board" else "metal", side, u0, u1, z0, z1, a, b)
    lean = g.get("lean", 0.0)  # upper edge further out than the lower one
    s.arts.append((name, [(u0, z0, b + 0.004), (u1, z0, b + 0.004), (u1, z1, b + 0.004 + lean), (u0, z1, b + 0.004 + lean)], g.get("lit", False)))
    return u1 - u0, z1 - z0


def real_height(record, z):
    """Height above the pavement: the ruled captures may be off by some tenths, "fit" puts that right."""
    f = record.get("fit", {})
    return (z - f.get("ground", 0.0)) * f.get("scale", 1.0)


def step(record):
    """(ruled height, distance): from that height up the wall stands back from the street by that distance."""
    m, f = record.get("massing", {}), record.get("fit", {})
    if not m.get("set_back"):
        return math.inf, 0.0
    return m["street_top"] / f.get("scale", 1.0) + f.get("ground", 0.0), float(m["set_back"])


def split(f, cut, back):
    """A piece of wall face as one piece, or as the lower one and the one that stands back."""
    if f["z1"] <= cut + 0.05:
        return [f]
    upper = {**f, "z0": max(f["z0"], cut), "w": f.get("w", 0.0) - back}
    return [{**f, "z1": cut}, upper] if f["z0"] < cut - 0.05 else [upper]


def recess(record, top):
    """(depth, height) of the opening behind the ground floor wall: the arcade, deep enough for every door, window
    and shutter that stands in it; None if all of the ground floor is flush."""
    low = [p for p in record.get("parts", []) if p["kind"] in ("door", "window", "shutter") and p["z0"] < 1.5 and p.get("w", 0.0) < -0.05]
    a = record.get("arcade") or {}
    depth = max([a.get("depth", 0.0), *(0.05 - p["w"] for p in low)])
    if depth < 0.1:
        return None
    head = a.get("head") or (max(p["z1"] + p.get("box", 0.0) for p in low) + 0.1 if low and not a else None)
    return depth, min(real_height(record, head) if head else 3.3, top - 0.25)


def build(record):
    """(Solid, {art name: (art, width, height)}), in the heights of the ruled captures; see real_height."""
    s, arts = Solid(), {}
    cut, back = step(record)
    for k, f in ((k, g) for k, f in enumerate(record.get("surface", [])) for g in split(f, cut, back)):
        s.box(f["material"], f["colour"], f["u0"], f["u1"], f["z0"], f["z1"], f.get("w", 0.0) - 0.02, f.get("w", 0.0) + 0.006 + 0.002 * k, f.get("tile") and [*f["tile"], *rgb(f.get("joint", "#8c8a84"))])
    for p in record.get("parts", []):
        n = len(s.faces)
        PARTS[p["kind"]](s, p)
        if not p.get("front") and min((q[1] for f in s.faces[n:] for q in f[2]), default=-math.inf) >= cut - 0.1:
            s.faces[n:] = [(m, c, [(u, z, w - back) for u, z, w in pts], *rest) for m, c, pts, *rest in s.faces[n:]]
    for k, g in enumerate(record.get("signs", [])):
        name = f"{record['building']}:{record.get('wall', 0)}:{k}"
        arts[name] = (g["art"], *add_sign(s, g, name))
    return s, arts


def problems(record, length, height):
    """What is wrong with a record, in words. length, height: of the wall on the map."""
    out = []
    for key in ("building", "captures", "surface", "parts", "signs"):
        if key not in record:
            out.append(f"{key} is missing")
    for where in ("surface", "parts", "signs"):
        for i, p in enumerate(record.get(where, [])):
            tag = f"{where}[{i}] {p.get('kind', p.get('form', ''))}"
            if p.get("seen") not in SEEN:
                out.append(f"{tag}: seen must be one of {SEEN}")
            if where == "parts" and p.get("kind") not in PARTS:
                out.append(f"{tag}: unknown kind")
            if where == "signs" and (p.get("form") not in FORMS or "art" not in p or "text" not in p):
                out.append(f"{tag}: needs form, art and text")
            if "u0" in p and "u1" in p and not (-1.0 <= p["u0"] < p["u1"] <= length + 1.0):
                out.append(f"{tag}: u {p['u0']}..{p['u1']} outside the wall 0..{length:.2f}")
            if "z1" in p and p["z1"] > height + 6:
                out.append(f"{tag}: z1 {p['z1']} far above the roof {height:.1f}")
            for o in p["art"].get("ops", []) if isinstance(p.get("art"), dict) else []:
                if o.get("op") == "text" and o.get("font", "hei") not in signart.FONTS:
                    out.append(f"{tag}: unknown font {o['font']}")
    m = record.get("massing", {})
    if m and (m.get("seen") not in SEEN or not ("top" in m or m.get("set_back", 0) > 0 and m.get("street_top", 0) > 2)):
        out.append("massing: needs seen, and top or set_back with street_top")
    if not out:
        try:
            build(record)
        except (KeyError, ValueError, TypeError, IndexError) as e:
            out.append(f"cannot be built: {type(e).__name__} {e}")
    return out
