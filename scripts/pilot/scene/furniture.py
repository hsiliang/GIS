"""Street furniture as plain parts: tubes, boxes, slabs, visors and faces. Heights were measured in the walk video against the
placed cameras (docs/06): lamp 7.8 m high and 1.7 m out, arms of signals at 5.6 m, pedestrian heads from 2.9 m, signs on posts from 1.8 m.

Parts.done() gives: tubes [a, b, radius, material]; boxes [centre, towards, w, h, d, material]; outlines (polygons in metres, x to
the right of the reader, y up); slabs [centre of the front, towards, outline, thickness, material]; visors [centre of the lens,
towards, radius]; faces [{outline, uv, glow}]; plates [centre of the front, towards, face]. "towards" is where the reader stands.
"""
import math

import numpy as np

from . import plates

LAMP_H, LAMP_OUT, LAMP_R = 7.8, 1.7, 0.085
LANE_LAMP_H, LANE_OUT = 5.8, 1.4        # on a power pole: assumed
BAND = (1.2, 2.0)                       # yellow and black sheet round signal poles and lamps
MAST_BAND = (1.2, 2.45)
SIGN_BAND = (0.35, 1.35)                # and round sign posts
SIGN_LOW, GAP = 1.8, 0.01
THICK = 0.0033                          # aluminium plate 0.326 cm, 交通工程手冊
PED_LOW, PED, PED_D = 2.9, 0.36, 0.20   # pedestrian head: two square boxes, one above the other
LENS, CELL, HEAD_D = 0.30, 0.37, 0.15   # lens 30 cm (article 200); three cells in one housing
POST_R, NAME_R = 0.03, 0.05            # galvanised sign post; stainless post of the lane plates
ARM_H = 5.6


def half_width(outline, y):
    """Half the width of a plate at height y over its middle, so that nothing behind it sticks out."""
    a, b = np.asarray(outline), np.roll(outline, -1, axis=0)
    cut = (a[:, 1] - y) * (b[:, 1] - y) <= 0
    a, b = a[cut], b[cut]
    flat = np.abs(a[:, 1] - b[:, 1]) < 1e-9
    t = np.where(flat, 0, (y - a[:, 1]) / np.where(flat, 1, b[:, 1] - a[:, 1]))
    return float(np.abs(a[:, 0] + t * (b[:, 0] - a[:, 0])).max())


class Parts:
    def __init__(self):
        self.tubes, self.boxes, self.slabs, self.visors, self.plates, self.outlines = [], [], [], [], [], []

    # plain parts
    def tube(self, a, b, r, mat="mast"):
        self.tubes.append([*map(float, a), *map(float, b), float(r), mat])

    def box(self, at, towards, w, h, d, mat):
        self.boxes.append([*map(float, at), *map(float, towards), w, h, d, mat])

    def slab(self, at, towards, outline, thick, mat):
        row = np.round(np.asarray(outline, float), 5).tolist()
        if row not in self.outlines:
            self.outlines.append(row)
        self.slabs.append([*map(float, at), *map(float, towards), self.outlines.index(row), float(thick), mat])

    def plate(self, at, towards, face, back="aluminium"):
        """A sign: printed front, its edge and a bare back of its true shape."""
        self.plates.append([*map(float, at), *map(float, towards), face])
        if back:
            self.slab(at, towards, plates.outline(face), THICK, back)

    def post(self, x, y, z, top, r, band=True, mat="mast", cap=None, foot=True):
        self.tube((x, y, z - 0.2), (x, y, z + top), r, mat)
        if cap:
            self.tube((x, y, z + top), (x, y, z + top + 0.03), r * 1.12, cap)
        if foot:            # flange with four bolts
            wide = r * 4.4
            self.box((x, y, z + 0.008), (1, 0), wide, 0.016, wide, "steel")
            for i in range(4):
                a = math.pi / 4 + i * math.pi / 2
                px, py = x + wide * 0.6 * math.cos(a), y + wide * 0.6 * math.sin(a)
                self.tube((px, py, z + 0.01), (px, py, z + 0.045), 0.009, "steel")
        if band:
            self.band((x, y), z, r, band if isinstance(band, tuple) else BAND)

    def band(self, at, z, r=0.10, span=BAND):
        self.tube((*at, z + span[0]), (*at, z + span[1]), r + 0.004, "band")

    # lamps
    def street_lamp(self, at, z, over):
        (x, y), (ux, uy) = at, over
        self.post(x, y, z, LAMP_H - 1.0, LAMP_R)
        bow = [(LAMP_OUT * (1 - math.cos(a)), LAMP_H - 1.0 + 0.9 * math.sin(a)) for a in (i * math.pi / 2 / 5 for i in range(6))]
        for (r0, h0), (r1, h1) in zip(bow, bow[1:]):
            self.tube((x + ux * r0, y + uy * r0, z + h0), (x + ux * r1, y + uy * r1, z + h1), 0.04)
        self.box((x + ux * (LAMP_OUT + 0.25), y + uy * (LAMP_OUT + 0.25), z + LAMP_H - 0.1), over, 0.26, 0.09, 0.62, "head")

    def lane_lamp(self, at, z, over):
        (x, y), (ux, uy) = at, over
        self.tube((x, y, z + LANE_LAMP_H - 0.5), (x + ux * LANE_OUT, y + uy * LANE_OUT, z + LANE_LAMP_H), 0.028)
        self.box((x + ux * (LANE_OUT + 0.2), y + uy * (LANE_OUT + 0.2), z + LANE_LAMP_H), over, 0.2, 0.08, 0.5, "head")

    # signs
    def on_post(self, at, z, towards, face, post, r):
        """A plate before a post, or beside it if `at` is off its axis: two channels behind it, each with a clamp round the post."""
        (tx, ty), (w, h) = towards, plates.size(face)
        rx, ry = -ty, tx
        off = (at[0] - post[0]) * rx + (at[1] - post[1]) * ry
        self.plate((at[0], at[1], z), towards, face)
        beside = abs(off) > w / 2
        for k in ((-0.28, 0.28) if h > 0.3 else (0,)):
            hz = z + k * h
            half = min(w * 0.3, 0.9 * half_width(plates.outline(face), k * h))
            lo, hi = (min(off - half, 0), max(off + half, 0)) if beside else (off - half, off + half)
            d = r + 0.012
            mid = (lo + hi) / 2
            self.box((post[0] + rx * mid + tx * d, post[1] + ry * mid + ty * d, hz), towards, hi - lo, 0.03, 0.02, "steel")
            self.tube((*post, hz - 0.018), (*post, hz + 0.018), r + 0.006, "steel")
            self.box((post[0] - tx * (r + 0.012), post[1] - ty * (r + 0.012), hz), towards, 0.05, 0.03, 0.022, "steel")

    def front(self, post, r, towards, off=0.0):
        tx, ty = towards
        d = r + 0.026
        return post[0] + tx * d - ty * off, post[1] + ty * d + tx * off

    def sign(self, t, z):
        """t: {"at", "towards", "plates"} and, if it was seen: "z" (middle of the first plate; lower pipe of a truss), "band" [low, high] or null,
        "off" (plate beside the post, metres to the reader's right), "arm" (own truss over the road), "on" (hangs on a signal arm or pole), "board" (LED board of a bus stop)."""
        post, towards = t["at"], t["towards"]
        if t.get("arm"):
            return self.truss(t, z)
        if t.get("on") == "arm":
            return self.on_arm(t, z)
        if t["plates"][0].split(":")[0] == "bus":
            return self.bus_stop(t, z)
        names = t["plates"][0].split(":")[0] in ("name", "lane", "lane_en", "lane_arrow")
        sizes = [plates.size(f) for f in t["plates"]]
        tall = sum(h for _, h in sizes) + GAP * (len(sizes) - 1)
        top = t["z"] + sizes[0][1] / 2 if "z" in t else SIGN_LOW + tall
        emblem = t.get("emblem")
        r = NAME_R if emblem else POST_R
        off = t.get("off", sizes[0][0] / 2 + r + 0.01 if names else 0.0)
        bare = t.get("on") == "signal"
        if not bare:
            band = tuple(t["band"]) if t.get("band") else None if "band" in t or names else SIGN_BAND
            self.post(*post, z, top + (0.10 if emblem else 0.03), r, band=band, mat="stainless" if emblem else "steel", cap="cap")
        r = 0.10 if bare else r
        for f, (w, h) in zip(t["plates"], sizes):
            self.on_post(self.front(post, r, towards, off), z + top - h / 2, towards, f, post, r)
            if names:      # pale rail on top of the plate
                x, y = self.front(post, r, towards, off)
                self.box((x, y, z + top + 0.012), towards, w, 0.024, 0.03, "aluminium")
            top -= h + GAP
        if t.get("runners"):
            self.runners(post, z + t["z"] + sizes[0][1] / 2 + 0.024, towards, r)
        if emblem:
            self.emblem(post, z + t["z"] + sizes[0][1] / 2 + 0.13, towards, r, emblem)

    def emblem(self, post, z, towards, r, words):
        """Round plate of the district on the cap of a stainless post."""
        for h, k in ((0.0, 1.55), (0.03, 1.15), (0.06, 1.3)):
            self.tube((*post, z + h), (*post, z + h + 0.03), r * k, "cap")
        mid, edge = z + 0.09 + plates.size("emblem")[1] / 2, plates.outline("emblem")
        tx, ty = towards
        self.plate((post[0] + tx * 0.02, post[1] + ty * 0.02, mid), towards, f"emblem:{words}", back=None)
        self.plate((post[0] - tx * 0.02, post[1] - ty * 0.02, mid), (-tx, -ty), f"emblem:{words}", back=None)
        self.slab((post[0] + tx * 0.015, post[1] + ty * 0.015, mid), towards, edge, 0.03, "aluminium")

    def runners(self, post, z, towards, r):
        """Blue cut-out figures on the rail; the outline is that of the walker in the signal."""
        tx, ty = towards
        ring = max(plates.loops(plates.official()["walkers"]["walk"]), key=len) * (0.17, -0.17)
        for off in (0.13, 0.22):
            x, y = self.front(post, r, towards, off)
            self.slab((x, y, z + 0.085 * (1 if off < 0.2 else 0.9)), towards, ring * (1 if off < 0.2 else 0.9), 0.004, "blue")

    def on_arm(self, t, z):
        """Plates below each other at "out" metres along the arm of a signal pole; "side" as in street_things.mast."""
        (x, y), (tx, ty) = t["at"], t["towards"]
        lx, ly = ty * t["side"], -tx * t["side"]
        out, mid = t.get("out", 1.7), t.get("z", 5.45)
        at = (x + lx * out + tx * 0.10, y + ly * out + ty * 0.10)
        if t.get("stub"):       # a short arm of its own on the other side of the pole
            self.tube((x, y, z + ARM_H), (x + lx * (out + 0.55), y + ly * (out + 0.55), z + ARM_H), 0.05)
        for i, f in enumerate(t["plates"]):
            w, h = plates.size(f)
            mid -= h / 2 + GAP if i else 0
            self.plate((*at, z + mid), (tx, ty), f)
            for k in (-0.3, 0.3):
                px, py = at[0] - ty * w * k - tx * 0.03, at[1] + tx * w * k - ty * 0.03
                self.box((px, py, z + mid), (tx, ty), 0.04, h * 0.9, 0.025, "steel")
                if not i:
                    self.tube((px - tx * 0.07 - ty * 0.03, py - ty * 0.07 + tx * 0.03, z + ARM_H), (px - tx * 0.07 + ty * 0.03, py - ty * 0.07 - tx * 0.03, z + ARM_H), 0.07, "steel")
            mid -= h / 2

    def truss(self, t, z):
        """Own pole with two pipes over the road and zigzag bars between them; "back": a board that faces the other way."""
        (x, y), (tx, ty) = t["at"], t["towards"]
        lx, ly = ty * t["side"], -tx * t["side"]
        low = t.get("z", 5.0)
        high, r = low + 0.7, 0.045
        on = lambda d, h, f=0.0: (x + lx * d + tx * f, y + ly * d + ty * f, z + h)  # noqa: E731
        self.post(x, y, z, high + 0.2, 0.09, band=False, cap="cap")
        for h in (low, high):
            self.tube(on(0, h), on(t["arm"], h), r, "steel")
            self.tube((x, y, z + h - 0.09), (x, y, z + h + 0.09), 0.10, "steel")
        n = max(2, round(t["arm"] / 0.65))
        for i in range(n):
            a, b = (low, high) if i % 2 else (high, low)
            self.tube(on(t["arm"] * i / n, a), on(t["arm"] * (i + 1) / n, b), 0.02, "steel")
        far = t["arm"] + 0.05
        for f in t["plates"]:
            w, h = plates.size(f)
            far -= w / 2
            self.plate(on(far, (low + high) / 2 + 0.03, 0.12), (tx, ty), f)
            for k in (low, high):
                self.box(on(far, k, 0.075), (tx, ty), w * 0.5, 0.04, 0.06, "steel")
            far -= w / 2 + 0.02
        if t.get("back"):
            w, h = plates.size(t["back"])
            self.plate(on(t["arm"] - w / 2 + 0.45, (low + high) / 2, -0.10), (-tx, -ty), t["back"])
            for k in (-0.38, 0.0, 0.38):
                self.box(on(t["arm"] - w / 2 + 0.45 + k * w, (low + high) / 2, -0.07), (tx, ty), 0.05, h * 0.94, 0.045, "steel")

    def bus_stop(self, t, z):
        """Round post with a plate of route numbers, the name of the stop, the blue bus disc and a drum with timetables; "board": an LED board on its own post."""
        (x, y), (tx, ty) = t["at"], t["towards"]
        rx, ry = -ty, tx
        words = t["plates"][0].partition(":")[2]
        self.post(x, y, z, 2.72, 0.045, band=None, mat="steel", cap="cap")
        side = lambda off, d=0.071: (x + rx * off + tx * d, y + ry * off + ty * d)  # noqa: E731
        for face, off, h in ((f"routes:{words.partition('|')[2]}", -0.07, 2.36), (f"stop_name:{words}", 0.31, 2.20), ("bus", 0.31, 2.65)):
            for s in (1, -1):  # read from both sides
                px, py = x + rx * off * 1 + tx * 0.071 * s, y + ry * off + ty * 0.071 * s
                self.plate((px, py, z + h), (tx * s, ty * s), face)
        self.box((*side(0.12, 0), z + 2.36), (tx, ty), 0.5, 0.03, 0.12, "steel")
        self.box((*side(0.12, 0), z + 2.14), (tx, ty), 0.5, 0.03, 0.12, "steel")
        self.tube((x, y, z + 0.95), (x, y, z + 1.50), 0.13, "steel")
        for h in (0.95, 1.20, 1.49):
            self.tube((x, y, z + h - 0.01), (x, y, z + h + 0.02), 0.138, "cap")
        if t.get("board"):
            bx, by = t["board"]["at"]
            paint, r = t["board"]["paint"], 0.055
            top = t["board"].get("top", 2.9)
            self.post(bx, by, z, top, r, band=None, mat=paint, cap="cap")
            w, h = plates.size("board")
            off, mid = w / 2 + r, top - h / 2 - 0.10
            at = (bx + rx * off, by + ry * off, z + mid)
            self.box(at, (tx, ty), w, h, 0.09, "dark")
            for k in (1, -1):
                self.plate((at[0] + tx * 0.05 * k, at[1] + ty * 0.05 * k, at[2]), (tx * k, ty * k), "board", back=None)
                self.box((at[0], at[1], at[2] + k * (h / 2 + 0.018)), (tx, ty), w + 0.04, 0.036, 0.10, paint)

    # signals
    def head(self, at, towards, lenses, flat=True):
        """Vehicle head: dark housing, three doors with lens and long visor; `at` is the middle of its front."""
        (x, y, z), (tx, ty) = at, towards
        rx, ry = -ty, tx
        long, high = CELL * 3, 0.38
        self.slab(at, towards, plates.rounded(long, high, 0.05) if flat else plates.rounded(high, long, 0.05), HEAD_D, "housing")
        for i, face in enumerate(lenses):
            o = (i - 1) * CELL
            p = (x + rx * o, y + ry * o, z) if flat else (x, y, z - o)
            front = lambda d: (p[0] + tx * d, p[1] + ty * d, p[2])  # noqa: E731
            self.slab(front(0.018), towards, plates.rounded(CELL - 0.012, high - 0.012, 0.045), 0.018, "housing")
            self.plate(front(0.030), towards, face, back=None)
            self.slab(front(0.024), towards, plates.outline(face), 0.01, "housing")
            self.visors.append([*map(float, front(0.018)), *map(float, towards), LENS / 2 + 0.015])

    def signal(self, m):
        """Pole of vector/signals.py: base, arm with a brace, heads at its end."""
        (x, y), z = m["at"], m["z"]
        red = m["group"] == 0
        for h in m["heads"]:
            (hx, hy), towards = h["at"], h["towards"]
            flat = h["code"].endswith("h")
            size = (CELL * 3, 0.38) if flat else (0.38, CELL * 3)
            lenses = ["lens:red", "lens:count-34", "lens:off"] if red else ["lens:off", "lens:off", "lens:green"]
            mid = (hx + towards[0] * 0.2, hy + towards[1] * 0.2, z + h["bottom"] + size[1] / 2)
            self.head(mid, towards, lenses, flat)
            inner = (mid[0] - towards[0] * HEAD_D, mid[1] - towards[1] * HEAD_D)
            if m["arm"]:
                self.tube((*inner, mid[2]), (hx, hy, z + ARM_H), 0.03, "mast")
            else:
                for k in (-0.4, 0.4):
                    self.tube((*inner, mid[2] + k), (x, y, mid[2] + k), 0.022, "housing")
        if not m["arm"]:
            self.post(x, y, z, m["heads"][0]["bottom"] + CELL * 3 + 0.15, 0.07, band=False, cap="cap")
            self.band((x, y), z, 0.07)
            return
        ax, ay = m["arm"]
        n = math.dist((x, y), (ax, ay))
        ux, uy = (ax - x) / n, (ay - y) / n
        on = lambda d, h: (x + ux * d, y + uy * d, z + h)  # noqa: E731
        self.post(x, y, z, ARM_H + 0.35, 0.10, band=MAST_BAND, cap="cap")
        self.tube(on(0, ARM_H), on(n - 0.5, ARM_H), 0.05)
        self.tube((x, y, z + ARM_H - 0.1), (x, y, z + ARM_H + 0.1), 0.115, "steel")
        bow = [(1.15 - 1.05 * math.cos(a), ARM_H - 1.05 + 0.93 * math.sin(a)) for a in np.linspace(0, math.pi / 2, 8)]  # the second pipe bends up from the pole and runs along the arm
        for a, b in zip(bow, [*bow[1:], (min(2.1, n - 0.6), ARM_H - 0.12)]):
            self.tube(on(*a), on(*b), 0.032)
        self.tube((x, y, z + ARM_H - 1.15), (x, y, z + ARM_H - 0.95), 0.112, "steel")
        self.tube(on(2.0, ARM_H - 0.14), on(2.0, ARM_H + 0.06), 0.06, "steel")
        for a in range(4):      # ribs at the foot
            c, s = math.cos(a * math.pi / 2), math.sin(a * math.pi / 2)
            self.box((x + c * 0.14, y + s * 0.14, z + 0.09), (-s, c), 0.10, 0.16, 0.012, "steel")

    def walker_light(self, at, z, towards, go, post=True):
        """Pedestrian signal (article 203): standing red figure above, walking green one below, each in its own box beside the pole."""
        (x, y), (tx, ty) = at, towards
        r = 0.055 if post else 0.10
        if post:
            self.post(x, y, z, PED_LOW + 2 * PED + 0.18, r, band=False, cap="cap")
            self.band((x, y), z, r)
        rx, ry = -ty, tx
        off = r + 0.06 + PED / 2
        px, py = x + rx * off + tx * PED_D / 2, y + ry * off + ty * PED_D / 2
        for i, face in enumerate(("ped:off" if go else "ped:stand", "ped:walk" if go else "ped:off")):
            mid = (px, py, z + PED_LOW + PED * (1.5 - i) + 0.012 * (1 - 2 * i))
            front = lambda d: (mid[0] + tx * d, mid[1] + ty * d, mid[2])  # noqa: E731
            self.slab(front(0), towards, plates.rounded(PED, PED, 0.03), PED_D, "green_box")
            for dx, dz, w, h in ((0, PED / 2 - 0.015, PED, 0.03), (0, 0.015 - PED / 2, PED, 0.03), (PED / 2 - 0.015, 0, 0.03, PED - 0.06), (0.015 - PED / 2, 0, 0.03, PED - 0.06)):
                self.box((mid[0] + rx * dx + tx * 0.012, mid[1] + ry * dx + ty * 0.012, mid[2] + dz), towards, w, h, 0.024, "green_box")
            self.plate(front(0.004), towards, face, back=None)
        for h in (PED_LOW - 0.03, PED_LOW + 2 * PED + 0.03):    # brackets above and below
            self.tube((x, y, z + h), (x + rx * off, y + ry * off, z + h), 0.018, "green_box")
            self.tube((x + rx * off, y + ry * off, z + h - 0.03), (x + rx * off, y + ry * off, z + h + 0.03), 0.03, "green_box")
            self.tube((x, y, z + h - 0.05), (x, y, z + h + 0.05), r + 0.008, "green_box")

    def done(self, file):
        """The parts as plain lists; writes the sheet of faces."""
        names = sorted({p[5] for p in self.plates} or {"bus"})
        uv = plates.sheet(names, file)
        faces = [{"outline": np.round(plates.outline(n), 5).tolist(), "size": plates.size(n), "uv": uv[n], "glow": n.split(":")[0] in ("lens", "ped") and not n.endswith("off")} for n in names]
        at = {n: i for i, n in enumerate(names)}
        return {"tubes": self.tubes, "boxes": self.boxes, "outlines": self.outlines, "slabs": self.slabs, "visors": self.visors, "faces": faces,
                "plates": [[*p[:5], at[p[5]]] for p in self.plates]}
