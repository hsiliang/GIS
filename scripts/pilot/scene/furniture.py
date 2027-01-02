"""Street furniture as plain parts: tubes, boxes and plates. Heights were measured in the walk video against the placed
cameras (docs/06): lamp 7.8 m high and 1.7 m out, arms of signals 4 m, pedestrian heads 2.9 m, signs on posts from 1.8 m.
"""
import math

from . import plates

LAMP_H, LAMP_OUT, LAMP_R = 7.8, 1.7, 0.085
LANE_LAMP_H, LANE_OUT = 5.8, 1.4        # on a power pole: assumed
BAND = (1.2, 2.0)                       # yellow and black sheet round the posts
SIGN_LOW, GAP = 1.8, 0.05
PED_LOW, PED_H, PED_W = 2.9, 0.68, 0.36
POST_R = 0.03                           # sign post 6 cm, assumed


class Parts:
    def __init__(self):
        self.tubes, self.boxes, self.plates = [], [], []

    def tube(self, a, b, r, mat="mast"):
        self.tubes.append([*map(float, a), *map(float, b), float(r), mat])

    def box(self, at, towards, w, h, d, mat):
        self.boxes.append([*map(float, at), *map(float, towards), w, h, d, mat])

    def plate(self, at, towards, face):
        w, h = plates.size(face)
        self.plates.append([*map(float, at), *map(float, towards), w, h, face])

    def post(self, x, y, z, top, r, band=True):
        self.tube((x, y, z - 0.2), (x, y, z + top), r)
        if band:
            self.band((x, y), z, r)

    def band(self, at, z, r=0.10):
        self.tube((*at, z + BAND[0]), (*at, z + BAND[1]), r * 1.12 + 0.005, "band")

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

    def sign(self, t, z):
        """Faces one below the other on a post, or side by side on an arm over the road."""
        (x, y), (tx, ty) = t["at"], t["towards"]
        if t.get("arm"):
            lx, ly = ty * t["side"], -tx * t["side"]
            self.post(x, y, z, 6.0, 0.09)
            for h in (5.25, 5.85):
                self.tube((x, y, z + h), (x + lx * t["arm"], y + ly * t["arm"], z + h), 0.045)
            far = t["arm"] - 0.1
            for f in t["plates"]:
                w, _ = plates.size(f)
                far -= w / 2
                self.plate((x + lx * far + tx * 0.08, y + ly * far + ty * 0.08, z + 5.55), (tx, ty), f)
                far -= w / 2 + GAP
            return
        sizes = [plates.size(f) for f in t["plates"]]
        tall = sum(h for _, h in sizes) + GAP * (len(sizes) - 1)
        if not t.get("on"):
            self.post(x, y, z, SIGN_LOW + tall + 0.05, POST_R, band=False)
        if t.get("on") == "arm":
            lx, ly = ty * t["side"], -tx * t["side"]
            self.plate((x + lx * 1.55 + tx * 0.1, y + ly * 1.55 + ty * 0.1, z + 5.45), (tx, ty), t["plates"][0])
            return
        top = SIGN_LOW + tall
        for f, (_, h) in zip(t["plates"], sizes):
            d = 0.14 if t.get("on") else POST_R + 0.012
            self.plate((x + tx * d, y + ty * d, z + top - h / 2), (tx, ty), f)
            top -= h + GAP

    def walker_light(self, at, z, towards, go, post=True):
        (x, y), (tx, ty) = at, towards
        if post:
            self.post(x, y, z, PED_LOW + PED_H + 0.05, 0.055, band=False)
        self.box((x + tx * 0.18, y + ty * 0.18, z + PED_LOW + PED_H / 2), towards, PED_W, PED_H, 0.18, "green_box")
        self.plate((x + tx * 0.278, y + ty * 0.278, z + PED_LOW + PED_H / 2), towards, "ped_go" if go else "ped_stop")

    def done(self, file):
        """The parts as plain lists; writes the sheet of faces."""
        cells, cols, rows = plates.sheet([p[7] for p in self.plates] or ["bus"], file)
        return {"tubes": self.tubes, "boxes": self.boxes, "plates": [[*p[:7], cells[p[7]]] for p in self.plates], "sheet": [cols, rows]}
