"""Task T17 as far as data alone allows: floors to height, permits to buildings, ground level.

Every height says how it was obtained:
  permit       the height in the building-permit record of the same address (an official figure)
  osm          a height tag in OpenStreetMap
  from_floors  the usual height for that many floors, taken from permits of the same city
  neighbours   no floors known: median of the joined buildings
  default      nothing known
Only a survey or reconstruction would be "measured"; none of these is.
"""
import csv
import io
import math
import re
import statistics
import zipfile

import numpy as np

ADDRESS = re.compile(r"(?:區|市|^)(?:[^\d路街區市]{1,4}[里理])?(?:\d+鄰)?([^\d區市里鄰]+?[路街](?:[一二三四五六七八九十]段)?)"
                     r"(?:(\d+)巷)?(?:(\d+)弄)?(\d+)(?:[-之](\d+))?號")
_WIDE = str.maketrans("０１２３４５６７８９－", "0123456789-")
FACTORY = re.compile("廠|倉|工業")


def number(text):
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def parse_address(text):
    """(street with section, lane, alley, number, sub-number) or None."""
    # The section is written both as 2段 and as 二段; street names on maps use the second form.
    text = re.sub(r"(?<=[路街])([1-9])段", lambda m: "一二三四五六七八九"[int(m[1]) - 1] + "段", text.translate(_WIDE))
    m = ADDRESS.search(text)
    return m.groups() if m else None


def permit_date(text):
    """'1150105' or '112/01/11' (Republic of China years) -> '2026-01-05'"""
    d = re.sub(r"\D", "", text or "")
    if len(d) not in (6, 7):
        return None
    y, m, day = int(d[:-4]) + 1911, int(d[-4:-2]), int(d[-2:])
    return f"{y}-{m:02d}-{day:02d}" if 1 <= m <= 12 and 1 <= day <= 31 else None


def usable(row, lowest=2.5, highest=8.0):
    """(floors, height) if the record is plausible. Some rows hold a floor area or 0 instead of floors."""
    f, h = number(row["number_of_stories"]), number(row["building_height"])
    if f is None or h is None or f != int(f) or f > 60:
        return None
    top = 14.0 if f == 1 else highest
    return (int(f), h) if lowest <= h / f <= top else None


class FloorHeights:
    """Usual building height per number of floors, for homes and shops, and for factories."""

    def __init__(self, rows, least=20):
        self.tables = {}
        for kind in ("general", "metal"):
            by = {}
            for r in rows:
                if bool(FACTORY.search(r["use_of_buildings"])) == (kind == "metal") and (u := usable(r)):
                    by.setdefault(u[0], []).append(u[1])
            table = {f: (statistics.median(v), *np.percentile(v, [10, 90]).tolist(), len(v))
                     for f, v in by.items() if len(v) >= least}
            if not table:
                raise ValueError("too few permits to learn floor heights")
            best = 0.0
            for f in sorted(table):  # more floors are never lower
                best = max(best, table[f][0])
                table[f] = (best, *table[f][1:])
            self.tables[kind] = table

    def estimate(self, floors, structure):
        """(height, 10th percentile, 90th percentile)"""
        t = self.tables["metal" if structure == "metal" else "general"]
        if floors in t:
            return t[floors][:3]
        known = sorted(t)
        if floors < known[0] or floors > known[-1]:
            k = known[0] if floors < known[0] else known[-1]
            return tuple(v * floors / k for v in t[k][:3])
        return tuple(float(np.interp(floors, known, [t[k][i] for k in known])) for i in range(3))


def match_permits(rows, labels, streets, find_building, max_street_m=40):
    """Join permits to buildings through house-number labels.

    labels:  [(number, sub, Point)]     streets: {full street name: [LineString]}
    find_building(Point) -> building label or None
    A permit is used only if its address leads to exactly one building. The street of a label is the
    nearest named one, so the same number on two streets is not mixed up.
    """
    out, reasons = {}, {}
    names = sorted(streets)

    def nearest_street(p):
        best = min(((min(g.distance(p) for g in streets[n]), n) for n in names), default=None)
        return best[1] if best and best[0] <= max_street_m else None

    at = {}
    for num, sub, p in labels:
        s = nearest_street(p)
        if s:
            at.setdefault((s, num, sub), []).append(p)
    for i, r in enumerate(rows):
        a = parse_address(r["house_address"])
        u = usable(r)
        if a is None or u is None:
            reasons[i] = "no_address" if a is None else "no_height"
            continue
        street = a[0] + (f"{a[1]}巷" if a[1] else "") + (f"{a[2]}弄" if a[2] else "")
        if street not in streets:
            reasons[i] = "street_not_here"
            continue
        found = {b for p in at.get((street, a[3], a[4]), []) if (b := find_building(p)) is not None}
        if len(found) != 1:
            reasons[i] = "no_label" if not found else "several_buildings"
            continue
        b = found.pop()
        rec = {"row": i, "floors": u[0], "height": u[1], "date": permit_date(r["date_licensing"])}
        if b not in out or (rec["date"] or "") > (out[b]["date"] or ""):
            out[b] = rec
        reasons[i] = "matched"
    return out, reasons


class Ground:
    """20 m terrain grid, corrected towards the spot heights of the 1/1000 map."""

    def __init__(self, dem_zip, bounds, offset, margin=60):
        x0, y0, x1, y1 = bounds[0] + offset[0] - margin, bounds[1] + offset[1] - margin, \
            bounds[2] + offset[0] + margin, bounds[3] + offset[1] + margin
        pts = []
        with zipfile.ZipFile(dem_zip) as z:
            for name in sorted(n for n in z.namelist() if n.endswith(".hdr")):
                head = z.read(name).decode("latin1").split()
                # Header: ... pixel size twice, rows, columns, then the north-west corner.
                i = next((k for k in range(len(head) - 6) if head[k] == head[k + 1] == "20"), None)
                if i is None:
                    continue
                size = 5000
                west, north = float(head[i + 5]), float(head[i + 6])
                if west > x1 or west + size < x0 or north < y0 or north - size < y1 - (y1 - y0) - size:
                    continue
                a = np.loadtxt(io.BytesIO(z.read(name[:-3] + "grd")))
                pts.append(a[(a[:, 0] >= x0) & (a[:, 0] <= x1) & (a[:, 1] >= y0) & (a[:, 1] <= y1) & (a[:, 2] > -50)])
        self.points = np.vstack(pts) if pts else np.empty((0, 3))
        if not len(self.points):
            raise ValueError("the terrain file does not cover the pilot")
        self.points[:, 0] -= offset[0]
        self.points[:, 1] -= offset[1]
        self.spots = np.empty((0, 3))

    @staticmethod
    def _weighted(points, x, y, count, power=2.0):
        d2 = (points[:, 0] - x) ** 2 + (points[:, 1] - y) ** 2
        k = np.argsort(d2)[:count]
        w = 1 / (d2[k] + 1.0) ** (power / 2)
        return float((points[k, 2] * w).sum() / w.sum())

    def dem(self, x, y):
        return self._weighted(self.points, x, y, 4)

    def use_spots(self, spots, tolerance=2.5):
        """Take the spot heights that agree with the terrain; return the others (decks, dykes, misreadings)."""
        good, other = [], []
        for s in spots:
            diff = s["z"] - self.dem(s["x"], s["y"])
            (good if abs(diff) <= tolerance else other).append((s["x"], s["y"], diff, s["z"]))
        self.spots = np.array([g[:3] for g in good]).reshape(-1, 3)
        return other

    def at(self, x, y, reach=80):
        """(height, True if a spot height is near)"""
        z = self.dem(x, y)
        if len(self.spots):
            near = self.spots[np.hypot(self.spots[:, 0] - x, self.spots[:, 1] - y) < reach]
            if len(near):
                return z + self._weighted(near, x, y, 4), True
        return z, False
