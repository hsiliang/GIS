"""Where traffic signals stand. That a junction has signals is open data (OpenStreetMap); where the poles are is a rule:
across the junction, seen from each stop line, a mast arm on the right-hand kerb and a post on the left-hand kerb
(article 221 wants a face at the far left). Sizes: data/standards/tw_traffic_signals.json."""
import math

import numpy as np
from shapely.geometry import LineString, Point

from ..common import standards


def edge(start, side, road, most=18.0, step=0.25):
    """First point off the road when walking from `start` in direction `side`, or None."""
    for s in np.arange(0, most, step):
        p = Point(start[0] + side[0] * s, start[1] + side[1] * s)
        if not road.contains(p):
            return s
    return None


def place(approaches, road, solid, table=None):
    """approaches: [{"middle", "direction" (of the traffic), "junction" (x, y)}] -> list of poles.

    Pole: {"at", "arm": None or [x, y] of its end, "height" of the heads' underside, "heads": [{"at", "face", "code"}],
    "group": which traffic stream}. road, solid: prepared geometries (road surface, buildings)."""
    t = table or standards.load("traffic_signals")
    high, low = t["mounting"]["mast_arm"]["typical"], t["mounting"]["post"]["typical"]
    longest = t["assumed_geometry"]["arm_length"]["max"]
    out = []
    for a in approaches:
        ux, uy = a["direction"]
        mx, my = a["middle"]
        across = (a["junction"][0] - mx) * ux + (a["junction"][1] - my) * uy
        far = min(max(2 * across, 12.0), 36.0)
        axis = int(round(math.degrees(math.atan2(uy, ux)) / 90)) % 2
        for side, (sx, sy) in (("right", (uy, -ux)), ("left", (-uy, ux))):
            for extra in (0, 2, 4, -2, -4, 6, 8, -6):
                start = (mx + ux * (far + extra), my + uy * (far + extra))
                if not road.contains(Point(start)):
                    continue
                s = edge(start, (sx, sy), road)
                if s is None:
                    continue
                at = (start[0] + sx * (s + 0.5), start[1] + sy * (s + 0.5))
                if solid.intersects(Point(at).buffer(0.35)) or road.intersects(Point(at).buffer(0.2)):
                    continue
                if any(math.dist(at, p["at"]) < 2.0 and p["face"] == side for p in out):
                    break
                arm = min(longest, max(3.0, s * 0.55)) if side == "right" else 0.0
                end = (at[0] - sx * arm, at[1] - sy * arm)
                if arm and solid.intersects(LineString([at, end]).buffer(0.3)):
                    continue
                head = (at[0] - sx * (arm - 0.7), at[1] - sy * (arm - 0.7)) if arm else (at[0] - ux * 0.25, at[1] - uy * 0.25)
                out.append({"at": at, "arm": end if arm else None, "face": side, "group": axis, "heads": [
                    {"at": head, "towards": (-ux, -uy), "code": "vehicle_3h" if arm else "vehicle_3v", "bottom": high if arm else low}]})
                break
    return out
