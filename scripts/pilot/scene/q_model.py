"""Fill gaps from the owner's earlier stylised model. It was made at low accuracy, so it is never a source of its own:
it only replaces a random choice (wall colour), an assumed roof (no stair house) or a default height, never a value
that a map, a photo or a video gave. Everything taken from it is marked `q_model`.
"""
import json
import math

import shapely
from shapely.affinity import translate
from shapely.geometry import Polygon

from pilot.scene import massing

SAME = 0.6  # share of the joint area that two outlines must have in common to be the same building


def load(root, link, shapes):
    """{building id: unit in scene coordinates}. shapes: [(id, outline)]; empty when the old model is not there.
    link: private file with the folder below root and the shift."""
    if not link.exists():
        return {}
    where = json.loads(link.read_text())
    folder, (dx, dy) = root / where["folder"], where["shift_to_scene_m"]
    tree, best = shapely.STRtree([g for _, g in shapes]), {}
    for f in sorted(folder.glob("ring*.json")):
        for u in json.loads(f.read_text())["units"]:
            if len(u["p"]) < 3:
                continue
            g = translate(Polygon(u["p"]).buffer(0), dx, dy)
            for j in tree.query(g):
                ident, h = shapes[j]
                share = g.intersection(h).area / g.union(h).area
                if share >= SAME and share > best.get(ident, (0,))[0]:
                    boxes = [[b[0] + dx, b[1] + dy, *b[2:6]] for b in u.get("bx") or []]
                    best[ident] = (share, {"floors": u.get("f"), "height": u.get("H"), "colour": colour(u.get("rc")), "boxes": boxes})
    return {k: u for k, (_, u) in best.items()}


def colour(text):
    """(r, g, b) of '#rrggbb', else None."""
    if isinstance(text, str) and len(text) == 7 and text[0] == "#":
        return tuple(int(text[i:i + 2], 16) for i in (1, 3, 5))
    return None


def stair_houses(vols, unit):
    """Volumes for roof rooms of the old model, only on a roof on which nothing is known to stand."""
    bodies = [v for v in vols if v["wall"] == "wall"]
    if not bodies or not unit["boxes"]:
        return []
    top = max(v["z1"] for v in bodies)
    if any(v["z1"] > top and v["why"] != "assumed" for v in vols):
        return []  # the map, the photo or the storey count already gives what is on this roof
    roof = shapely.unary_union([v["polygon"] for v in bodies if v["z1"] == top]).buffer(-massing.PARAPET_T - 0.05, join_style="mitre")
    out, taken = [], Polygon()
    for x, y, w, d, t, f in unit["boxes"]:
        c, s = math.cos(t), math.sin(t)
        box = Polygon([(x + c * a - s * b, y + s * a + c * b) for a, b in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))])
        part = box.intersection(roof).difference(taken)
        if part.area < 0.7 * box.area or part.area > 0.6 * roof.area:
            continue  # it belongs to another wing, or would be a whole storey
        h = massing.STAIR_H * min(2, max(1, f - (unit["floors"] or f)))
        out += [massing.volume(p, top, top + h, "wall_plain", "roof", "q_model") for p in massing.parts_of(part, 3.0)]
        taken = taken.union(part.buffer(0.02))
    return out
