"""Is a stretch of the reference network a road, and of what kind? Nothing is dropped: every stretch gets a class,
the evidence for it and a confidence, and the scene builder decides by class.

The rule comes from the user: the national land-use survey (class 3, transport) decides whether something is a
road. The other sources only say what kind of way it is.

  class               meaning                                                    cars   on foot
  road                transport land, open to the sky, wide enough                yes    yes
  road_under_viaduct  transport land below an elevated road                       yes    yes
  covered_lane        transport land with roofs, awnings or eaves over it         no     yes
  pedestrian_passage  transport land too narrow for cars, or barred to them; or  no     yes
                      a lane that only the 1/1000 map shows
  dead_end            transport land, closed at one end and covered               no     yes
  non_road            not transport land: yards, atria, private ground            no     no (unknown)
  building            not transport land and built over                           no     no
"""
import math

import numpy as np
import shapely
from shapely.geometry import Point

from . import roads

CLASSES = {"road": (True, True), "road_under_viaduct": (True, True), "covered_lane": (False, True), "pedestrian_passage": (False, True),
           "dead_end": (False, True), "non_road": (False, None), "building": (False, False)}
# Reference lines are drawn a few metres off, so transport land counts if it is this near to the line.
NEAR_M, CAR_M = 1.5, 2.5
# Colour of the survey picture that covers car parks, verges and yards rather than streets. Seen on the ground of
# known places, not taken from a published legend, so it only lowers the confidence.
FACILITY = (95, 76, 119)


def facility_mask(rgba, tol=3):
    return (rgba[:, :, 3] > 127) & (np.abs(rgba[:, :, :3].astype(int) - FACILITY) <= tol).all(2)


def _mask_near(mask, raster, x, y, reach):
    c, r = raster.to_pixels(x, y)
    k = max(1, int(round(reach / raster.metres_per_pixel)))
    out = []
    for a, b in zip(np.floor(c).astype(int), np.floor(r).astype(int)):
        cut = mask[max(0, b - k):b + k + 1, max(0, a - k):a + k + 1]
        out.append(bool(cut.any()) if cut.size else False)
    return np.array(out)


def _width(mask, raster, line, at, reach=15.0, step=0.15):
    """Width of the mask across the line at a distance along it, taking the piece nearest to the line."""
    p, (ux, uy) = line.interpolate(at), roads._direction(line, at)
    off = np.arange(-reach, reach + step, step)
    c, r = raster.to_pixels(p.x - uy * off, p.y + ux * off)
    c, r = np.floor(c).astype(int), np.floor(r).astype(int)
    ok = (c >= 0) & (r >= 0) & (c < mask.shape[1]) & (r < mask.shape[0])
    v = np.zeros(len(off), bool)
    v[ok] = mask[r[ok], c[ok]]
    if not v.any():
        return None
    near = off[v][int(np.argmin(np.abs(off[v])))]
    if abs(near) > NEAR_M:
        return None
    i = j = int(np.argmin(np.abs(off - near)))
    while i > 0 and v[i - 1]:
        i -= 1
    while j < len(v) - 1 and v[j + 1]:
        j += 1
    return float(off[j] - off[i])


def evidence(line, tags, transport, raster, solid, decks, passage=None, open_ends=2, lane=(0.0, None), facility=None):
    """Numbers for one stretch. transport: mask of land-use class 3; solid, decks: shapely geometry (or None)."""
    at = np.arange(min(1.0, line.length / 2), max(line.length, 1.01), 1.0)
    pts = [line.interpolate(d) for d in at]
    x, y = np.array([p.x for p in pts]), np.array([p.y for p in pts])
    widths = [w for d in at[::2] if (w := _width(transport, raster, line, float(d))) is not None]
    share = round(float(_mask_near(facility, raster, x, y, 0.1).mean()), 2) if facility is not None else 0.0
    return {"length_m": round(line.length, 1), "facility_share": share, "transport_share": round(float(_mask_near(transport, raster, x, y, NEAR_M).mean()), 2),
            "transport_width_m": round(float(np.median(widths)), 1) if widths else None,
            "built_share": round(line.intersection(solid).length / line.length, 2) if solid is not None else 0.0,
            "deck_share": round(line.intersection(decks).length / line.length, 2) if decks is not None else 0.0,
            "survey_map": passage, "open_ends": open_ends, "lane_share": lane[0], "lane_width_m": lane[1],
            "barred": tags.get("motor_vehicle") == "no" or tags.get("access") in ("private", "no") or "bollard" in tags.get("barrier", "")
            or tags.get("highway") in ("footway", "path", "steps", "pedestrian")}


def classify(e):
    """(class, confidence, why). confidence: measured never occurs; inferred = two sources agree, low = one or a conflict."""
    land, built = e["transport_share"], e["built_share"]
    sure = "inferred" if (land >= 0.8 or land <= 0.2) and e["facility_share"] < 0.5 else "low"
    if land < 0.5 and e["lane_share"] >= 0.5:
        return "pedestrian_passage", "low", "no transport land, but the 1/1000 map draws a narrow lane"
    if land < 0.5:
        if built >= 0.9 and e["survey_map"] == "closed":
            return "building", sure, "no transport land, built over on both maps"
        return "non_road", sure, "land-use survey: not transport land"
    if e["deck_share"] >= 0.5:
        return "road_under_viaduct", sure, "transport land below an elevated road"
    if built >= 0.5:
        if e["open_ends"] < 2:
            return "dead_end", sure, "transport land, covered, one end closed"
        return "covered_lane", sure, "transport land under roofs or eaves"
    if e["barred"] or (e["transport_width_m"] is not None and e["transport_width_m"] < CAR_M):
        return "pedestrian_passage", sure, "transport land, barred or narrower than 2.5 m"
    return "road", sure, "transport land"


def stretches(line, bounds):
    """Cut a line at the given distances: [(from, to, LineString)] without pieces under 1 m."""
    at = sorted({0.0, line.length, *(min(max(0.0, b), line.length) for b in bounds)})
    out = []
    for a, b in zip(at, at[1:]):
        if b - a >= 1.0:
            out.append((a, b, shapely.ops.substring(line, a, b)))
    return out


def free_ends(ways, node_use):
    """{way id: number of ends that join another way}"""
    return {w.id: sum(node_use.get(n, 0) > 1 for n in (w.nodes[0], w.nodes[-1])) if w.nodes else 2 for w in ways}


def lane_on_survey(line, ink, raster, reach=5.0, window_m=6.0, narrow=(0.7, 3.5)):
    """Does the 1/1000 map draw a narrow lane here: two lines side by side along the way with nothing between?

    Returns (share of the stretch, usual width in metres or None). A back lane of one metre is only four map
    pixels wide and is missing in the land-use survey, but the 1/1000 map draws the walls on both sides."""
    from . import markings
    img, d, off, _ = markings.straightened(ink.astype(np.float32), raster, line, reach, step=0.5, across=0.135)
    n = max(4, int(window_m / 0.5))
    if len(d) < 4:
        return 0.0, None
    hits, widths, total = 0, [], 0
    for i in range(0, len(d), max(1, n // 2)):
        part = img[i:i + n]
        if len(part) < min(4, n):
            continue
        total += 1
        on = part.mean(0)
        wall = on >= 0.6
        edges = np.flatnonzero(np.diff(wall.astype(int)))
        runs = [(off[a + 1], off[b]) for a, b in zip(edges, edges[1:]) if not wall[a + 1]]
        good = [(hi - lo) for lo, hi in runs if narrow[0] <= hi - lo <= narrow[1] and
                part[:, (off >= lo) & (off <= hi)].mean() < 0.15]
        if good:
            hits += 1
            widths.append(min(good, key=lambda w: abs(w - 1.5)))
    return (round(hits / total, 2) if total else 0.0), (round(float(np.median(widths)), 1) if widths else None)


def change_points(flags, least=5):
    """Where a row of flags (one per metre) changes for at least `least` metres: distances."""
    f = np.asarray(flags, bool).copy()
    i = 0
    while i < len(f):
        j = i
        while j < len(f) and f[j] == f[i]:
            j += 1
        if j - i < least and 0 < i and j < len(f):
            f[i:j] = f[i - 1]
        i = j
    return [float(k) for k in np.flatnonzero(np.diff(f.astype(int))) + 1]


def link_table(ways, gaps, transport, raster, ink, solid, decks, facility=None):
    """[{way, highway, from_m, to_m, line, evidence, road_class, confidence, why}] for all ways, cut where the
    land use changes and at the ends of gaps in the drawn surface. Ends are judged in a second round, because a
    way that only leads to a yard is a dead end although the reference network goes on."""
    bounds = {}
    for g in gaps:
        if g.get("way") and "from_m" in g:
            bounds.setdefault(g["way"], []).extend((g["from_m"], g["to_m"]))
    rows = []
    for w in ways:
        if w.line.length < 1:
            continue
        at = np.arange(0.5, w.line.length, 1.0)
        pts = [w.line.interpolate(d) for d in at]
        near = _mask_near(transport, raster, np.array([p.x for p in pts]), np.array([p.y for p in pts]), NEAR_M)
        for a, b, line in stretches(w.line, [*change_points(near), *bounds.get(w.id, [])]):
            e = evidence(line, {**w.tags, "highway": w.highway}, transport, raster, solid, decks, None, 2, lane_on_survey(line, ink, raster), facility)
            rows.append({"way": w.id, "highway": w.highway, "from_m": round(a, 2), "to_m": round(b, 2), "line": line, "evidence": e})
    walkable = [r["line"] for r in rows if classify(r["evidence"])[0] not in ("non_road", "building")]
    tree = shapely.STRtree(walkable)
    for r in rows:
        ends = 0
        for c in (r["line"].coords[0], r["line"].coords[-1]):
            ends += any(walkable[i] is not r["line"] for i in tree.query(Point(c), predicate="dwithin", distance=0.5))
        r["evidence"]["open_ends"] = ends
        r["road_class"], r["confidence"], r["why"] = classify(r["evidence"])
    return rows


def apply_answers(rows, answers):
    """Put a person's answers over the classes. answers: [{"way", "at_m", "road_class", "on_foot", "width_m", "note"}].
    Returns the number of links changed; the automatic class stays in "automatic"."""
    n = 0
    for a in answers:
        for r in rows:
            if r["way"] == a["way"] and r["from_m"] - 0.01 <= a["at_m"] <= r["to_m"] + 0.01:
                r["automatic"] = r["road_class"]
                r["road_class"], r["confidence"], r["why"] = a["road_class"], "measured", "answered by the user"
                r["answer"] = a
                n += 1
                break
    return n
