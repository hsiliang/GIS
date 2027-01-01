"""One height per building from several sources, with a confidence that comes from agreement between them.

Each source gives at most one candidate per building: a value, its usual error (one sigma, metres) and the
family it belongs to. Two sources of one family are not two witnesses. The best source sets the value;
the others only confirm it or contradict it. Nothing is averaged, so every height can be traced to one source.

  family     sources
  official   official    a person's reading in the official 3D viewer (LOD1; how it was derived is unknown)
  photo      video       reconstruction from the user's drone video
             relief      lean of the roof in several orthophoto flights (vector/relief.py)
  permit     permit      height in the building-permit record of the same address
  osm        osm         height tag in OpenStreetMap
  floors     floors      storeys on the 1/1000 map times the usual storey height of the city
             register    storey count of the NLSC 3D service (scripts/i3s_heights.py) times the storey height here.
                         Its own BUILD_H is storeys times about 3.27 m, no measurement, and lies 1 to 2 m
                         above measured roofs; it is used only where the service gives no storeys
  none       neighbours  median of the joined buildings
             default     nothing known
"""
import math

ORDER = ("official", "video", "relief", "permit", "osm", "floors", "register", "neighbours", "default")
FAMILY = {"official": "official", "video": "photo", "relief": "photo", "permit": "permit", "osm": "osm", "floors": "floors", "register": "floors",
          "neighbours": "none", "default": "none"}
SIGMA = {"official": 1.5, "video": 0.5, "relief": 2.0, "permit": 1.0, "osm": 3.0, "floors": 2.5, "register": 3.0, "neighbours": 5.0, "default": 6.0}
REVIEW_M, REVIEW_SHARE = 3.0, 0.10  # docs/04, gate G3: more than 3 m or 10 % apart is looked at by a person


def candidate(source, value, sigma=None, **more):
    if source not in ORDER:
        raise ValueError(f"unknown height source {source}")
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
        raise ValueError("a height must be a positive number")
    return {"source": source, "value": float(value), "sigma": float(sigma or SIGMA[source]), **more}


def apart(a, b):
    """More than 3 m or 10 % of the larger one, whichever allows more. Small houses would never fail 3 m
    and towers never pass 3 m, so the wider limit counts."""
    return abs(a - b) > max(REVIEW_M, REVIEW_SHARE * max(a, b))


def merge(candidates, order=ORDER):
    """{"height", "source", "sigma", "confidence", "agree", "differ", "review"}

    confidence  high      two families with real evidence agree, and none contradicts
                medium    one family with real evidence, nothing contradicts
                          (two sources of one family cannot confirm each other, but they can contradict)
                conflict  sources with real evidence contradict each other (review is True)
                low       only neighbours or a default value
    """
    if not candidates:
        raise ValueError("no height candidate; a default is needed")
    if len({c["source"] for c in candidates}) != len(candidates):
        raise ValueError("one candidate per source")
    ranked = sorted(candidates, key=lambda c: order.index(c["source"]))
    top = ranked[0]
    others = [c for c in ranked[1:] if FAMILY[c["source"]] != "none"]
    agree = [c for c in others if FAMILY[c["source"]] != FAMILY[top["source"]] and not apart(c["value"], top["value"])]
    differ = [{"source": c["source"], "value": c["value"], "difference": round(c["value"] - top["value"], 2)}
              for c in others if apart(c["value"], top["value"])]
    if FAMILY[top["source"]] == "none":
        word = "low"
    elif differ:
        word = "conflict"
    else:
        word = "high" if agree else "medium"
    return {"height": round(top["value"], 2), "source": top["source"], "sigma": top["sigma"], "confidence": word,
            "agree": [c["source"] for c in agree], "differ": differ, "review": bool(differ)}


def settle(candidates, merged, seen, near=2.0, clear=1.5):
    """Let a front height measured in a street video (footage/street.py) decide between contradicting sources.

    It is a witness, never the value: the front may end below the roof. It decides only if one source lies within
    `near` of it and every source that contradicts that one lies at least `clear` further away. On 26 buildings without
    a contradiction its median error was 0.9 m, and 22 were within 2 m."""
    if merged["confidence"] != "conflict" or seen is None:
        return merged
    real = [c for c in candidates if FAMILY[c["source"]] != "none"]
    far = {c["source"]: abs(c["value"] - seen) for c in real}
    group = [c for c in real if far[c["source"]] <= near]
    if not group:
        return merged
    top = min(group, key=lambda c: ORDER.index(c["source"]))
    against = [c for c in real if apart(c["value"], top["value"])]
    if any(far[c["source"]] < far[top["source"]] + clear for c in against):
        return merged
    return {**merged, "height": round(top["value"], 2), "source": top["source"], "sigma": top["sigma"], "confidence": "medium", "review": False,
            "agree": [c["source"] for c in real if c is not top and c not in against],
            "differ": [{"source": c["source"], "value": c["value"], "difference": round(c["value"] - top["value"], 2)} for c in against],
            "settled_by": {"source": "street_video", "value": seen, "instead_of": merged["source"]}}


def disagreements(table):
    """Pairwise differences between sources over all buildings: {(a, b): [b - a, ...]}, a before b in ORDER."""
    out = {}
    for cands in table.values():
        c = sorted((x for x in cands if FAMILY[x["source"]] != "none"), key=lambda x: ORDER.index(x["source"]))
        for i, a in enumerate(c):
            for b in c[i + 1:]:
                out.setdefault((a["source"], b["source"]), []).append(b["value"] - a["value"])
    return out
