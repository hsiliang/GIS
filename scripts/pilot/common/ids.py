"""Stable object IDs (plan F.2): P1-B00001 and so on.

An ID is a sequence number given once and never reused. Outline corrections
keep the ID; splits and merges get new IDs that record what they supersede.
"""
from shapely.strtree import STRtree

from .atomic import read_json, write_json
from .schema import validate

LETTERS = {"building": "B", "group": "G", "road": "R", "pole": "P", "wire": "W", "sign": "S",
           "deck": "D", "tree": "T", "furniture": "F"}
SAME_IOU = 0.5      # at or above this, a corrected outline is still the same building
LINEAGE_SHARE = 0.1  # overlap (share of the smaller outline) that counts as split or merge


def _iou(a, b):
    inter = a.intersection(b).area
    union = a.area + b.area - inter
    return inter / union if union else 0.0


class IdRegistry:
    def __init__(self, path, prefix="P1"):
        self.path, self.prefix = path, prefix
        try:
            self.data = validate(read_json(path), "id_registry")
        except FileNotFoundError:
            self.data = {"prefix": prefix, "next": {}, "objects": {}}
        if self.data["prefix"] != prefix:
            raise ValueError("this ID registry belongs to another pilot")

    def save(self):
        write_json(self.path, validate(self.data, "id_registry"))

    def _new(self, kind, key, supersedes=()):
        n = self.data["next"].get(kind, 1)
        self.data["next"][kind] = n + 1
        oid = f"{self.prefix}-{LETTERS[kind]}{n:05d}"
        self.data["objects"][oid] = {"kind": kind, "key": key, "retired": False, "supersedes": sorted(supersedes)}
        return oid

    def _live(self, kind):
        return {o["key"]: oid for oid, o in self.data["objects"].items() if o["kind"] == kind and not o["retired"]}

    def assign(self, kind, keys):
        """IDs for source keys (for example 'osm:way/1'). New keys are numbered in sorted order,
        so the input order does not matter."""
        keys = list(keys)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate source keys")
        live = self._live(kind)
        for k in sorted(set(keys) - set(live)):
            live[k] = self._new(kind, k)
        return {k: live[k] for k in keys}

    def update_footprints(self, old, new, kind="building"):
        """Match new outlines {key: polygon} to old ones {id: polygon}. Returns {key: id}.

        Best IoU pairs first; what is left over is a split, a merge, a new or a vanished building.
        """
        unknown = set(old) - set(self._live(kind).values())
        if unknown:
            raise ValueError(f"{len(unknown)} old outline(s) are not live in the registry")
        old_ids, new_keys = sorted(old), sorted(new)
        tree = STRtree([old[i] for i in old_ids])
        near = {k: [old_ids[j] for j in sorted(tree.query(new[k]))] for k in new_keys}
        pairs = sorted((-_iou(new[k], old[i]), i, k) for k in new_keys for i in near[k])
        got, used = {}, set()
        for neg, i, k in pairs:
            if -neg >= SAME_IOU and k not in got and i not in used:
                got[k] = i
                used.add(i)
                self.data["objects"][i]["key"] = k
        for i in set(old_ids) - used:
            self.data["objects"][i]["retired"] = True
        for k in new_keys:
            if k not in got:
                parents = [i for i in near[k]
                           if new[k].intersection(old[i]).area >= LINEAGE_SHARE * min(new[k].area, old[i].area)]
                got[k] = self._new(kind, k, parents)
        for k, i in got.items():
            # A merge can keep the larger building's ID; the absorbed ones are then its parents.
            if i in used:
                absorbed = [j for j in near[k] if j not in used and
                            new[k].intersection(old[j]).area >= LINEAGE_SHARE * min(new[k].area, old[j].area)]
                obj = self.data["objects"][i]
                obj["supersedes"] = sorted(set(obj["supersedes"]) | set(absorbed))
        return got
