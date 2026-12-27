"""The common vector format (schemas/dataset, schemas/layer_*). Old and new scenes both use it.

A dataset is a folder with dataset.json and one GeoJSON file per layer, in
metres relative to frame.offset. The offset is private, so it lives under local/.
"""
import subprocess
from pathlib import Path

from shapely.geometry import mapping, shape

from .atomic import read_json, write_json
from .crs import CRS
from .schema import SchemaError, load_schema, validate

ID_FIELD = {"buildings": "building_id", "road_surface": "road_id", "poles": "pole_id", "wires": "wire_id",
            "decks": "deck_id", "signs": "sign_id", "markings": "marking_id",
            "road_links": "link_id"}


def require_private(path, root):
    """Refuse to write private results where git could pick them up."""
    path = Path(path).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("output must be inside the project folder")
    if subprocess.run(["git", "-C", str(root), "check-ignore", "-q", str(path)]).returncode != 0:
        raise ValueError("output contains private data and must go to a git-ignored folder such as data/local/")
    return path


def _lists(v):
    return [_lists(x) for x in v] if isinstance(v, (list, tuple)) else v


def feature(geometry, **properties):
    geom = geometry if isinstance(geometry, dict) else mapping(geometry)
    geom = {"type": geom["type"], "coordinates": _lists(geom["coordinates"])}
    return {"type": "Feature", "geometry": geom, "properties": properties}


class Dataset:
    def __init__(self, dataset_id, offset, layers, notes=()):
        self.id, self.offset, self.layers, self.notes = dataset_id, tuple(offset), layers, list(notes)

    def save(self, folder):
        folder = Path(folder)
        known = load_schema("dataset")["properties"]["layers"]["properties"]
        head = {"schema_version": 1, "dataset_id": self.id, "frame": {"crs": CRS, "offset": list(self.offset)},
                "layers": {}, "notes": self.notes}
        for name, features in sorted(self.layers.items()):
            if name not in known:
                raise SchemaError(f"unknown layer {name}")
            layer = {"type": "FeatureCollection", "features": features}
            write_json(folder / f"{name}.geojson", validate(layer, f"layer_{name}"), indent=None)
            head["layers"][name] = f"{name}.geojson"
        write_json(folder / "dataset.json", validate(head, "dataset"))

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        head = validate(read_json(folder / "dataset.json"), "dataset")
        layers = {}
        for name, file in head["layers"].items():
            path = (folder / file).resolve()
            if not path.is_relative_to(folder.resolve()):
                raise SchemaError(f"layer {name} points outside the dataset")
            layers[name] = validate(read_json(path), f"layer_{name}")["features"]
            ids = [f["properties"][ID_FIELD[name]] for f in layers[name]]
            if len(ids) != len(set(ids)):
                raise SchemaError(f"layer {name} has duplicate IDs")
        return cls(head["dataset_id"], head["frame"]["offset"], layers, head.get("notes", []))

    def features(self, layer):
        """[(properties, geometry dict)], or None if the dataset does not have the layer."""
        if layer not in self.layers:
            return None
        return [(f["properties"], f["geometry"]) for f in self.layers[layer]]

    def shapes(self, layer):
        fs = self.features(layer)
        return None if fs is None else [(p, shape(g)) for p, g in fs]
