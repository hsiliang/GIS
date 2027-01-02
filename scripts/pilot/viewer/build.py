"""Makes the walk-through viewer of a scene in a private folder: geometry, sign sheets, where one can walk, page, library.

    .venv/bin/python scripts/pilot/viewer/build.py --scene data/local/p1/scenes/v7 --out data/local/p1/viewer
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from pilot.common.dataset import require_private  # noqa: E402

BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
CELL = 0.25


def blocked(volumes, base):
    """Volumes that stand in the way of a person on the ground."""
    return [v for v in volumes if v["wall"] != "walk" and not v["under"] and v["z0"] < base + 1.0 and v["z1"] > base + 1.2]


def covering(volumes, base):
    return [v for v in volumes if v["under"]]


def walk_mask(buildings, lo, hi, cell=CELL, pick=blocked):
    """Picture with 255 where a building stands; row 0 is the south edge."""
    w, h = (int(np.ceil((b - a) / cell)) + 1 for a, b in zip(lo, hi))
    out = np.zeros((h, w), np.uint8)
    for b in buildings:
        for v in pick(b["volumes"], b["base"]):
            one = [np.round((np.array(r) - lo) / cell).astype(np.int32) for r in v["rings"]]
            x0, y0 = np.maximum(one[0].min(0), 0)
            x1, y1 = np.minimum(one[0].max(0) + 1, (w, h))
            if x1 > x0 and y1 > y0:  # drawn apart, so that touching volumes do not cancel out
                part = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cv2.fillPoly(part, [r - (x0, y0) for r in one], 255)
                out[y0:y1, x0:x1] |= part
    return out


def close_gaps(mask, reach=0.3, cell=CELL):
    """Marks with 1 the free ground that a person of this half width cannot walk to from the streets."""
    k = 2 * int(np.ceil(reach / cell)) + 1
    wide = cv2.dilate(mask, np.ones((k, k), np.uint8))
    _, label, stats, _ = cv2.connectedComponentsWithStats((wide == 0).astype(np.uint8), connectivity=4)
    streets = (label == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    near = cv2.dilate(streets, np.ones((k, k), np.uint8)) > 0
    out = mask.copy()
    out[(mask == 0) & ~near] = 1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", default="data/local/p1/viewer")
    ap.add_argument("--page-only", action="store_true", help="keep the geometry of the last run")
    args = ap.parse_args(argv)
    scene, out = ROOT / args.scene, require_private(ROOT / args.out / "web.json", ROOT).parent
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((scene / "scene.json").read_text())
    if not args.page_only:
        subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(HERE / "blender_web.py"), "--", "--scene", str(scene), "--out", str(out)], check=True)
    for f in [*scene.glob("*.png"), HERE / "index.html", *ROOT.glob("old-q-map/*/dist/lib/three.*.js")]:
        shutil.copy(f, out)
    web = json.loads((out / "web.json").read_text())
    g = web["ground"]
    lo = np.array([g["x"], g["y"]])
    hi = lo + np.array([g["nx"] - 1, g["ny"] - 1]) * g["step"]
    data["buildings"] = [b for b in data["buildings"] if not b.get("canopy")]
    mask, roofed = close_gaps(walk_mask(data["buildings"], lo, hi)), walk_mask(data["buildings"], lo, hi, pick=covering)
    mask[(mask == 0) & (roofed > 0)] = 2
    whole = data.get("whole")
    if whole:  # buildings drawn by the earlier model's own code, run from a private copy
        source = (ROOT / json.loads((ROOT / "local/old_q_map.json").read_text())["folder"]).parent
        shutil.copytree(source, out / "q", dirs_exist_ok=True, ignore=shutil.ignore_patterns("lib", "ph", "style", "index.html", "main.js"))
        shutil.copytree(source / "style", out / "style", dirs_exist_ok=True)
        extra = [{"base": u["base"], "volumes": [{"wall": "wall", "under": False, "z0": u["base"], "z1": u["base"] + 3, "rings": [u["ring"]]}]} for u in whole["units"] if not u["ours"]]
        mask = np.maximum(mask, walk_mask(extra, lo, hi))
        whole = {"shift": whole["shift"], "ground": float(np.median([u["base"] for u in whole["units"]])), "units": [{k: u[k] for k in ("i", "base", "scale")} for u in whole["units"]], "roofs": whole["roofs"], "cuts": whole["cuts"], "on_road": whole["on_road"]}
    (out / "walls.bin").write_bytes(mask.tobytes())
    web.update(walls={"nx": mask.shape[1], "ny": mask.shape[0], "step": CELL}, whole=whole, trees=data["trees"],
               views={s["name"]: s["keys"][0] for s in data["shots"]})
    (out / "web.json").write_text(json.dumps(web))


if __name__ == "__main__":
    main()
