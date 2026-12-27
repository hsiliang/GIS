#!/usr/bin/env python3
"""Block private strings and locations from the public repo (plan F.3).

Checks every file git tracks or would add, against private values that exist
only under local/. It prints file, line and rule, never the matched text.

Usage: .venv/bin/python scripts/pilot/check_privacy.py [--staged | --history]
Exit code: 0 clean, 1 findings, 2 cannot check (treated as a failure).
"""
import argparse
import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NUMBER = re.compile(r"(?<![\w.])\d{2,7}(?:\.\d+)?(?![\w])")
MARGIN_DEG, MARGIN_M = 0.05, 5000
GEODATA = (".geojson", ".gpkg", ".shp", ".kml", ".kmz", ".gpx", ".blend", ".glb", ".gltf", ".obj", ".fbx", ".usd",
           ".usdz", ".sqlite", ".pkl", ".parquet", ".las", ".laz", ".ply")
IMAGES = (".jpg", ".jpeg", ".png", ".webp")


class Rules:
    """Private values, read from local/. No file means no check, and that is an error."""

    def __init__(self, root):
        local = Path(root) / "local"
        c = json.loads((local / "pilot_center.json").read_text(encoding="utf-8"))["center_wgs84"]
        self.lat, self.lon = c["lat"], c["lon"]
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pilot.common.crs import to_tm2
        self.x, self.y = to_tm2(self.lon, self.lat)
        terms = json.loads((local / "private_terms.json").read_text(encoding="utf-8"))["terms"]
        if not terms or not all(isinstance(t, str) and len(t) >= 2 for t in terms):
            raise ValueError("local/private_terms.json needs a list of strings with 2 or more characters")
        inventory = local / "media_inventory.json"
        if inventory.exists():
            files = json.loads(inventory.read_text(encoding="utf-8"))["files"]
            # Short names such as "images" are ordinary words.
            terms = [*terms, *(s for f in files if len(s := Path(f["path"]).stem) >= 8)]
        self.terms = [t.casefold() for t in terms]

    def line(self, text):
        found = set()
        low = text.casefold()
        if any(t in low for t in self.terms):
            found.add("private-term")
        if re.search(r"/(?:Users|home)/[A-Za-z0-9._-]+/", text):
            found.add("home-path")
        east = north = False
        for m in NUMBER.finditer(text):
            v, decimals = float(m[0]), len(m[0].partition(".")[2])
            if decimals >= 3 and (abs(v - self.lat) < MARGIN_DEG or abs(v - self.lon) < MARGIN_DEG):
                found.add("coordinate-wgs84")
            east |= abs(v - self.x) < MARGIN_M
            north |= abs(v - self.y) < MARGIN_M
        if east and north:
            found.add("coordinate-tm2")
        return found


def image_has_gps(blob):
    from PIL import Image
    with Image.open(io.BytesIO(blob)) as im:
        return bool(im.getexif().get_ifd(0x8825))


def scan(name, blob, rules):
    out = [(name, 0, r) for r in rules.line(name)]
    if name.lower().endswith(GEODATA):
        out.append((name, 0, "geodata-file"))
    if name.lower().endswith(IMAGES):
        try:
            gps = image_has_gps(blob)
        except (OSError, ImportError, ValueError):
            return [*out, (name, 0, "unreadable-image")]
        return [*out, (name, 0, "image-gps")] if gps else out
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError:
        return [*out, (name, 0, "binary-file")]
    for i, line in enumerate(text.splitlines(), 1):
        out += [(name, i, r) for r in sorted(rules.line(line))]
    # Coordinates may be split over lines (pretty-printed JSON): test the whole file as well.
    if not any(r == "coordinate-tm2" for *_, r in out) and "coordinate-tm2" in rules.line(" ".join(text.split())):
        out.append((name, 0, "coordinate-tm2"))
    return out


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True).stdout


def names(raw):
    return sorted(n for n in raw.decode("utf-8").split("\0") if n)


def check_tree(root, rules, staged=False):
    out = []
    if staged:
        for n in names(git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")):
            out += scan(n, git(root, "show", f":{n}"), rules)
    else:
        for n in names(git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")):
            p = Path(root) / n
            if p.is_file():
                out += scan(n, p.read_bytes(), rules)
    return out


def check_history(root, rules):
    """Every blob and commit message reachable from any ref."""
    out = []
    for i, line in enumerate(git(root, "log", "--all", "--format=%h %s %b").decode("utf-8").splitlines(), 1):
        out += [("(commit messages)", i, r) for r in sorted(rules.line(line))]
    for row in git(root, "rev-list", "--all", "--objects").decode("utf-8").splitlines():
        sha, _, name = row.partition(" ")
        if name and git(root, "cat-file", "-t", sha).strip() == b"blob":
            out += [(f"{name}@{sha[:8]}", n, r) for _, n, r in scan(name, git(root, "cat-file", "blob", sha), rules)]
    return out


def main(argv=None, root=ROOT):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true", help="only what is staged for commit")
    mode.add_argument("--history", action="store_true", help="all commits instead of the working tree")
    args = ap.parse_args(argv)
    try:
        rules = Rules(root)
        found = check_history(root, rules) if args.history else check_tree(root, rules, args.staged)
    except (OSError, ValueError, KeyError, ImportError, subprocess.CalledProcessError) as e:
        print(f"privacy check could not run ({type(e).__name__}); treat as failed", file=sys.stderr)
        return 2
    for name, line, rule in found:
        shown = "(private file name)" if rules.line(name) else name
        print(f"BLOCKED {rule}: {shown}:{line}")
    print(f"privacy check: {len(found)} finding(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
