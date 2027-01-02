#!/usr/bin/env python3
"""Draws a front record straight on and puts it beside the ruled captures, to compare them by eye.

  front_preview.py ID [--packs data/local/p1/packs] [--records local/fronts] [--crop u0 u1 z0 z1]

Writes PACKS/ID/preview.jpg (private) and prints what is wrong with the record. Signs that stand out (fin) are edge-on
from the front, so their drawn faces are shown in a row at the right.
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pilot.scene import front_record, signart  # noqa: E402

LOOK = {"glass": (92, 108, 116), "glass_dark": (44, 52, 58), "glass_frosted": (178, 188, 190), "glass_mirror": (120, 146, 166)}


def elevation(record, length, height, view, px=130):
    """Orthographic picture of the wall with a metre grid."""
    u0, u1, z0, z1 = view
    im = Image.new("RGB", (int((u1 - u0) * px), int((z1 - z0) * px)), (150, 190, 226))
    solid, arts = front_record.build(record)
    todo = []
    for mat, rgb, pts, _, tile in solid.faces:
        flat = (pts[1][0] - pts[0][0]) * (pts[3][1] - pts[0][1]) - (pts[3][0] - pts[0][0]) * (pts[1][1] - pts[0][1])
        if abs(flat) > 1e-6:
            todo.append((max(p[2] for p in pts), pts, LOOK.get(mat, rgb), tile, None))
    for name, pts, _ in solid.arts:
        if abs(pts[0][0] - pts[1][0]) > 0.01:
            todo.append((pts[0][2], pts, None, None, name))
    draw = ImageDraw.Draw(im)
    at = lambda p: ((p[0] - u0) * px, (z1 - p[1]) * px)  # noqa: E731
    for _, pts, rgb, tile, name in sorted(todo, key=lambda t: t[0]):
        if name:
            a, b = at(pts[3]), at(pts[1])
            art = signart.draw(arts[name][0], arts[name][1], arts[name][2], px, 2)
            art = art.resize((max(1, round(b[0] - a[0])), max(1, round(b[1] - a[1]))))
            im.paste(art, (round(a[0]), round(a[1])), art)
            continue
        draw.polygon([at(p) for p in pts], rgb)
        if tile and tile[1] * px > 3:
            (x0, y1), (x1, y0) = at(pts[0]), at(pts[2])
            for k in range(int((y1 - y0) / (tile[1] * px)) + 1):
                y = y1 - k * tile[1] * px
                draw.line([(x0, y), (x1, y)], tuple(tile[2:5]))
    for k in range(int(u0), int(u1) + 1):
        draw.line([at((k, z0)), at((k, z1))], (0, 210, 210))
        draw.text(at((k + 0.02, z0 + 0.14)), str(k), (220, 0, 0), signart.font("latin_bold", 15))
    for k in range(int(z0), int(z1) + 1):
        draw.line([at((u0, k)), at((u1, k))], (0, 210, 210))
        draw.text(at((u0 + 0.02, k + 0.14)), str(k), (220, 0, 0), signart.font("latin_bold", 15))
    fins = [signart.draw(*arts[n], px, 2) for n in dict.fromkeys(n for n, p, _ in solid.arts if abs(p[0][0] - p[1][0]) < 0.01)]
    return im, fins


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("--packs", type=Path, default=Path("data/local/p1/packs"))
    ap.add_argument("--records", type=Path, default=Path("local/fronts"))
    ap.add_argument("--crop", type=float, nargs=4)
    a = ap.parse_args(argv)
    pack = json.loads((a.packs / a.id / "pack.json").read_text())
    record = json.loads((a.records / f"{a.id}.json").read_text())
    wall = pack["walls"][record.get("wall", 0)]
    wrong = front_record.problems(record, wall["length"], pack["height"])
    print("\n".join(wrong) or "record is sound")
    if any("cannot be built" in w or "unknown" in w or "missing" in w for w in wrong):
        return 1
    full = (0.0, wall["length"], -0.5, pack["height"] + 1.5)
    view = tuple(a.crop) if a.crop else full
    mine, fins = elevation(record, wall["length"], pack["height"], view, 130 if not a.crop else min(500, int(1200 / (view[1] - view[0]))))
    show = [mine, *fins]
    for f in wall["ruled"]:
        im = Image.open(a.packs / a.id / f)
        k, h = im.width / wall["length"], full[3] - full[2]
        q = im.height / h
        show.append(im.crop((int(view[0] * k), int((full[3] - view[3]) * q), int(view[1] * k), int((full[3] - view[2]) * q))))
    tall = mine.height
    row = Image.new("RGB", (max(1, sum(f.width + 8 for f in fins)), tall), "white")  # standing-out signs at the scale of the front
    x = 0
    for f in fins:
        row.paste(f, (x, max(0, tall - f.height)), f)
        x += f.width + 8
    show = [im if im.height == tall else im.resize((max(1, int(im.width * tall / im.height)), tall)) for im in [mine, *([row] if fins else []), *show[1 + len(fins):]]]
    sheet = Image.new("RGB", (sum(im.width + 8 for im in show), tall), "white")
    x = 0
    for im in show:
        sheet.paste(im, (x, 0), im if im.mode == "RGBA" else None)
        x += im.width + 8
    k = min(1.0, 2000 / sheet.width, 1900 / sheet.height)
    sheet.resize((int(sheet.width * k), int(sheet.height * k))).save(a.packs / a.id / "preview.jpg", quality=90)
    print(a.packs / a.id / "preview.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
