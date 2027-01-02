"""Faces of traffic signs on one sheet, drawn here from the text of the rules (K0040014): shapes and colours are the
rule's, the symbols are simplified. Street names come from the data at run time; the sheet stays in the private folder.

A face is named "kind" or "kind:text". sheet() returns the cell of each face; SIZE gives width and height in metres.
"""
import math
from pathlib import Path

from PIL import Image, ImageDraw

from . import signs

PX, COLS = 256, 16
RED, BLUE, GREEN, WHITE, BLACK, YELLOW = (196, 22, 42), (20, 72, 160), (0, 122, 78), (245, 245, 242), (22, 22, 22), (246, 196, 20)
# round 65 cm, triangle 90 cm: rules articles 23 and 57; the others from the walk video or assumed
SIZE = {"limit": (0.65, 0.65), "height": (0.65, 0.65), "no_car": (0.65, 0.65), "no_truck": (0.65, 0.65), "no_truck_left": (0.65, 0.65), "no_entry": (0.65, 0.65),
        "pedestrians": (0.90, 0.78), "one_way": (0.90, 0.36), "name": (0.90, 0.40), "names": (1.80, 0.60), "bus": (0.45, 0.60),
        "ped_stop": (0.30, 0.60), "ped_go": (0.30, 0.60)}


def size(face):
    return SIZE[face.split(":")[0]]


def text(d, box, words, ink):
    """Words as large as the box allows."""
    x0, y0, x1, y1 = box
    n = int(y1 - y0)
    while n > 8:
        f = signs.font(n, 0)
        a, b, c, e = d.textbbox((0, 0), words, f)
        if c - a <= x1 - x0 and e - b <= y1 - y0:
            break
        n -= 2
    d.text(((x0 + x1) / 2, (y0 + y1) / 2), words, ink, f, anchor="mm")


def car(d, x, y, s, ink):
    d.rounded_rectangle([x - s, y - 0.1 * s, x + s, y + 0.38 * s], 0.15 * s, ink)
    d.polygon([(x - 0.62 * s, y - 0.1 * s), (x - 0.4 * s, y - 0.5 * s), (x + 0.4 * s, y - 0.5 * s), (x + 0.62 * s, y - 0.1 * s)], ink)
    for k in (-0.55, 0.55):
        d.ellipse([x + k * s - 0.2 * s, y + 0.2 * s, x + k * s + 0.2 * s, y + 0.6 * s], ink)


def truck(d, x, y, s, ink):
    d.rectangle([x - 0.3 * s, y - 0.55 * s, x + s, y + 0.25 * s], ink)
    d.polygon([(x - s, y + 0.25 * s), (x - s, y - 0.1 * s), (x - 0.75 * s, y - 0.4 * s), (x - 0.38 * s, y - 0.4 * s), (x - 0.38 * s, y + 0.25 * s)], ink)
    for k in (-0.65, 0.1, 0.65):
        d.ellipse([x + k * s - 0.17 * s, y + 0.12 * s, x + k * s + 0.17 * s, y + 0.46 * s], ink)


def walker(d, x, y, s, ink, still=False):
    w = max(2, int(0.17 * s))
    d.ellipse([x - 0.15 * s, y - s, x + 0.15 * s, y - 0.7 * s], ink)
    d.line([(x, y - 0.6 * s), (x, y + 0.1 * s)], ink, int(w * 1.6))
    legs = ((-0.1, 0.9), (0.1, 0.9)) if still else ((-0.42, 0.85), (0.4, 0.85))
    arms = ((-0.26, 0.1), (0.26, 0.1)) if still else ((-0.42, 0.0), (0.42, -0.1))
    for dx, dy in legs:
        d.line([(x, y + 0.05 * s), (x + dx * s, y + dy * s)], ink, w)
    for dx, dy in arms:
        d.line([(x, y - 0.55 * s), (x + dx * s, y + dy * s)], ink, w)


def face(name):
    """One face as a square picture; it is stretched to its real size on the plate."""
    kind, _, word = name.partition(":")
    w, h = SIZE[kind]
    W, H = PX * 2, max(8, int(PX * 2 * h / w)) if h <= w else PX * 2
    if h > w:
        W = int(H * w / h)
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c, r = W / 2, W / 2 - 2
    if kind in ("limit", "height", "no_car", "no_truck", "no_truck_left"):
        d.ellipse([2, 2, W - 2, H - 2], RED)
        t = W * 0.10 / 0.65
        d.ellipse([t, t, W - t, H - t], WHITE)
        if kind in ("limit", "height"):
            text(d, (W * 0.24, H * 0.32, W * 0.76, H * 0.68), word, BLACK)
            if kind == "height":
                for y, s in ((0.18, 1), (0.82, -1)):
                    d.polygon([(c - 0.07 * W, y * H), (c + 0.07 * W, y * H), (c, (y + 0.09 * s) * H)], BLACK)
        else:
            (car if kind == "no_car" else truck)(d, c, c, W * 0.25, BLACK)
            k = (r - t / 2) * math.sqrt(0.5)
            d.line([(c - k, c - k), (c + k, c + k)], RED, int(W * 0.06 / 0.65))  # upper left to lower right, article 57
            if kind == "no_truck_left":
                d.polygon([(W * 0.2, H * 0.3), (W * 0.32, H * 0.22), (W * 0.32, H * 0.38)], BLACK)
    elif kind == "no_entry":
        d.ellipse([2, 2, W - 2, H - 2], RED)
        d.rectangle([W * 0.17, H * 0.41, W * 0.83, H * 0.59], WHITE)
    elif kind == "pedestrians":
        d.polygon([(c, 0), (W, H), (0, H)], RED)
        t = W * 0.07 / 0.9
        d.polygon([(c, 2 * t), (W - 1.73 * t, H - t), (1.73 * t, H - t)], WHITE)
        walker(d, c, H * 0.66, H * 0.24, BLACK)
    elif kind == "one_way":
        d.rounded_rectangle([0, 0, W - 1, H - 1], 14, BLUE)
        d.polygon([(W * 0.06, H * 0.36), (W * 0.74, H * 0.36), (W * 0.74, H * 0.12), (W * 0.96, H * 0.5), (W * 0.74, H * 0.88), (W * 0.74, H * 0.64), (W * 0.06, H * 0.64)], WHITE)
        text(d, (W * 0.14, H * 0.40, W * 0.66, H * 0.60), "單行道", BLUE)
    elif kind == "name":
        d.rounded_rectangle([0, 0, W - 1, H - 1], 14, GREEN)
        d.rounded_rectangle([5, 5, W - 6, H - 6], 10, outline=WHITE, width=3)
        i = word.find("段") + 1
        if 0 < i < len(word):  # street above, lane below on yellow, as in the walk video
            text(d, (W * 0.08, H * 0.10, W * 0.92, H * 0.46), word[:i], WHITE)
            d.rounded_rectangle([W * 0.07, H * 0.52, W * 0.93, H * 0.91], 12, YELLOW)
            text(d, (W * 0.12, H * 0.55, W * 0.88, H * 0.88), word[i:], BLACK)
        else:
            text(d, (W * 0.07, H * 0.18, W * 0.93, H * 0.82), word, WHITE)
    elif kind == "names":
        d.rectangle([0, 0, W - 1, H - 1], GREEN)
        d.rectangle([4, 4, W - 5, H - 5], outline=WHITE, width=3)
        parts = word.split("|")
        for i, p in enumerate(parts):
            text(d, (W * (i + 0.1) / len(parts), H * 0.22, W * (i + 0.9) / len(parts), H * 0.78), p, WHITE)
    elif kind == "bus":
        d.rounded_rectangle([0, 0, W - 1, H - 1], 20, BLUE)
        d.rounded_rectangle([W * 0.2, H * 0.12, W * 0.8, H * 0.52], 16, WHITE)
        d.rectangle([W * 0.27, H * 0.18, W * 0.73, H * 0.34], BLUE)
        for k in (0.33, 0.67):
            d.ellipse([W * k - 16, H * 0.47, W * k + 16, H * 0.47 + 32], WHITE)
        text(d, (W * 0.1, H * 0.66, W * 0.9, H * 0.9), "公車站", WHITE)
    elif kind in ("ped_stop", "ped_go"):  # two square lenses, red above green; the other one is dark
        d.rectangle([0, 0, W, H], (8, 14, 10))
        if kind == "ped_stop":
            walker(d, W / 2, H * 0.25, H * 0.2, (255, 50, 36), still=True)
        else:
            walker(d, W / 2, H * 0.75, H * 0.2, (40, 255, 150))
    else:
        raise KeyError(kind)
    return im.resize((PX, PX), Image.LANCZOS)


def sheet(names, file):
    """Writes the sheet; returns ({face: cell}, columns, rows)."""
    names = sorted(set(names))
    rows = max(1, math.ceil(len(names) / COLS))
    im = Image.new("RGBA", (COLS * PX, rows * PX), (0, 0, 0, 0))
    for i, n in enumerate(names):
        im.paste(face(n), (i % COLS * PX, i // COLS * PX))
    im.save(Path(file))
    return {n: i for i, n in enumerate(names)}, COLS, rows
