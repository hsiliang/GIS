"""Draws one sign from a list of steps: grounds, vector shapes and lettering. Nothing is taken from a photograph.

art = {"ground": "#rrggbb", "ops": [step, ...]}; lengths in centimetres from the sign's upper left corner.
Steps: {"op": "rect", "x","y","w","h", "r": corner radius}, {"op": "ellipse", "x","y" middle, "w","h"},
{"op": "poly", "points": [[x, y], ...]}, {"op": "line", "points", "width"}, {"op": "path", "d": SVG path, "x","y","k": scale},
each with "fill" and/or "stroke" + "width"; a fill may be {"from": c, "to": c, "angle": degrees}.
{"op": "text", "t", "x","y", "h": height of a character, "font": see FONTS, "fill", "w": total width to fit (length
when upright), "upright": true for a column of characters, "anchor": "mm" | "lm" | "rm", "gap": extra cm between
characters, "stroke","width": outline, "skew": lean as a share of the height, "bold": extra weight in cm}.
"""
import math
import re
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

ASSETS = "/System/Library/AssetsV2/com_apple_MobileAsset_Font8/*.asset/AssetData/"
HOME = str(Path.home() / "Library/Fonts") + "/"
SUP = "/System/Library/Fonts/Supplemental/"
NOTO, SERIF = HOME + "NotoSansTC[wght].ttf", HOME + "NotoSerifTC[wght].ttf"
HEITI = "/System/Library/Fonts/STHeiti Medium.ttc"
FONTS = {  # name: [(file pattern, index, weight)], the first that exists is used
    "hei": [(NOTO, 0, 500), (HEITI, 0, None)], "hei_bold": [(NOTO, 0, 700), (HEITI, 0, None)], "hei_black": [(NOTO, 0, 900), (HEITI, 0, None)],
    "ming": [(SERIF, 0, 500), (HEITI, 0, None)], "ming_bold": [(SERIF, 0, 700), (HEITI, 0, None)], "ming_black": [(SERIF, 0, 900), (HEITI, 0, None)],
    "kai": [(HOME + "kaiu.ttf", 0, None), (ASSETS + "BiauKai.ttc", 0, None), (HEITI, 0, None)], "wei": [(ASSETS + "WeibeiTC-Bold.otf", 0, None), (HEITI, 0, None)],
    "li": [(ASSETS + "Baoli.ttc", 0, None), (SUP + "Baoli.ttc", 0, None), (HEITI, 0, None)], "round": [(ASSETS + "Yuanti.ttc", 2, None), (ASSETS + "YuppyTC-Regular.otf", 0, None), (HEITI, 0, None)],
    "cute": [(ASSETS + "WawaTC-Regular.otf", 0, None), (HEITI, 0, None)], "brush": [(ASSETS + "LingWaiTC-Medium.otf", 0, None), (HEITI, 0, None)],
    "latin": [(SUP + "Arial.ttf", 0, None), ("/System/Library/Fonts/Helvetica.ttc", 0, None)], "latin_bold": [(SUP + "Arial Bold.ttf", 0, None), ("/System/Library/Fonts/Helvetica.ttc", 1, None)],
    "latin_black": [(SUP + "Arial Black.ttf", 0, None), (SUP + "Impact.ttf", 0, None)], "latin_narrow": [(SUP + "Arial Narrow Bold.ttf", 0, None), (SUP + "Impact.ttf", 0, None)],
    "latin_serif": [(SUP + "Times New Roman Bold.ttf", 0, None)], "latin_round": [(SUP + "Arial Rounded Bold.ttf", 0, None)], "latin_script": [(SUP + "Brush Script.ttf", 0, None), (ASSETS + "Corsiva.ttc", 0, None)],
    "impact": [(SUP + "Impact.ttf", 0, None)], "futura": [(SUP + "Futura.ttc", 2, None)],
}


@lru_cache(None)
def font(name, size):
    import glob
    for pattern, index, weight in FONTS[name] + FONTS["hei"]:
        found = [pattern] if Path(pattern).exists() else glob.glob(pattern) if "*" in pattern else []
        if found:
            f = ImageFont.truetype(sorted(found)[0], size, index=index)
            if weight:
                f.set_variation_by_axes([weight])
            return f
    raise SystemExit("no font found")


def colour(c):
    c = c.lstrip("#")
    if len(c) == 3:
        c = "".join(x * 2 for x in c)
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) + ((int(c[6:8], 16),) if len(c) == 8 else (255,))


def paint(im, mask, fill):
    """Lays a colour or a gradient through a mask."""
    box = mask.getbbox()
    if box is None:
        return
    if isinstance(fill, dict):
        a, b, t = colour(fill["from"]), colour(fill["to"]), math.radians(fill.get("angle", 90))
        w, h = box[2] - box[0], box[3] - box[1]
        ramp = Image.linear_gradient("L").resize((max(w, h), max(w, h)))
        ramp = ramp.rotate(90 - math.degrees(t), resample=Image.BICUBIC, expand=False).resize((w, h))
        piece = Image.composite(Image.new("RGBA", (w, h), b), Image.new("RGBA", (w, h), a), ramp)
        im.paste(piece, box[:2], mask.crop(box))
    else:
        c = colour(fill)
        im.paste(Image.new("RGBA", im.size, c[:3] + (255,)), (0, 0), mask if c[3] == 255 else mask.point(lambda v: v * c[3] // 255))


def path_points(d, steps=14):
    """Polygons of an SVG path (M L H V C S Q T A Z, absolute and relative)."""
    tokens = re.findall(r"[MLHVCSQTAZmlhvcsqtaz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d)
    i, out, now, at, start, hold, cmd, last = 0, [], [], (0.0, 0.0), (0.0, 0.0), None, None, ""

    def take(n):
        nonlocal i
        v = [float(x) for x in tokens[i:i + n]]
        i += n
        return v
    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        rel, c = cmd.islower(), cmd.upper()
        ox, oy = at if rel else (0.0, 0.0)
        if c == "Z":
            if now:
                out.append(now)
            now, at, last = [], start, c
            continue
        if c == "M":
            x, y = take(2)
            if now:
                out.append(now)
            at = start = (x + ox, y + oy)
            now, cmd = [at], "l" if rel else "L"
        elif c in "LHV":
            x, y = take(2) if c == "L" else (take(1)[0], None) if c == "H" else (None, take(1)[0])
            at = (at[0] if x is None else x + ox, at[1] if y is None else y + oy)
            now = now or [start]
            now.append(at)
        elif c in "CSQT":
            n = {"C": 3, "S": 2, "Q": 2, "T": 1}[c]
            v = take(2 * n)
            p = [(v[k] + ox, v[k + 1] + oy) for k in range(0, 2 * n, 2)]
            if c in "ST":
                same = last in (("C", "S") if c == "S" else ("Q", "T"))
                p.insert(0, (2 * at[0] - hold[0], 2 * at[1] - hold[1]) if same and hold else at)
            hold, q = p[-2], [at, *p]
            now = now or [start]
            for s in range(1, steps + 1):
                t, r = s / steps, q
                while len(r) > 1:
                    r = [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for a, b in zip(r, r[1:])]
                now.append(r[0])
            at = p[-1]
        else:  # A
            rx, ry, turn, large, sweep, x, y = take(7)
            now = now or [start]
            now += _arc(at, (x + ox, y + oy), rx, ry, math.radians(turn), large != 0, sweep != 0, 2 * steps)
            at = (x + ox, y + oy)
        last = c
    if now:
        out.append(now)
    return out


def _arc(p, q, rx, ry, turn, large, sweep, steps):
    if p == q or not rx or not ry:
        return [q]
    c, s = math.cos(turn), math.sin(turn)
    dx, dy = (p[0] - q[0]) / 2, (p[1] - q[1]) / 2
    x, y = c * dx + s * dy, -s * dx + c * dy
    rx, ry = abs(rx), abs(ry)
    k = math.hypot(x / rx, y / ry)
    if k > 1:
        rx, ry = rx * k, ry * k
    m = max(0.0, (rx * ry) ** 2 - (rx * y) ** 2 - (ry * x) ** 2) / ((rx * y) ** 2 + (ry * x) ** 2)
    m = math.sqrt(m) * (1 if large != sweep else -1)
    cx, cy = m * rx * y / ry, -m * ry * x / rx
    a = math.atan2((y - cy) / ry, (x - cx) / rx)
    b = math.atan2((-y - cy) / ry, (-x - cx) / rx)
    d = (b - a) % (2 * math.pi)
    if not sweep:
        d -= 2 * math.pi
    mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
    out = []
    for i in range(1, steps + 1):
        t = a + d * i / steps
        u, v = cx + rx * math.cos(t), cy + ry * math.sin(t)
        out.append((c * u - s * v + mx, s * u + c * v + my))
    return out


def glyph(ch, name, high, px, wide=None, bold=0.0):
    """Mask of one character or word, its ink `high` cm tall for Chinese (the em box), cap height for Latin letters."""
    size = max(8, round(high * px))
    if name.startswith(("latin", "impact", "futura")):
        probe = font(name, 200).getbbox("H")
        size = max(8, round(high * px * 200 / (probe[3] - probe[1])))
    f = font(name, size)
    fat = round(bold * px)
    box = f.getbbox(ch, stroke_width=fat)
    m = Image.new("L", (max(1, box[2] - box[0]), max(1, box[3] - box[1])), 0)
    ImageDraw.Draw(m).text((-box[0], -box[1]), ch, 255, f, stroke_width=fat)
    if wide:
        m = m.resize((max(1, round(wide * px)), m.height), Image.LANCZOS)
    return m


def lettering(size, o, px):
    """Mask of a text step over the whole sign."""
    out = Image.new("L", size, 0)
    t, name, high, gap = str(o["t"]), o.get("font", "hei_bold"), o["h"], o.get("gap", 0.0)
    x, y, anchor, bold = o["x"] * px, o["y"] * px, o.get("anchor", "mm"), o.get("bold", 0.0)
    if o.get("upright"):
        n = len(t)
        step = (o["w"] / n if o.get("w") else high + gap) * px
        top = y - step * n / 2 if anchor[1:] != "t" else y
        for i, ch in enumerate(t):
            if ch == " ":
                continue
            m = glyph(ch, name, high, px, None, bold)
            if o.get("stretch"):
                m = m.resize((max(1, round(m.width * o["stretch"])), m.height), Image.LANCZOS)
            out.paste(255, (round(x - m.width / 2), round(top + (i + 0.5) * step - m.height / 2)), m)
    else:
        if gap:
            parts = [(ch, glyph(ch, name, high, px, None, bold)) for ch in t]
            advance = [m.width + gap * px if ch != " " else high * px * 0.4 for ch, m in parts]
            base = font(name, 100)
            full = Image.new("L", (max(1, round(sum(advance) - gap * px)), round(high * px * 1.6)), 0)
            em = [base.getlength(ch) for ch in t]
            even = min(ord(ch) for ch in t) > 0x2E80  # Chinese stands in equal boxes, however wide the ink of each character is
            lead = [0.0] * len(t)
            if even:
                k = full.width / (sum(em) + gap / high * 100 * (len(t) - 1))
                lead = [base.getbbox(ch)[0] * k for ch in t]
                advance = [(e + gap / high * 100) * k for e in em]
            at = 0.0
            for (ch, m), a, d in zip(parts, advance, lead):
                if ch != " ":
                    b, ref = base.getbbox(ch), base.getbbox("國H")
                    drop = ((b[1] + b[3]) - (ref[1] + ref[3])) / 2 / 100 * high * px
                    full.paste(255, (max(0, min(round(at + d), full.width - m.width)), round((full.height - m.height) / 2 + drop)), m)
                at += a
            line = full
        else:
            line = glyph(t, name, high, px, None, bold)
        w = round(o["w"] * px) if o.get("w") else line.width
        if w != line.width:
            line = line.resize((max(1, w), line.height), Image.LANCZOS)
        if o.get("skew"):
            lean = o["skew"] * line.height
            line = line.transform((round(line.width + abs(lean)), line.height), Image.AFFINE, (1, o["skew"], -max(lean, 0.0), 0, 1, 0), Image.BICUBIC)
        left = {"l": 0, "m": line.width / 2, "r": line.width}[anchor[0]]
        out.paste(255, (round(x - left), round(y - line.height / 2)), line)
    if o.get("turn"):
        out = out.rotate(-o["turn"], center=(x, y), resample=Image.BICUBIC)
    return out


def grown(mask, r):
    """The mask with a rim of r pixels."""
    from PIL import ImageFilter
    while r > 0:
        k = min(r, 4)
        mask = mask.filter(ImageFilter.MaxFilter(2 * k + 1))
        r -= k
    return mask


def draw(art, width, height, px_per_m=300, over=2):
    """RGBA picture of a sign width x height metres."""
    px = px_per_m * over / 100
    size = (max(2, round(width * 100 * px)), max(2, round(height * 100 * px)))
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    full = Image.new("L", size, 255)
    if art.get("ground"):
        paint(im, full, art["ground"])
    for o in art.get("ops", []):
        kind, mask, edge = o["op"], Image.new("L", size, 0), max(1, round(o.get("width", 1.0) * px))
        d = ImageDraw.Draw(mask)
        if kind == "text":
            mask = lettering(size, o, px)
            if o.get("stroke"):
                paint(im, grown(mask, edge), o["stroke"])
            paint(im, mask, o.get("fill", "#ffffff"))
            continue
        if kind == "rect":
            box = [o["x"] * px, o["y"] * px, (o["x"] + o["w"]) * px - 1, (o["y"] + o["h"]) * px - 1]
            shapes = [lambda dd, **k: dd.rounded_rectangle(box, o.get("r", 0) * px, **k)]
        elif kind == "ellipse":
            box = [(o["x"] - o["w"] / 2) * px, (o["y"] - o["h"] / 2) * px, (o["x"] + o["w"] / 2) * px, (o["y"] + o["h"] / 2) * px]
            shapes = [lambda dd, **k: dd.ellipse(box, **k)]
        elif kind in ("poly", "line", "path"):
            k, x0, y0 = o.get("k", 1.0), o.get("x", 0.0), o.get("y", 0.0)
            rings = path_points(o["d"]) if kind == "path" else [o["points"]]
            rings = [[((x * k + x0) * px, (y * k + y0) * px) for x, y in r] for r in rings if len(r) > 1]
            if o.get("fill") and kind != "line":
                for r in rings:  # even-odd rule, so that holes stay open
                    if len(r) > 2:
                        one = Image.new("L", size, 0)
                        ImageDraw.Draw(one).polygon(r, 255)
                        mask = ImageChops.difference(mask, one)
                paint(im, mask, o["fill"])
            ink = o.get("stroke") or (o.get("fill") if kind == "line" else None)
            if ink:
                mask = Image.new("L", size, 0)
                d = ImageDraw.Draw(mask)
                for r in rings:
                    d.line(r + ([r[0]] if kind != "line" and o.get("closed", True) else []), 255, edge, joint="curve")
                paint(im, mask, ink)
            continue
        else:
            raise KeyError(kind)
        for s in shapes:
            if o.get("fill"):
                s(d, fill=255)
                paint(im, mask, o["fill"])
            if o.get("stroke"):
                mask = Image.new("L", size, 0)
                s(ImageDraw.Draw(mask), outline=255, width=edge)
                paint(im, mask, o["stroke"])
    return im.resize((max(1, size[0] // over), max(1, size[1] // over)), Image.LANCZOS)


def pack(pictures, wide=4096, tall=4096, room=6):
    """Shelf packing of named pictures. Returns ([sheets], {name: (sheet, u0, v0, u1, v1)}) with v upwards."""
    sheets, where, x, y, shelf = [], {}, room, room, 0
    for name, im in sorted(pictures.items(), key=lambda kv: -kv[1].height):
        k = min(1.0, (wide - 2 * room) / im.width, (tall - 2 * room) / im.height)
        if k < 1:
            im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
        if x + im.width + room > wide:
            x, y, shelf = room, y + shelf + room, 0
        if not sheets or y + im.height + room > tall:
            sheets.append(Image.new("RGBA", (wide, tall), (0, 0, 0, 0)))
            x, y, shelf = room, room, 0
        sheets[-1].paste(im.resize((im.width + 4, im.height + 4)), (x - 2, y - 2))  # a rim of its own colour against bleeding
        sheets[-1].paste(im, (x, y))
        where[name] = (len(sheets) - 1, x / wide, 1 - (y + im.height) / tall, (x + im.width) / wide, 1 - y / tall)
        x, shelf = x + im.width + room, max(shelf, im.height)
    return sheets, where
