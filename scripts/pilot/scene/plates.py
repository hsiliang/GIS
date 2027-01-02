"""Faces of signs, name plates and lamps, drawn on one sheet.

Symbols are the official drawings (data/standards/tw_sign_figures.json, made by sign_figures.py), never sketched here.
Name plates, bus stops and number plates have no official drawing for New Taipei: their layout was read from the walk
video. All words come from the caller at run time; the sheet stays in the private folder.

A face is "kind" or "kind:words". In words, "|" starts a new column, "/" a new line, "//" a new row of plates;
"<" or ">" in a column is an arrow at its left or right side, "<<" one with a stem. sheet() packs the faces, size() and outline() give metres.
"""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FIGURES = Path(__file__).resolve().parents[3] / "data/standards/tw_sign_figures.json"
FINE, DENSE = 2, 13.0         # supersampling; pixels per cm on the sheet (1300 per metre)
WIDE = 8192
# film colours as they look in daylight in the walk video; the rules give paint numbers only
RED, BLUE, GREEN, WHITE, BLACK, YELLOW = (172, 22, 46), (14, 78, 158), (0, 134, 92), (240, 241, 238), (20, 20, 22), (250, 186, 14)
DARK_GREEN = (0, 100, 62)
INK = {"red": RED, "blue": BLUE, "black": BLACK, "white": WHITE, "green": GREEN, "yellow": YELLOW}
# cm; measured against a 65 cm disc on the same post or from a known distance in the walk video
SIZE = {"name": (75, 35), "lane": (75, 35), "lane_en": (75, 35), "lane_arrow": (80, 38), "guide": (120, 80), "pair": (180, 62), "tall": (40, 130), "numbers": (176, 20),
        "note": (36, 60), "emblem": (33, 33), "fee": (52, 120), "direction": (190, 62), "bus": (26, 26), "stop_name": (26, 62),
        "routes": (48, 62), "board": (72, 48), "blank": (140, 120), "no_truck_right": (65, 65), "no_car_old": (65, 65), "pedestrians_plain": (90, 78.9), "lens": (30, 30), "ped": (30, 30)}
ROUND = {"emblem", "bus", "lens", "no_truck_right", "no_car_old"}
FONTS = {"zh": ("/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc"),
         "plain": ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"),
         "en": ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc")}


@lru_cache
def official():
    return json.loads(FIGURES.read_text(encoding="utf-8"))


@lru_cache(4096)
def font(kind, px):
    for f in FONTS[kind]:
        if Path(f).exists():
            return ImageFont.truetype(f, px)
    raise SystemExit("no font for signs found")


def split(face):
    kind, _, words = face.partition(":")
    return kind, words


def size(face):
    """Width and height in metres."""
    kind, words = split(face)
    if kind == "blank" and words:
        w, h = map(float, words.split("x"))
        return w / 100, h / 100
    w, h = official()["figures"][kind]["size"] if kind in official()["figures"] else SIZE[kind]
    if kind == "stop":
        w = h = 70 * math.cos(math.pi / 8)
    return w / 100, h / 100


@lru_cache
def loops(path, steps=20):
    """Closed lines of a path, curves cut into short pieces."""
    out, words, i, op = [], re.findall(r"[MLC]|-?\d*\.?\d+", path), 0, None
    while i < len(words):
        if words[i] in "MLC":
            op = words[i]
            i += 1
        n = 3 if op == "C" else 1
        p = np.array(words[i:i + 2 * n], float).reshape(-1, 2)
        i += 2 * n
        if op == "M":
            out.append([p[0]])
        elif op == "L":
            out[-1].append(p[0])
        else:
            t = np.linspace(0, 1, steps + 1)[1:, None]
            out[-1] += list((1 - t) ** 3 * out[-1][-1] + 3 * (1 - t) ** 2 * t * p[0] + 3 * (1 - t) * t * t * p[1] + t ** 3 * p[2])
    return [np.array(q) for q in out]


def rounded(w, h, r, steps=6):
    """Rectangle with round corners about the origin."""
    a = np.linspace(0, math.pi / 2, steps + 1)
    arc = np.column_stack([np.cos(a), np.sin(a)]) * r
    turn = [np.array([[c, s], [-s, c]]) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]
    mid = [(w / 2 - r, h / 2 - r), (-w / 2 + r, h / 2 - r), (-w / 2 + r, -h / 2 + r), (w / 2 - r, -h / 2 + r)]
    return np.concatenate([arc @ t + m for t, m in zip(turn, mid)])


def outline(face):
    """True edge of the plate in metres about its centre, y up, counter-clockwise."""
    kind, _ = split(face)
    w, h = size(face)
    figure = official()["figures"].get(kind.replace("_plain", ""))
    if kind == "stop":
        a = (np.arange(8) + 0.5) * math.pi / 4
        p = np.column_stack([np.cos(a), np.sin(a)]) * 0.35
    elif figure and figure["size"][0] in (90.0, 90) and figure["size"][1] < 90:
        red = max((q for ink, d in figure["shapes"] if ink == "red" for q in loops(d, 5)), key=lambda q: np.ptp(q[:, 0]))
        p = cv2.convexHull(red.astype(np.float32))[:, 0] * (0.01, -0.01)
        x, y = p.T
        if np.dot(x, np.roll(y, -1)) < np.dot(y, np.roll(x, -1)):
            p = p[::-1]
    elif kind in ROUND or (figure and w == h and kind != "one_way_ahead"):
        a = np.arange(48) * math.pi / 24
        p = np.column_stack([np.cos(a), np.sin(a)]) * w / 2
    elif kind in ("board", "ped"):
        p = rounded(w, h, 0.002, 1)
    else:
        p = rounded(w, h, 0.02 if h > 0.25 else 0.012, 4)
    return p


class Sheet:
    """A plate to paint on, in centimetres from its centre, y down."""

    def __init__(self, w, h, ground, dense=DENSE):
        self.w, self.h, self.k = w, h, dense * FINE
        self.px = (max(8, round(w * dense)) * FINE, max(8, round(h * dense)) * FINE)
        self.im = np.empty((self.px[1], self.px[0], 3), np.uint8)
        self.im[:] = ground

    def fill(self, polys, ink):
        p = [np.round(((np.asarray(q, float) + (self.w / 2, self.h / 2)) * self.k - 0.5) * 16).astype(np.int32) for q in polys]
        cv2.fillPoly(self.im, p, ink, cv2.LINE_AA, 4)

    def box(self, x, y, w, h, ink, r=0.0):
        self.fill([(rounded(w, h, r) if r else np.array([(-w, -h), (w, -h), (w, h), (-w, h)]) / 2) + (x, y)], ink)

    def frame(self, w, h, r, thick, ink, x=0.0, y=0.0):
        self.fill([rounded(w, h, r) + (x, y), rounded(w - 2 * thick, h - 2 * thick, max(r - thick, 0.05)) + (x, y)], ink)

    def disc(self, x, y, r, ink, hole=0.0):
        a = np.arange(96) * math.pi / 48
        ring = np.column_stack([np.cos(a), np.sin(a)])
        self.fill([ring * r + (x, y)] + ([ring * hole + (x, y)] if hole else []), ink)

    def figure(self, shapes, k=1.0, at=(0, 0), ink=None):
        for c, d in shapes:
            self.fill([q * k + at for q in loops(d)], ink or INK[c])

    def glyph(self, c, kind, x, y, w, h, ink):
        """One character stretched to w x h about (x, y)."""
        px = int(h * self.k * 1.25) + 2
        f = font(kind, px)
        a, b, e, d = f.getbbox(c)
        im = Image.new("L", (max(1, e - a), max(1, d - b)))
        ImageDraw.Draw(im).text((-a, -b), c, 255, f)
        self.stamp(im, x, y, w, h, ink)

    def stamp(self, mask, x, y, w, h, ink):
        W, H = max(1, round(w * self.k)), max(1, round(h * self.k))
        m = np.asarray(mask.resize((W, H), Image.LANCZOS), float)[..., None] / 255
        x0, y0 = round((x + self.w / 2) * self.k - W / 2), round((y + self.h / 2) * self.k - H / 2)
        a, b, c, d = max(x0, 0), max(y0, 0), min(x0 + W, self.px[0]), min(y0 + H, self.px[1])
        if c > a and d > b:
            part, m = self.im[b:d, a:c], m[b - y0:d - y0, a - x0:c - x0]
            self.im[b:d, a:c] = (part * (1 - m) + np.array(ink) * m).astype(np.uint8)

    def words(self, text, x, y, w, h, ink, kind=None, spread=False, latin="en"):
        """A line of height h, narrowed if it is longer than w; spread: Chinese characters fill the width evenly."""
        kind = kind or ("zh" if re.search(r"[\u3000-\u9fff]", text) else latin)
        px = max(8, int(h * self.k * (1.08 if kind == "zh" else 1.38)))
        if spread and len(text) > 1:
            cells = [s for s in re.findall(r"[A-Za-z0-9.]+|[^\sA-Za-z0-9]", text)]
            each = [font(latin if s.isascii() else "zh", int(h * self.k * (1.38 if s.isascii() else 1.08))) for s in cells]
            wide = [f.getlength(s) / self.k for s, f in zip(cells, each)]
            shrink = min(1.0, w / (sum(wide) * 1.04))
            gap = min((w - sum(wide) * shrink) / (len(cells) - 1), h * 0.9) if len(cells) > 1 else 0
            at = x - (sum(wide) * shrink + gap * (len(cells) - 1)) / 2
            for s, v in zip(cells, wide):
                self.words(s, at + v * shrink / 2, y, v * shrink * 1.01, h, ink, latin=latin)
                at += v * shrink + gap
            return
        f = font(kind, px)
        up, down = f.getbbox("國" if kind == "zh" else "H")[1::2]
        a, b, c, d = f.getbbox(text)
        low = max(down, d)
        im = Image.new("L", (max(1, c - a), max(1, low - min(up, b))))
        ImageDraw.Draw(im).text((-a, -min(up, b)), text, 255, f)
        k = h * self.k / (down - up)
        W = min((c - a) * k / self.k, w)
        H = im.height * k / self.k
        self.stamp(im, x, y - h / 2 - (up - min(up, b)) * k / self.k + H / 2, W, H, ink)

    def standard(self, text, x, y, h, ink, most=None):
        """Letters and figures of the standard alphabet of the rules, capital height h, centred; returns the width."""
        signs = official()["letters"]
        need = sum(signs[c]["left"] + signs[c]["width"] + signs[c]["right"] if c in signs else 0.4 for c in text) * h
        k = min(1.0, most / need) if most else 1.0
        at = x - need * k / 2
        for c in text:
            if c not in signs:
                if c == ".":
                    self.box(at + 0.14 * h * k, y + 0.4 * h, 0.2 * h * k, 0.2 * h, ink)
                at += 0.4 * h * k
                continue
            s = signs[c]
            self.fill([q * (h * k, h) + (at + s["left"] * h * k, y + h / 2) for q in loops(s["path"])], ink)
            at += (s["left"] + s["width"] + s["right"]) * h * k
        return need * k

    def done(self, face=None):
        return Image.fromarray(self.im).resize((self.px[0] // FINE, self.px[1] // FINE), Image.BOX)


def box_of(shapes):
    p = np.concatenate([q for _, d in shapes for q in loops(d)])
    return p.min(0), p.max(0)


def regulation(kind, words, dense):
    figure = official()["figures"][kind]
    shapes = [s for s in figure["shapes"]]
    w, h = (v * 100 for v in size(kind))
    s = Sheet(w, h, WHITE, dense)
    if kind == "stop":
        s.fill([outline(kind) * (100, -100)], WHITE)
    if kind in ("limit", "height", "weight") and words:
        red = [x for x in shapes if x[0] == "red"]
        black = [x for x in shapes if x[0] == "black"]
        s.figure(red)
        if kind == "limit":
            lo, hi = box_of(black)
            s.standard(words, (lo + hi)[0] / 2, (lo + hi)[1] / 2, (hi - lo)[1], BLACK, (hi - lo)[0] * 1.08)
            return s.done()
        # large figure, point, small figure, two characters of the unit; the limit for height also has two wedges
        size_of = [(x, *box_of([x])) for x in black]
        wedges = [x for x, lo, hi in size_of if abs((lo + hi)[1] / 2) > 15]
        unit = sorted([(x, lo, hi) for x, lo, hi in size_of if x not in wedges and lo[0] > 4 and (hi - lo)[1] < 8 and (hi - lo)[1] > 2.5], key=lambda t: t[1][0])[-2:]
        digit = [(x, lo, hi) for x, lo, hi in size_of if x not in wedges and not any(x is u[0] for u in unit) and (hi - lo)[1] > 5]
        digit = sorted(digit, key=lambda t: t[1][0])
        s.figure(wedges + [u[0] for u in unit])
        whole, _, part = words.partition(".")
        if not part:
            lo, hi = digit[0][1], digit[0][2]
            s.standard(whole, (lo[0] + digit[-1][2][0]) / 2, (lo + hi)[1] / 2, (hi - lo)[1], BLACK, digit[-1][2][0] - lo[0] + 2)
        for text, (_, lo, hi) in zip((whole, part) if part else (), digit):
            s.standard(text, (lo + hi)[0] / 2, (lo + hi)[1] / 2, (hi - lo)[1], BLACK)
        if part:
            lo, hi = digit[-1][1], digit[-1][2]
            s.disc((digit[0][2][0] + lo[0]) / 2, hi[1] - 0.9, 0.9, BLACK)
        return s.done()
    if kind == "slow" or not words:
        s.figure(shapes)
    return s.done()


def no_truck_right(dense):
    """Seen in the walk video: a large "no right turn" arrow, under its bar a lorry and a lorry with trailer; the bar of the sign lies over the arrow."""
    f = official()["figures"]
    s = Sheet(65, 65, WHITE, dense)
    arrow = [x for x in f["no_right"]["shapes"] if x[0] == "black"]
    lo, hi = box_of(arrow)
    s.figure(arrow, 27 / (hi - lo)[0], np.array([1.2, 1.1]) - (lo + hi) / 2 * 27 / (hi - lo)[0])
    s.figure([x for x in f["no_right"]["shapes"] if x[0] == "red"])
    for kind, at, wide in (("no_truck", (7.6, -1.6), 14.0), ("no_trailer", (5.2, 9.0), 20.5)):
        own = [x for x in f[kind]["shapes"] if x[0] != "red"]
        lo, hi = box_of(own)
        k = wide / (hi - lo)[0]
        s.figure(own, k, np.array(at) - (lo + hi) / 2 * k)
    return s.done()


def no_car_old(dense):
    """Older drawing of "no cars" that still stands in the area: round fenders and lamps, measured in the walk video."""
    s = Sheet(65, 65, WHITE, dense)
    s.figure([x for x in official()["figures"]["no_car"]["shapes"] if x[0] == "red"])
    bow = lambda x0, x1, y, rise: [(x0 + (x1 - x0) * t, y - rise * math.sin(math.pi * t)) for t in np.linspace(0, 1, 15)]
    s.fill([np.array([(-10.4, -2.2), (-8.0, -11.2), (-7.2, -11.8), (10.4, -11.8), (11.2, -11.2), (13.2, -2.2)]),
            np.array([(-9.0, -2.2), (-6.9, -10.5), (9.9, -10.5), (11.9, -2.2)])], BLACK)
    hood = bow(-10.6, 13.4, -1.6, 2.6)
    body = [(-14.9, 5.6), (-14.9, 1.0), *[(-11.2 - 3.7 * math.cos(a), 1.0 - 2.8 * math.sin(a)) for a in np.linspace(0, math.pi / 2, 6)], *hood, *[(13.7 + 3.7 * math.sin(a), 1.0 - 2.8 * math.cos(a)) for a in np.linspace(0, math.pi / 2, 6)], (17.4, 5.6)]
    s.fill([np.array(body)], BLACK)
    for x in (-10.9, 13.4):
        s.disc(x, 1.3, 2.1, WHITE)
        s.disc(x, 1.3, 1.5, (214, 214, 210))
        s.box(x + (0.8 if x < 0 else -0.8), 9.8, 4.2, 4.0, BLACK, 0.9)
    s.box(1.25, 6.2, 32.3, 1.3, WHITE)
    s.box(1.25, 7.8, 32.3, 1.9, BLACK)
    return s.done()


def pedestrians_plain(dense):
    """Article 41 as it stands on the arm in the walk video: the walker without a hat, one dashed line."""
    shapes = official()["figures"]["pedestrians"]["shapes"]
    s = Sheet(90, 78.9, WHITE, dense)
    red, lines, *walker = shapes
    s.figure([red, *walker])
    lower = [q for q in loops(lines[1]) if q[:, 1].min() > 20]
    s.fill(lower, BLACK)
    lo, _ = box_of(walker)
    s.box(0, lo[1] + 2.5, 12, 5.2, WHITE)
    a = np.linspace(0, 2 * math.pi, 40)
    s.fill([np.column_stack([-0.2 + 2.1 * np.cos(a), lo[1] + 3.2 + 2.8 * np.sin(a)])], BLACK)
    return s.done()


def arrow(s, x, y, h, left, ink=WHITE, stem=False):
    k = -1 if left else 1
    if stem:
        s.box(x - k * h * 0.4, y, h * 0.7, h * 0.4, ink)
    s.fill([np.array([(-k * h * 0.3, -h / 2), (k * h * 0.3, 0), (-k * h * 0.3, h / 2)]) + (x, y)], ink)


def column(s, text, x, y, w, h, tall_zh, tall_en, ink=WHITE):
    """Lines one below the other, Chinese large and English small, with an arrow at the side."""
    left, right = "<" in text, ">" in text
    lines = re.sub("[<>]", "", text).split("/")
    heights = [tall_zh[min(i, len(tall_zh) - 1)] if re.search(r"[\u3000-\u9fff]", t) else tall_en for i, t in enumerate(lines)]
    gap = (h - sum(heights)) / (len(lines) + 1)
    at = y - h / 2
    shift = 0.045 * w * (left - right)
    for t, high in zip(lines, heights):
        at += gap
        s.words(t, x + shift, at + high / 2, w * (0.76 if left or right else 0.86), high, ink, spread=bool(re.search(r"[\u3000-\u9fff]", t)))
        at += high + gap * 0
    if left or right:
        arrow(s, x + (-w / 2 + 5.5 if left else w / 2 - 5.5), y - h * 0.04, min(15, h * 0.3), left, stem="<<" in text or ">>" in text)


def street(kind, words, dense):
    """Name plates of New Taipei as the walk video shows them."""
    w, h = SIZE[kind]
    s = Sheet(w, h, GREEN, dense)
    if kind == "lane":      # green band, below it the lane in a yellow capsule with a green line on a pale ground
        road, lane = words.split("|")
        s.box(0, h * 0.24, w, h * 0.52, (214, 220, 214))
        s.words(road, 0, -h * 0.245, w * 0.86, h * 0.31, WHITE, spread=True)
        s.box(0, h * 0.235, w * 0.90, h * 0.46, GREEN, h * 0.229)
        s.box(0, h * 0.235, w * 0.90 - 1.6, h * 0.46 - 1.6, YELLOW, h * 0.229 - 0.8)
        s.words(lane, 0, h * 0.235, w * 0.72, h * 0.30, BLACK, spread=True, latin="plain")
    elif kind == "lane_en":  # three bands: street, lane in both languages, street in English
        road, lane, english = words.split("|")
        s.box(0, 0, w, h * 0.38, YELLOW)
        s.words(road, 0, -h * 0.345, w * 0.84, h * 0.21, WHITE, spread=True)
        m = re.match(r"([A-Za-z. ]*?)\s*([\d\-之]+)\s*(\D*)$", lane)
        word, number, kind_ = m.groups() if m else ("", lane, "")
        s.words(word.strip(), -w * 0.30, 0, w * 0.24, h * 0.22, BLACK, latin="plain")
        s.words(number, w * 0.045, 0, w * 0.33, h * 0.24, BLACK, latin="plain")
        s.words(kind_, w * 0.335, 0, w * 0.17, h * 0.27, BLACK)
        s.words(english, 0, h * 0.34, w * 0.84, h * 0.17, WHITE)
    elif kind == "lane_arrow":
        s.im[:] = DARK_GREEN
        s.frame(w - 1, h - 1, 1.5, 0.7, WHITE)
        road, lane, english = words.split("|")
        s.words(road, -w * 0.04, -h * 0.25, w * 0.76, h * 0.24, WHITE, spread=True)
        s.words(lane, 0, h * 0.06, w * 0.56, h * 0.25, WHITE, spread=True)
        s.words(english, 0, h * 0.35, w * 0.88, h * 0.13, WHITE)
        arrow(s, w * 0.43, 0, h * 0.3, False)
    elif kind == "name":
        s.frame(w - 1, h - 1, 1.5, 0.7, WHITE)
        zh, _, english = words.partition("|")
        s.words(zh, 0, -h * 0.15 if english else 0, w * 0.84, h * (0.38 if english else 0.46), WHITE, spread=True)
        if english:
            s.words(english, 0, h * 0.28, w * 0.86, h * 0.17, WHITE)
    elif kind == "tall":    # article 99, "25.1": characters one below the other, arrow on top
        s.frame(w - 1.4, h - 1.4, 2, 0.9, WHITE)
        zh, _, english = words.partition("|")
        up = zh.startswith("^")
        zh = zh.strip("^")
        top, low = h * (0.13 if up else 0.05), h * (0.86 if english else 0.96)
        if up:
            s.fill([np.array([(0, -5), (9, 5), (-9, 5)]) + (0, -h / 2 + h * 0.075)], WHITE)
        step = (low - top) / len(zh)
        high = min(step * 0.74, w * 0.62)
        for i, c in enumerate(zh):
            s.words(c, 0, -h / 2 + top + (i + 0.5) * step, w * 0.7, high, WHITE)
        for i, t in enumerate(english.split("/") if english else ()):
            s.words(t, 0, h / 2 - h * 0.115 + i * h * 0.055, w * 0.8, h * 0.036, WHITE)
    else:                   # guide, pair: on an arm over the road
        s.frame(w - 1.4, h - 1.4, 2.5, 0.9, WHITE)
        rows = words.split("//")
        high = h / len(rows)
        for i, row in enumerate(rows):
            y = -h / 2 + (i + 0.5) * high
            cols = row.split("|")
            if i:
                s.box(0, y - high / 2, w - 3, 0.9, WHITE)
            for j, c in enumerate(cols):
                tall = {1: (high * 0.40, high * 0.3)}.get(c.count("/"), (high * 0.23, high * 0.18))
                column(s, c, -w / 2 + (j + 0.5) * w / len(cols), y, w / len(cols), high * 0.94, tall, high * (0.21 if c.count("/") == 1 else 0.10))
                if j:
                    s.box(-w / 2 + j * w / len(cols), y, 0.9, high * 0.84, WHITE)
    return s.done()


def note(kind, words, dense):
    """Auxiliary plates, article 136: white, black words, black line, round corners. Columns run from right to left."""
    w, h = SIZE[kind]
    s = Sheet(w, h, WHITE, dense)
    line = 1.0
    s.frame(w - 1.6, h - 1.6, 2.2, line, BLACK)
    if kind == "note":
        cols = [re.findall(r"\d+|.", c) for c in words.split("|")]
        step = (h - 7) / max(map(len, cols))
        for j, col in enumerate(cols):
            x = (w - 6) * (0.5 - (j + 0.5) / len(cols))
            each = (h - 7) / len(col)
            for i, c in enumerate(col):
                high = min(step * 0.86, (w - 6) / len(cols) * 0.84)
                s.words(c, x, -h / 2 + 3.5 + (i + 0.5) * each, high, high * (0.8 if c.isdigit() else 1), BLACK)
    else:                   # house numbers to either side
        cols = words.split("|")
        for j, col in enumerate(cols):
            x = -w / 2 + (j + 0.5) * w / len(cols)
            if j:
                s.box(x - w / len(cols) / 2, 0, line, h - 3, BLACK)
            lines = col.split("/")
            for i, t in enumerate(lines):
                s.words(t.replace("-", "–"), x, (i - (len(lines) - 1) / 2) * h * 0.36, w / len(cols) * 0.8, h * 0.24, BLACK, "en")
    return s.done()


def wave(r0, r1, a0, a1, at, thin=1.0):
    """A crescent from angle a0 to a1 that thins out towards its end."""
    a = np.radians(np.linspace(a0, a1, 40))
    grow = np.linspace(thin, 1, 40)
    mid = (r0 + r1) / 2
    out, inn = mid + (r1 - mid) * grow, mid - (mid - r0) * grow
    ring = np.column_stack([np.cos(a), -np.sin(a)])
    return np.concatenate([ring * out[:, None], (ring * inn[:, None])[::-1]]) + at


def things(kind, words, dense):
    w, h = (v * 100 for v in size(f"{kind}:{words}"))
    if kind == "emblem":    # white disc with a red rim: two green peaks inside blue strokes, district below at the left
        s = Sheet(w, h, WHITE, dense)
        s.disc(0, 0, w / 2, (196, 40, 62), w / 2 - 1.3)
        c = (0.0, -0.6)
        s.fill([wave(8.6, 12.4, 112, -86, c, 0.12)], (16, 62, 140))
        for r, a0, a1 in ((12.0, 205, 128), (10.5, 212, 122), (9.1, 218, 116)):
            s.fill([wave(r - 0.5, r + 0.4, a0, a1, c, 0.5)], (16, 62, 140))
        for peak in ([(-3.0, -1.6), (-1.1, 4.0), (-5.4, 4.0)], [(0.0, -7.4), (4.4, 4.0), (-0.3, 4.0), (-2.3, -2.2)], [(2.0, -6.0), (3.0, -6.6), (7.0, 4.0), (5.4, 4.0)]):
            s.fill([np.array(peak) + c], (10, 128, 84))
        if words:
            s.words(words, -4.6, 9.0, 8.0, 3.4, (40, 60, 70), "zh")
    elif kind == "fee":     # blue plate with a car and a red field; the small print cannot be read in the video
        s = Sheet(w, h, WHITE, dense)
        s.box(0, -h * 0.11, w - 3, h * 0.755, (22, 92, 156), 2)
        s.box(0, h * 0.385, w - 3, h * 0.205, (196, 34, 56), 2)
        car = [x for x in official()["figures"]["no_car"]["shapes"] if x[0] == "black"]
        lo, hi = box_of(car)
        k = 20 / (hi - lo)[0]
        s.figure(car, k, np.array([0, -h * 0.385]) - (lo + hi) / 2 * k, WHITE)
        for y, wide, high in ((-0.275, .5, 5), (-0.20, .66, 5), (-0.125, .5, 5), (-0.055, .72, 2.4), (-0.015, .72, 2.4), (0.025, .6, 2.4), (0.085, .72, 2.4), (0.125, .72, 2.4), (0.165, .5, 2.4), (0.34, .7, 4), (0.395, .7, 4), (0.44, .5, 2.4)):
            n = int(w * wide / high)
            for i in range(n):
                s.frame(high * 0.74, high * 0.86, 0.3, high * 0.13, WHITE, (i - (n - 1) / 2) * high, h * y)
                s.box((i - (n - 1) / 2) * high, h * y, high * 0.7, high * 0.11, WHITE)
    elif kind == "direction":  # blue board, arrow ahead at the left; its words cannot be read in the video
        s = Sheet(w, h, BLUE, dense)
        s.frame(w - 1.4, h - 1.4, 2.5, 0.9, WHITE)
        s.fill([np.array([(0, -14), (9, -3), (3.5, -3), (3.5, 14), (-3.5, 14), (-3.5, -3), (-9, -3)]) + (-w * 0.42, 0)], WHITE)
    elif kind == "bus":     # blue disc with the bus of the official figure
        s = Sheet(w, h, (34, 110, 176), dense)
        s.disc(0, 0, w / 2 - 0.7, WHITE, w / 2 - 1.5)
        bus = [x for x in official()["figures"]["bus_station"]["shapes"] if x[0] == "black"]
        lo, hi = box_of(bus)
        k = 14 / (hi - lo)[0]
        s.figure(bus, k, -(lo + hi) / 2 * k, WHITE)
    elif kind == "stop_name":
        s = Sheet(w, h, (24, 86, 142), dense)
        zh, _, english = words.partition("|")
        zh = re.sub(r"[（(].*", "", zh) or "公車站"
        high = min(h * 0.7 / len(zh), w * 0.5)
        for i, c in enumerate(zh):
            s.words(c, 0, -h * 0.42 + (i + 0.5) * h * 0.74 / len(zh), w * 0.6, high * 0.84, WHITE)
        s.words(english, 0, h * 0.40, w * 0.9, 2.6, WHITE)
    elif kind == "routes":  # white plate for route numbers, left empty: few can be read in the video; English name of the stop at the foot
        s = Sheet(w, h, (236, 240, 242), dense)
        s.box(0, h * 0.44, w, h * 0.12, (52, 148, 168))
        s.words(words, 0, h * 0.44, w * 0.8, 3.6, WHITE)
    elif kind == "board":   # arrival times: an LED panel; its content changes, so it is left dark
        s = Sheet(w, h, (16, 17, 18), dense)
        s.box(0, 0, w - 7, h - 7, (70, 76, 76))
    else:                   # front never seen: bare aluminium
        s = Sheet(w, h, (168, 172, 174), dense)
    return s.done()


SEVEN = {"0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg", "5": "acdfg", "6": "acdefg", "7": "abc", "8": "abcdefg", "9": "abcdfg"}
BARS = {"a": (0, -1, 1), "b": (.5, -.5, 0), "c": (.5, .5, 0), "d": (0, 1, 1), "e": (-.5, .5, 0), "f": (-.5, -.5, 0), "g": (0, 0, 1)}


def digits(mask, text, high, x=0.0):
    """Seven-bar numbers as in the figures of articles 203 and 204, as a mask."""
    wide = high * 0.5
    for i, c in enumerate(text):
        at = x + (i - (len(text) - 1) / 2) * wide * 1.45
        for b in SEVEN[c]:
            bx, by, flat = BARS[b]
            size_ = (wide * 0.86, high * 0.115) if flat else (high * 0.115, high * 0.40)
            mask.box(at + bx * wide, by * high / 2, *size_, (255,) * 3)


def lamp(kind, words, dense):
    """Lenses as they look from the street: rows of light points behind a clear disc; dark ones grey."""
    s = Sheet(30, 30, (46, 50, 52) if kind == "lens" else (150, 153, 154), dense)
    state, _, number = words.partition("-")
    if state == "off":
        return s.done()
    mask = Sheet(30, 30, (0, 0, 0), dense)
    if kind == "lens" and state != "count":
        mask.disc(0, 0, 14.4, (255,) * 3)
    elif state == "count":
        digits(mask, number, 15 if kind == "lens" else 20)
    else:
        lo, hi = box_of([["", official()["walkers"][state]]])
        k = 25 / (hi - lo)[1]
        mask.fill([q * k - (lo + hi) / 2 * k for q in loops(official()["walkers"][state])], (255,) * 3)
    light = {"red": (255, 18, 14), "yellow": (255, 150, 0), "green": (0, 240, 140), "stand": (255, 24, 24), "walk": (0, 240, 90), "count": (255, 24, 14) if kind == "lens" else (255, 190, 0)}[state]
    step, r = (1.5, 0.55) if kind == "lens" else (0.9, 0.42)
    yy, xx = np.mgrid[:s.px[1], :s.px[0]] / s.k
    row = np.floor(yy / step)
    dot = (np.hypot((xx + (row % 2) * step / 2) % step - step / 2, yy % step - step / 2) < r)[..., None]
    on = mask.im[..., :1] / 255.0
    base = s.im * (1 - on) + np.array(light) * (0.35 if kind == "lens" else 0.55) * on
    s.im = np.where(dot & (on > 0.5), np.array(light, np.uint8), base.astype(np.uint8)).astype(np.uint8)
    return s.done()


VARIANTS = {"no_truck_right": no_truck_right, "no_car_old": no_car_old, "pedestrians_plain": pedestrians_plain}


def face(name, dense=DENSE):
    """One face as an RGB picture with the true proportions of the plate."""
    kind, words = split(name)
    if kind in VARIANTS:
        return VARIANTS[kind](dense)
    if kind in official()["figures"]:
        return regulation(kind, words, dense)
    if kind in ("name", "lane", "lane_en", "lane_arrow", "guide", "pair", "tall"):
        return street(kind, words, dense)
    if kind in ("note", "numbers"):
        return note(kind, words, dense)
    if kind in ("lens", "ped"):
        return lamp(kind, words, dense)
    return things(kind, words, dense)


def name_face(name, english=""):
    """Plate for the name of a street: a lane gets the yellow capsule, a street is plain green."""
    m = re.match(r"(.*?[路街道](?:[一二三四五六七八九十]+段)?)(\d.*)$", name)
    return f"lane:{m[1]}|{m[2]}" if m else f"name:{name}|{english}" if english else f"name:{name}"


def sheet(names, file, most=60e6):
    """Writes the sheet; returns {face: (left, bottom, right, top)} as parts of its width and height."""
    names = sorted(set(names))
    dense = DENSE
    while sum(size(n)[0] * size(n)[1] * 1e4 * dense ** 2 for n in names) > most:
        dense *= 0.9
    done = sorted(((n, face(n, dense)) for n in names), key=lambda t: -t[1].height)
    x = y = row = 0
    at = {}
    wide = max([2048, *(im.width + 8 for _, im in done)]) if sum(im.width * im.height for _, im in done) < 3e6 else WIDE
    for n, im in done:
        if x + im.width + 8 > wide:
            x, y, row = 0, y + row, 0
        at[n] = (x + 4, y + 4)
        x, row = x + im.width + 8, max(row, im.height + 8)
    high = y + row
    out = np.zeros((high, wide, 3), np.uint8)
    for n, im in done:  # the edge is repeated outwards, so that no other colour bleeds in
        a = np.pad(np.asarray(im), ((4, 4), (4, 4), (0, 0)), "edge")
        px, py = at[n]
        out[py - 4:py - 4 + a.shape[0], px - 4:px - 4 + a.shape[1]] = a
    Image.fromarray(out).save(Path(file))
    return {n: (at[n][0] / wide, 1 - (at[n][1] + im.height) / high, (at[n][0] + im.width) / wide, 1 - at[n][1] / high) for n, im in done}
