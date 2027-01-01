"""Road markings: find where paint is visible, then draw it with the sizes of the national rules.

The rules (data/standards) give sizes, never places. A place needs evidence:
  seen      the paint shows in at least one orthophoto, tested against chance
  mapped    OpenStreetMap says so, but no photo shows it
  rule      the rules ask for it and nothing shows it: not drawn by default
A 10 cm line is much thinner than a photo pixel (0.27 m). It becomes visible by averaging along the road.
"""
import math

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from ..common import standards


# --- evidence ------------------------------------------------------------------------------------

def paint_index(rgb, colour):
    """How yellow (or white) a pixel is compared with the road around it; robust units, about 1 = usual noise."""
    f = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), 0.5)
    r, g, b = (f[:, :, i] for i in range(3))
    v = (r + g) / 2 - b if colour == "yellow" else np.minimum(np.minimum(r, g), b)
    v = v - cv2.medianBlur(v.astype(np.float32), 5) if colour == "white" else v - cv2.blur(v, (15, 15))
    size = cv2.blur(np.abs(v), (41, 41)) + 1.0
    return np.clip(v / size, -4, 4).astype(np.float32)


def straightened(index, raster, line, half, step=1.0, across=0.15):
    """The strip along a line as an image: rows = distance along the line, columns = offset (left positive)."""
    d = np.arange(step / 2, line.length, step)
    off = np.arange(-half, half + across / 2, across)
    p = np.array([line.interpolate(x).coords[0][:2] for x in d])
    a = np.array([line.interpolate(max(0, x - 1.5)).coords[0][:2] for x in d])
    b = np.array([line.interpolate(min(line.length, x + 1.5)).coords[0][:2] for x in d])
    u = (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-9)[:, None]
    x = p[:, 0, None] - u[:, 1, None] * off
    y = p[:, 1, None] + u[:, 0, None] * off
    c, r = raster.to_pixels(x.ravel(), y.ravel())
    img = cv2.remap(index, np.float32(c - 0.5).reshape(x.shape), np.float32(r - 0.5).reshape(x.shape), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img, d, off, (x, y)


def _best_path(img, across, wander=0.06, stiff=1.2):
    """The connected path of highest mean value: one offset per row, moving at most a little per row."""
    n, m = img.shape
    reach = max(1, int(round(wander / across)) + 1)
    cost, back = img[0].copy(), np.zeros((n, m), int)
    for i in range(1, n):
        best, arg = np.full(m, -np.inf), np.zeros(m, int)
        for s in range(-reach, reach + 1):
            v = np.full(m, -np.inf)
            if s >= 0:
                v[s:] = cost[:m - s]
            else:
                v[:s] = cost[-s:]
            v = v - stiff * abs(s)
            hit = v > best
            best[hit], arg[hit] = v[hit], s
        cost, back[i] = best + img[i], arg
    j = int(np.argmax(cost))
    path = [j]
    for i in range(n - 1, 0, -1):
        j -= back[i, j]
        path.append(j)
    path = np.array(path[::-1])
    return path, float(img[np.arange(n), path].mean())


def trace_paint(img, across, smooth=9):
    """Find one painted line in a straightened strip.

    Returns {"path", "value", "chance", "along"}: `chance` is the best value that the same search finds in the
    same strip turned negative and in the strip with its rows shuffled sideways, so a noisy road has a high bar.
    """
    k = np.ones((smooth, 1), np.float32) / smooth
    soft = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)
    path, value = _best_path(soft, across)
    rng, chance = np.random.default_rng(0), []
    chance.append(_best_path(-soft, across)[1])
    for _ in range(4):
        rolled = np.vstack([np.roll(img[i:i + smooth], rng.integers(img.shape[1]), 1) for i in range(0, len(img), smooth)])
        chance.append(_best_path(cv2.filter2D(rolled, -1, k, borderType=cv2.BORDER_REPLICATE), across)[1])
    return {"path": path, "value": value, "chance": float(max(chance)), "along": img[np.arange(len(img)), path]}


def is_dashed(along, step=1.0, period=10.0):
    """True if the strength along a line repeats every 10 m (4 m paint, 6 m gap), False if it does not, None if short."""
    n = int(len(along) * step // period * period / step)
    if n * step < 3 * period:
        return None
    v = along[:n] - along[:n].mean()
    f = np.abs(np.fft.rfft(v))
    k = int(round(n * step / period))
    others = np.delete(f[1:], [i - 1 for i in (k - 1, k, k + 1) if 1 <= i < len(f)])
    return bool(f[k] > 3 * np.median(others) and f[k] == f[1:].max())


def bar_period(patch, across, lo=0.75, hi=1.25):
    """Strength of a regular pattern of bars across the road, compared with other periods. patch: rows along the
    road, columns across it. Returns (ratio, period in metres)."""
    v = patch.mean(0)
    v = (v - np.convolve(v, np.ones(15) / 15, "same")) * np.hanning(len(v))
    f = np.abs(np.fft.rfft(v, 1024))
    p = np.concatenate([[np.inf], 1024 * across / np.arange(1, len(f))])
    band, other = (p >= lo) & (p <= hi), ((p > 0.55) & (p < lo * 0.85)) | ((p > hi * 1.2) & (p < 4))
    k = np.flatnonzero(band)[int(np.argmax(f[band]))]
    return float(f[k] / (np.sqrt((f[other] ** 2).mean()) + 1e-9)), float(p[k])


def bar_layout(img, d, off, period, inside):
    """Fit a ladder crosswalk to a straightened strip whose bar period is known.

    The strip is multiplied by a wave of that period and smoothed; where the result is strong, there are bars.
    Returns {"middle", "skew", "phase", "length", "strength"}: distance along the road of the crosswalk's middle
    line at offset 0, its slope (metres along per metre across), the offset of one bar, and the length of the
    bars; or None if the strong area is not one band."""
    step, across = float(d[1] - d[0]), float(off[1] - off[0])
    v = (img - cv2.blur(img, (max(3, int(round(period / across))) | 1, 1))) * inside
    z = v * np.exp(-2j * np.pi * off / period)
    kx, ky = int(round(3 * 0.9 / across)) * 2 + 1, int(round(3 * 0.35 / step)) * 2 + 1
    soft = cv2.GaussianBlur(z.real, (kx, ky), 0.9 / across) + 1j * cv2.GaussianBlur(z.imag, (kx, ky), 0.9 / across)
    m = np.abs(soft)
    top = np.percentile(m[:, inside], 99.5)
    on = (m >= 0.5 * top) & inside
    rows, cols, lengths = [], [], []
    for j in np.flatnonzero(inside)[::3]:
        k = np.flatnonzero(on[:, j])
        if len(k) >= 1.2 / step:
            rows.append(d[k].mean())
            cols.append(off[j])
            lengths.append(len(k) * step)
    if len(rows) < 8 or np.ptp(cols) < 2.0:
        return None
    a, w = np.column_stack([np.ones(len(cols)), cols]), np.ones(len(cols))
    for _ in range(10):
        x = np.linalg.lstsq(a * np.sqrt(w)[:, None], np.array(rows) * np.sqrt(w), rcond=None)[0]
        left = np.abs(np.array(rows) - a @ x)
        w = 1 / (1 + (left / 0.6) ** 2) ** 2
    if np.median(left) > 0.8 or abs(x[1]) > 1.2:
        return None
    band = on & (np.abs(d[:, None] - (x[0] + x[1] * off)) < 1.5)
    phase = -float(np.angle((z * band).sum())) * period / (2 * np.pi)
    return {"middle": float(x[0]), "skew": float(x[1]), "phase": phase, "length": float(np.median(lengths)), "strength": float(top),
            "span": tuple(float(q) for q in np.percentile(cols, [2, 98]))}


# --- drawing with the sizes of the rules -----------------------------------------------------------

def _band(line, left, right):
    """Polygon between two offsets of a line (left positive)."""
    a, b = line.offset_curve(left) if left else line, line.offset_curve(right) if right else line
    if a.is_empty or b.is_empty or a.geom_type != "LineString" or b.geom_type != "LineString":
        return Polygon()
    p = Polygon([*a.coords, *reversed(b.coords)])
    return p if p.is_valid else p.buffer(0)


def _pieces(line, dash, gap):
    at, out = 0.0, []
    while at < line.length - 0.05:
        end = min(line.length, at + dash)
        out.append((at, end))
        at += dash + gap
    return out


def _sub(line, a, b):
    from shapely.ops import substring
    return substring(line, a, b)


def smoothed(line, sigma=6.0, step=1.0, most=0.6):
    """The same line without kinks: a painted line bends gently, a traced one has corners. Ends stay; no point
    moves more than about `most` metres. Where the full width would move it further, the width shrinks there:
    cutting the movement off instead would keep the kink."""
    if line.length < 3 * sigma:
        return line
    n = max(2, round(line.length / step))
    p = np.array([line.interpolate(i / n, normalized=True).coords[0] for i in range(n + 1)])
    k = min(n, math.ceil(3 * sigma / step))
    far = np.vstack([2 * p[0] - p[k:0:-1], p, 2 * p[-1] - p[-2:-k - 2:-1]])  # point mirror: the ends do not move
    apart = (np.arange(-k, k + 1) * step)[None]
    near = np.arange(n + 1)[:, None] + np.arange(2 * k + 1)[None]

    def blur(widths):
        w = np.exp(-0.5 * (apart / widths[:, None]) ** 2)
        return (far[near] * (w / w.sum(1, keepdims=True))[:, :, None]).sum(1)
    fits = np.full(n + 1, 0.3)
    for s in sigma * np.array([0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]):
        fits = np.where(np.hypot(*(blur(np.full(n + 1, s)) - p).T) <= most, s, fits)
    low = np.pad(fits, k, mode="edge")[near].min(1)
    even = np.pad(low, k, mode="edge")[near].mean(1)
    return LineString(blur(np.minimum(even, sigma))).simplify(0.004)


def draw_line(code, line, table=None):
    """Polygons of a lengthwise marking along its middle line, from data/standards."""
    m = standards.marking(code, table)
    p = {k: standards.number(v) for k, v in m["params"].items()}
    w, kind = p["line_width"], m["pattern"]
    if kind == "solid":
        return [_band(line, w / 2, -w / 2)]
    if kind == "dashed":
        return [_band(_sub(line, a, b), w / 2, -w / 2) for a, b in _pieces(line, p["dash"], p["gap"])]
    if kind in ("double_solid", "double_dashed"):
        c, parts = p["clear_between"] / 2, [line]
        if kind == "double_dashed":
            parts = [_sub(line, a, b) for a, b in _pieces(line, p["dash"], p["gap"])]
        return [q for s in parts for q in (_band(s, c + w, c), _band(s, -c, -c - w))]
    raise ValueError(f"{code} is not drawn along a line")


def draw_crosswalk(middle, direction, width, length=None, gap=None, table=None, skew=0.0, phase=None):
    """Bars of a ladder crosswalk. middle: centre point; direction: unit vector of the traffic; width: road width.
    The bars run along the traffic; bars that would stick out of the road width are left out. skew: metres along
    the road per metre to the left, for a crosswalk that is not square to the road. phase: offset of any one bar
    from the middle; without it the bars are centred."""
    p = standards.marking("crosswalk_ladder", table)["params"]
    bar, gap = p["bar_width"]["value"], gap or standards.number(p["bar_gap"])
    length = length or standards.number(p["bar_length"])
    if not p["bar_gap"]["min"] - 1e-9 <= gap <= p["bar_gap"]["max"] + 1e-9 or not p["bar_length"]["min"] <= length <= p["bar_length"]["max"]:
        raise ValueError("crosswalk outside the limits of the rules")
    ux, uy = direction
    pitch, room = bar + gap, (width - bar) / 2
    if phase is None:
        n = int((width + gap) // pitch)
        at = [(i - (n - 1) / 2) * pitch for i in range(n)]
    else:
        first = math.ceil((-room - phase) / pitch - 1e-9)
        at = [phase + i * pitch for i in range(first, int(math.floor((room - phase) / pitch + 1e-9)) + 1)]
    out = []
    for o in at:
        cx, cy = middle[0] - uy * o + ux * skew * o, middle[1] + ux * o + uy * skew * o
        out.append(Polygon([(cx + s * ux * length / 2 - t * uy * bar / 2, cy + s * uy * length / 2 + t * ux * bar / 2)
                            for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    return out


def within(bars, middle, direction, span):
    """Bars whose offset from the middle (left positive) lies in the span that a photo shows."""
    ux, uy = direction
    return [b for b in bars if span[0] - 0.5 <= (b.centroid.y - middle[1]) * ux - (b.centroid.x - middle[0]) * uy <= span[1] + 0.5]


def draw_stop_line(middle, direction, left, right, table=None):
    """One bar across the approach lanes; left, right: offsets of its ends from the middle, metres (left positive)."""
    w = standards.number(standards.marking("stop_line", table)["params"]["line_width"])
    ux, uy = direction
    return Polygon([(middle[0] + s * ux * w / 2 - o * uy, middle[1] + s * uy * w / 2 + o * ux)
                    for s, o in ((-1, right), (1, right), (1, left), (-1, left))])


def draw_arrow(kind, tip, direction, table=None):
    """Straight arrow of article 188, tip first. Only `straight` is drawn; the curved ones need the figure's arcs."""
    if kind != "straight":
        raise ValueError("only the straight arrow is implemented")
    a = {k: v["value"] for k, v in (table or standards.load("road_markings"))["arrows"]["straight"].items()}
    half, shaft, notch = a["width"] / 2, a["shaft_width"] / 2, 0.10
    pts = [(0, 0), (-a["head_length"], half), (-a["head_length"] + notch, shaft), (-a["length"], shaft),
           (-a["length"], -shaft), (-a["head_length"] + notch, -shaft), (-a["head_length"], -half)]
    ux, uy = direction
    return Polygon([(tip[0] + x * ux - y * uy, tip[1] + x * uy + y * ux) for x, y in pts])


def allowed(polygons, road, blocked=()):
    """Keep paint on the road and off everything that stands there."""
    keep = road.difference(unary_union(list(blocked))) if len(blocked) else road
    return [q for p in polygons if not p.is_empty for q in [p.intersection(keep)] if q.area > 0.5 * p.area and q.area > 1e-4]
