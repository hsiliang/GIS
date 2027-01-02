"""Turns the official sign drawings into data/standards/tw_sign_figures.json: paths in centimetres, nothing traced by eye.

    sign_figures.py FOLDER_WITH_AI LETTERS.pdf SPACING.pdf

FOLDER_WITH_AI holds the Illustrator files of the ministry's page "道路交通標誌標線號誌設置規則圖例檔案"
(www.motc.gov.tw/ch/app/data/list?id=10070); LETTERS.pdf and SPACING.pdf are appendices 2 and 1 of the Highway Bureau's
交通工程手冊, which print the standard alphabet of the rules (appendix 1). Needs poppler (pdftocairo, pdftoppm, pdftotext).
"""
import json
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[3] / "data/standards/tw_sign_figures.json"
# name: (file, width in cm of the largest filled shape in the figure, what the figure shows). Sizes: dimension lines and articles 23, 57
FIGURES = {
    "stop": ("58條_遵1", None, "停車再開"), "give_way": ("59條_遵2", 90, "讓路"),
    "ahead_only": ("61條_遵7", 60, "僅准直行"), "right_only": ("61條_遵8", 60, "僅准右轉"), "left_only": ("61條_遵9", 60, "僅准左轉"),
    "left_right_only": ("61條_遵10", 60, "僅准左右轉"),
    "one_way": ("63條_遵16", 70, "單行道（牌面與道路平行）"), "one_way_ahead": ("63條_遵17", 50, "單行道（牌面與道路垂直）"),
    "keep_right": ("64條_遵18", 60, "靠右行駛"), "two_stage_left": ("65條_遵20", 65, "機慢車兩段左轉"),
    "lanes": ("133-1條_輔1", 280, "車道預告"),
    "no_entry": ("73條_禁1", 65, "禁止進入"), "no_car": ("73條_禁2", 65, "禁止四輪以上汽車進入"),
    "no_big_motorcycle": ("73條_禁2.2", 65, "禁止大型重型機車進入"), "no_motorcycle": ("73條_禁3", 65, "禁止大型重型機車以外之機車進入"),
    "no_bus": ("73條_禁3.1", 65, "禁止大客車進入"), "no_truck": ("73條_禁4", 65, "禁止大貨車及聯結車進入"), "no_trailer": ("73條_禁5", 65, "禁止聯結車進入"),
    "no_right": ("74條_禁17", 65, "禁止右轉"), "no_left": ("74條_禁18", 65, "禁止左轉"), "no_truck_left": ("74條_附2", 65, "禁止大貨車左轉"),
    "no_u_turn": ("75條_禁22", 65, "禁止迴車"), "no_parking": ("78條_禁25", 65, "禁止停車"), "no_stopping": ("79條_禁26", 65, "禁止臨時停車"),
    "weight": ("81條_限1", 65, "車輛總重限制"), "height": ("83條_限3", 65, "車輛高度限制"), "limit": ("85條_限5", 65, "最高速限"),
    "crossroads": ("30條_警11", 90, "岔路"), "signal_ahead": ("33條_警23", 90, "注意號誌"), "pedestrians": ("41條_警34", 90, "當心行人"),
    "children": ("42條_警35", 90, "當心兒童"), "slow": ("54條_警49", 90, "慢行"),
    "parking": ("118條_指46", 40, "停車處"), "parking_disabled": ("118-1條_指49", None, "身心障礙者停車位"),
    "bus_station": ("118-4條_指53.5", 40, "公路汽車客運車站"), "school": ("126條_指62", 40, "學校"),
}
TYPED = ("limit", "height", "weight", "stop", "give_way", "no_parking", "slow", "parking_disabled", "school")  # words or numbers of the sign are typed text
CROSSING = ((15.9, 14.6), (25.7, 20.6))  # article 41: two dashed lines under the walker, drawn as strokes in the file: height, half length
INK = {"red": (255, 0, 0), "blue": (0, 63, 127), "black": (0, 0, 0), "white": (255, 255, 255), "green": (0, 149, 0), "yellow": (255, 191, 0)}
NUM = re.compile(r"[MLCZ]|-?\d+\.?\d*(?:e-?\d+)?")
SVG, LINK = "{http://www.w3.org/2000/svg}", "{http://www.w3.org/1999/xlink}href"


def subpaths(d, move=(0.0, 0.0), turn=None):
    """Path text -> [[(letter, [[x, y], ...]), ...], ...], moved and turned."""
    out, words, i, op = [], NUM.findall(d), 0, None
    while i < len(words):
        if words[i] in "MLCZ":
            op = words[i]
            i += 1
            if op == "Z":
                continue
        n = 3 if op == "C" else 1
        p = np.array(words[i:i + 2 * n], float).reshape(-1, 2)
        i += 2 * n
        if turn is not None:
            p = p @ np.array(turn[:4]).reshape(2, 2) + turn[4:]
        p = p + move
        if op == "M":
            out.append([])
        out[-1].append((op, p))
    return [s for s in out if len(s) > 2]


def flat(sub, steps=12):
    pts = []
    for op, p in sub:
        if op == "C":
            t = np.linspace(0, 1, steps + 1)[1:, None]
            a = pts[-1]
            pts += list((1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * p[0] + 3 * (1 - t) * t * t * p[1] + t ** 3 * p[2])
        else:
            pts.append(p[0])
    return np.array(pts)


def area(p):
    x, y = p.T
    return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2


def rgb(text):
    return tuple(float(v) * 2.55 for v in re.findall(r"([\d.]+)%", text or ""))


def fills(svg, typed=False):
    """Filled shapes of a poppler SVG in painting order: (colour name, [subpath]). Typed text (the dimension numbers) is left out;
    kept only where it belongs to the sign (TYPED)."""
    root = ET.parse(svg).getroot()
    glyph = {g.get("id"): "".join(p.get("d") or "" for p in g.iter(SVG + "path")) for g in root.iter(SVG + "g") if (g.get("id") or "").startswith("glyph")}
    out = []

    def walk(node, ink):
        for e in node:
            if e.tag == SVG + "defs":
                continue
            own = e.get("fill") or ink
            if e.tag == SVG + "path" and own and own != "none":
                t = re.findall(r"-?[\d.]+(?:e-?\d+)?", e.get("transform") or "")
                out.append((own, subpaths(e.get("d") or "", turn=[float(v) for v in t] if len(t) == 6 else None)))
            elif e.tag == SVG + "use" and own and typed:
                out.append((own, subpaths(glyph.get(e.get(LINK)[1:], ""), (float(e.get("x")), float(e.get("y"))))))
            walk(e, own)

    walk(root, None)
    named = []
    for ink, subs in out:
        c = rgb(ink)
        if subs and len(c) == 3:
            named.append((min(INK, key=lambda k: sum((a - b) ** 2 for a, b in zip(INK[k], c))), subs))
    return named


def figure(name, folder, work):
    file, wide, title = FIGURES[name]
    subprocess.run(["pdftocairo", "-svg", str(folder / f"{file}.ai"), str(work / "a.svg")], check=True, stderr=subprocess.DEVNULL)
    shapes = fills(work / "a.svg", name in TYPED)
    big = max((s for s in shapes if s[0] != "white" or name == "parking_disabled"), key=lambda s: max(area(flat(q)) for q in s[1]))
    edge = np.concatenate([flat(q) for q in big[1]])
    lo, hi = edge.min(0), edge.max(0)
    if name == "stop":        # the figure gives the corner-to-corner size of the plate; the red field is 2.5 cm inside its edge
        k = 2 * (70 * np.cos(np.pi / 8) / 2 - 2.5) / (hi - lo)[0]
    elif name == "parking_disabled":  # the blue field is 30 cm wide and lies 5 cm from the edges of a white plate of 40 x 60 cm
        k = 30 / (hi - lo)[0]
    else:
        k = wide / (hi - lo)[0]
    mid = (lo + hi) / 2
    if name == "parking_disabled":
        mid = np.array([(lo + hi)[0] / 2, lo[1] - 5 / k + 30 / k])
        lo, hi = mid - np.array([20, 30]) / k, mid + np.array([20, 30]) / k
    kept = []
    for ink, subs in shapes:
        p = np.concatenate([flat(q) for q in subs])
        arrowhead = len(subs) == 1 and len(subs[0]) <= 4 and ink == "black" and area(flat(subs[0])) * k * k < 6
        number = name == "no_parking" and np.ptp(p, 0).max() * k < 6
        if number or arrowhead or (p.min(0) < lo - 0.3 / k).any() or (p.max(0) > hi + 0.3 / k).any() or sum(area(flat(q)) for q in subs) * k * k < 0.02:
            continue
        kept.append([ink, "".join(op + " ".join(f"{v:.2f}".rstrip("0").rstrip(".") for v in ((q - mid) * k).ravel()) for s in subs for op, q in s)])
    if name == "pedestrians":
        dash = [f"M{x:.2f} {y - .22:.2f}L{x + 1.5:.2f} {y - .22:.2f}L{x + 1.5:.2f} {y + .22:.2f}L{x:.2f} {y + .22:.2f}" for y, half in CROSSING for x in np.arange(-half, half - 1, 2.15)]
        kept.insert(1, ["black", "".join(dash)])
    return {"title": title, "figure": file.replace("條_", " "), "ref": f"K0040014 §{file.split('條')[0]}",
            "size": [round(float(v), 1) for v in (hi - lo) * k], "shapes": kept}


def walkers(folder, work):
    """Standing and walking figure of the pedestrian signal (article 204), from the lamp drawing at the right of the sheet.
    The file holds them cut into thin strips; here they are joined again. Height 1, centred."""
    import shapely
    from shapely.geometry import Polygon
    subprocess.run(["pdftocairo", "-svg", str(folder / "204條.ai"), str(work / "a.svg")], check=True, stderr=subprocess.DEVNULL)
    out = {}
    for name, colour, (y0, y1) in (("stand", "red", (0, 34)), ("walk", "green", (44, 80))):
        strips = [Polygon(flat(q)).buffer(0.03, join_style="mitre") for ink, subs in fills(work / "a.svg") if ink == colour for q in subs]
        strips = [s for s in strips if s.area and 600 < s.bounds[0] < 645 and y0 < s.bounds[1] < y1]
        whole = shapely.unary_union(strips).buffer(0.15).buffer(-0.18).simplify(0.06)
        x0, top, x1, low = whole.bounds
        mid, k = np.array([(x0 + x1) / 2, (top + low) / 2]), 1 / (low - top)
        rings = [r for g in getattr(whole, "geoms", [whole]) for r in (g.exterior, *g.interiors)]
        out[name] = "".join("".join(("L" if i else "M") + f"{a:.3f} {b:.3f}" for i, (a, b) in enumerate((np.array(r.coords)[:-1] - mid) * k)) for r in rings)
    return out


def alphabet(letters, spacing, work):
    """Standard letters and figures, outlined from the printed sheets; capital height 1. Widths and side gaps from table 1-8."""
    import cv2
    text = subprocess.run(["pdftotext", "-layout", "-f", "5", "-l", "5", str(spacing), "-"], capture_output=True, text=True, check=True).stdout
    table = {}
    for line in text.splitlines():
        for c, a, b, d in re.findall(r"(\S)\s+(\d+)\s+(\d+)\s+(\d+)(?=\s|$)", line):
            table.setdefault(c, (int(a) / 100, int(b) / 100, int(d) / 100))
    rows = {1: ("123", "456", "789", "0"), 2: ("ABC", "DEF", "GHI"), 3: ("JKL", "MNO", "PQR"), 4: ("STU", "VWX", "YZ"), 5: ("abc", "def", "ghi"), 6: ("jkl", "mno", "pqr"), 7: ("stu", "vwx", "yz")}
    out = {}
    for page, lines in rows.items():
        subprocess.run(["pdftoppm", "-r", "400", "-gray", "-f", str(page), "-l", str(page), "-singlefile", str(letters), str(work / "p")], check=True)
        im = cv2.imread(str(work / "p.pgm"), 0)
        ink = cv2.morphologyEx((cv2.GaussianBlur(im, (0, 0), 3) < 110).astype(np.uint8), cv2.MORPH_OPEN, np.ones((19, 19), np.uint8))
        ink[:int(0.14 * len(im)) if page == 1 else int(0.09 * len(im))] = 0
        ink[int(0.94 * len(im)):] = 0
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, _, box, _ = cv2.connectedComponentsWithStats(ink)
        parts = [b for b in box[1:] if b[4] > 1500]
        whole = [b for b in parts if b[3] > 200]
        spots = []
        for b in whole:  # dots of i and j belong to the stem below
            dots = [d for d in parts if d[3] <= 200 and b[0] - 40 < d[0] + d[2] / 2 < b[0] + b[2] + 40 and 0 < b[1] - d[1] < 260]
            x0, y0 = min([b[0], *(d[0] for d in dots)]), min([b[1], *(d[1] for d in dots)])
            spots.append((x0, y0, max([b[0] + b[2], *(d[0] + d[2] for d in dots)]), b[1] + b[3]))
        order, left = [], sorted(spots, key=lambda s: (s[1] + s[3]) / 2)
        for line in lines:
            order += list(zip(line, sorted(left[:len(line)], key=lambda s: s[0])))
            left = left[len(line):]
        for c, (x0, y0, x1, y1) in order:
            soft = cv2.GaussianBlur(cv2.resize(ink[y0 - 9:y1 + 9, x0 - 9:x1 + 9] * 255, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), (0, 0), 5)
            loops, _ = cv2.findContours((soft > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            loops = [cv2.approxPolyDP(q, 1.6, True)[:, 0] / 2 for q in loops if cv2.contourArea(q) > 4000]
            out[c] = (np.array([x0 - 9, y0 - 9]), loops, (x0, y0, x1, y1), page)
    return out, table


def letters_json(found, table):
    """Scaled by the width in the table; baseline 0, y upwards negative like in the figures."""
    out = {}
    for c, (at, loops, (x0, y0, x1, y1), _) in found.items():
        gap, wide, after = table[c]
        k = wide / (x1 - x0)
        high = k * (y1 - y0)
        drop = {"g": .24, "j": .24, "p": .24, "q": .24, "y": .24, "Q": high - 1.0}.get(c, 0.0)  # below the baseline
        out[c] = {"left": gap, "width": wide, "right": after,
                  "path": "".join("".join(("M" if i == 0 else "L") + f"{v[0]:.3f} {v[1]:.3f}" for i, v in enumerate((q + at - (x0, y1)) * k + (0, drop))) for q in loops)}
    return out


def main(folder, letters, spacing):
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        faces = {n: figure(n, Path(folder), t) for n in FIGURES}
        people = walkers(Path(folder), t)
        found, table = alphabet(letters, spacing, t)
    data = {"note": "Made by scripts/pilot/scene/sign_figures.py. Paths in cm from the centre of the plate, y down, painted in this order, even-odd. Letters: capital height 1, baseline 0. Walkers: height 1, centred.",
            "sources": [{"id": "K0040014", "title": "道路交通標誌標線號誌設置規則圖例檔案（交通部，Illustrator 檔）", "url": "https://www.motc.gov.tw/ch/app/data/list?id=10070", "retrieved": "2027-01-02",
                         "licence": "法規附圖，不得為著作權之標的（著作權法第 9 條）"},
                        {"id": "THB-MANUAL", "title": "交通工程手冊附錄一、二（標誌英文數字標準字體，同設置規則附錄一）", "url": "https://ws.thb.gov.tw/", "retrieved": "2027-01-02",
                         "licence": "字形表同法規附錄；字寬表只取數值"}],
            "figures": faces, "walkers": people, "letters": letters_json(found, table)}
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(len(faces), "figures,", len(data["letters"]), "letters,", OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main(*sys.argv[1:4])
