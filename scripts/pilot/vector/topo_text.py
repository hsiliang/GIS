"""Read floor codes ("4R" = 4 floors, reinforced concrete) and spot heights ("14.59") off the 1/1000 map.

The map is drawn without smoothing in one fixed bitmap font, so every glyph is an exact pattern. No OCR
model is needed, and a glyph that is damaged by crossing lines is rejected rather than guessed.
Zoom 20 only repeats each zoom-19 pixel 2x2; `mask` here is the zoom-19 image.
"""
import cv2
import numpy as np

_DIGITS = {
    "0": ".##. #..# #..# #..# #..# #..# .##.", "1": ".# ## .# .# .# .# .#",
    "2": ".##. #..# ...# ..#. ..#. .#.. ####", "3": ".##. #..# ...# ..#. ...# #..# .##.",
    "4": "...#. ..##. .#.#. #..#. ##### ...#. ...#.", "5": ".### .#.. ###. #..# ...# #..# .##.",
    "6": ".##. #..# ###. #..# #..# #..# .##.", "7": "#### ...# ..#. ..#. .#.. .#.. .#..",
    "8": ".##. #..# #..# .##. #..# #..# .##.", "9": ".##. #..# #..# #..# .### #..# .##.",
}
_LETTERS = {
    "R": "####. #...# #...# ####. #..#. #...# #...#", "B": "###. #..# #..# #### #..# #..# ###.",
    "M": "#.....# ##...## ##...## #.#.#.# #.#.#.# #.#.#.# #..#..#",
}
_CROSS = ("#.....# .#...#. ..#.#.. ...#... ..#.#.. .#...#. #.....#", "#....# .#..#. ..##.. ...#.. ..##.. .#..#. #....#")
STRUCTURE = {"R": "reinforced_concrete", "B": "brick", "M": "metal"}
PITCH = 5  # digit cell; "1" starts one pixel into its cell
LETTER_IN = {"R": 1, "B": 1, "M": 0}  # measured on the map: first ink column of the letter in its cell
DOT = 3


def _glyph(text):
    return np.array([[c == "#" for c in row] for row in text.split()])


DIGITS = {k: _glyph(v) for k, v in _DIGITS.items()}
LETTERS = {k: _glyph(v) for k, v in _LETTERS.items()}
CROSSES = [_glyph(v) for v in _CROSS]


def _extra(mask, y, x, glyph):
    """Ink pixels that do not belong to the glyph, or None if any glyph pixel lacks ink."""
    h, w = glyph.shape
    if y < 0 or x < 0 or y + h > mask.shape[0] or x + w > mask.shape[1]:
        return None
    cut = mask[y:y + h, x:x + w]
    return int((cut & ~glyph).sum()) if cut[glyph].all() else None


def _find(mask, glyph, most_extra):
    """All (y, x) where every glyph pixel has ink and at most `most_extra` other pixels do."""
    k = np.where(glyph, 1.0, 0.0).astype(np.float32)
    m = mask.astype(np.float32)
    hit = cv2.matchTemplate(m, k, cv2.TM_CCORR)
    allink = cv2.matchTemplate(m, np.ones_like(k), cv2.TM_CCORR)
    need = float(glyph.sum())
    return np.argwhere((hit > need - 0.5) & (allink < need + most_extra + 0.5)).tolist()


def digit_at(mask, y, cell, most_extra=3):
    """The digit whose cell starts at column `cell`, or None. A tie is None."""
    found = []
    for d, g in DIGITS.items():
        e = _extra(mask, y, cell + (d == "1"), g)
        if e is not None and e <= most_extra:
            found.append((e, -int(g.sum()), d))
    found.sort()
    if not found or (len(found) > 1 and found[0][:2] == found[1][:2]):
        return None
    return found[0][2]


def floor_codes(mask, most_floors=45):
    """[{"x", "y", "floors", "structure", "clean"}] in zoom-19 pixels (middle of the text)."""
    out = {}
    for letter, g in LETTERS.items():
        for y, x in _find(mask, g, 3):
            cell = x - LETTER_IN[letter]
            ones = digit_at(mask, y, cell - PITCH)
            if ones is None:
                continue
            tens = digit_at(mask, y, cell - 2 * PITCH, most_extra=1)
            number = int((tens or "") + ones)
            if not 1 <= number <= most_floors:
                continue
            left = cell - PITCH * (2 if tens else 1)
            extra = _extra(mask, y, x, g)
            key = (y, x)
            if key not in out or extra < out[key]["_e"]:
                out[key] = {"x": (left + x + g.shape[1]) / 2, "y": y + 3.5, "floors": number,
                            "structure": STRUCTURE[letter], "clean": extra == 0, "_e": extra}
    rows = [out[k] for k in sorted(out)]
    for r in rows:
        del r["_e"]
    return rows


def spot_heights(mask, reach=22):
    """[{"x", "y", "z"}]: numbers of the form d.dd to ddd.dd with the cross they belong to."""
    crosses = sorted({(y + 3.5, x + g.shape[1] / 2) for g in CROSSES for y, x in _find(mask, g, 1)})
    if not crosses:
        return []
    pts, out, used = np.array(crosses), [], set()
    seen = {(y, x - (d == "1")) for d, g in DIGITS.items() for y, x in _find(mask, g, 1)}
    for y, cell in sorted(seen):
        if digit_at(mask, y, cell - PITCH, 1) is not None:
            continue  # not the first digit
        if mask[y:y + 7, max(0, cell - 4):cell].sum() >= 4:
            continue  # something damaged stands in front: it could be a lost first digit
        whole, at = "", cell
        while len(whole) < 3 and (d := digit_at(mask, y, at, 1)) is not None:
            whole, at = whole + d, at + PITCH
        if not whole or not mask[y + 6, at:at + DOT].any() or mask[y:y + 5, at:at + DOT - 1].any():
            continue
        a, b = digit_at(mask, y, at + DOT, 1), digit_at(mask, y, at + DOT + PITCH, 1)
        if a is None or b is None:
            continue
        x0, x1 = cell, at + DOT + 2 * PITCH
        gap = np.maximum(0, np.maximum(x0 - pts[:, 1], pts[:, 1] - x1)) + np.abs(pts[:, 0] - y - 3.5)
        k = int(np.argmin(gap))
        if gap[k] <= reach and k not in used:
            used.add(k)
            out.append({"x": float(pts[k, 1]), "y": float(pts[k, 0]), "z": float(f"{whole}.{a}{b}")})
    return out
