"""Turn the rendered map layers into class images. All arrays are RGBA at the same zoom and origin."""
import cv2
import numpy as np

NODATA, GROUND, ROAD, BUILDING, ELEVATED, WATER, EDGE = range(7)

_BUILDING = (233, 226, 233)
_WATER = (149, 213, 251)
_OTHER_GROUND = ((249, 245, 236), (207, 229, 191), (220, 220, 220))  # school or public land, park, car park
_ROAD_SYMBOL = ((255, 238, 187), (255, 235, 177))  # centre-line colour of a provincial highway at ground level
_ELEVATED = ((255, 213, 213), (255, 211, 130))     # expressway areas
_WHITE_SPLIT = 251.0  # road areas are 255, other ground is 247 in the filled map


def _is(rgb, colour, tol=2):
    return (np.abs(rgb.astype(np.int16) - colour) <= tol).all(2)


def fill_unknown(classes, unknown):
    """Give each unknown pixel the class of the nearest known one (icons, lettering, soft edges)."""
    if not unknown.any():
        return classes
    known = (~unknown).astype(np.uint8)
    _, near = cv2.distanceTransformWithLabels(1 - known, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros(near.max() + 1, classes.dtype)
    lookup[near[known > 0]] = classes[known > 0]
    out = classes.copy()
    out[unknown] = lookup[near[unknown]]
    return out


def classify(plain, filled):
    """Class image from the plain map (sharp, no names) and the filled map (tells road from other white).

    White areas are separated by the grey road-edge line. Each one is road or ground by majority in the
    filled map, so names printed on it do not matter. The edge line itself is split down its middle.
    """
    rgb, some = plain[:, :, :3], plain[:, :, 3] > 0
    out = np.full(rgb.shape[:2], EDGE, np.uint8)
    white = _is(rgb, (255, 255, 255), 3)
    symbol = np.logical_or.reduce([_is(rgb, c) for c in _ROAD_SYMBOL])
    out[_is(rgb, _BUILDING)] = BUILDING
    out[_is(rgb, _WATER)] = WATER
    for c in _OTHER_GROUND:
        out[_is(rgb, c)] = GROUND
    for c in _ELEVATED:
        out[_is(rgb, c)] = ELEVATED

    f = filled[:, :, :3].astype(np.int16)
    neutral = (f.max(2) - f.min(2) <= 3) & (filled[:, :, 3] > 0)
    light = f.mean(2)
    votes_road, votes_ground = neutral & (light >= _WHITE_SPLIT + 1), neutral & (light > 243) & (light < _WHITE_SPLIT - 1)
    # Close the white areas over their centre-line symbols, but never over the grey edge line.
    grey = (rgb.max(2).astype(np.int16) - rgb.min(2) <= 4) & (rgb.max(2) < 250) & some
    area = (white | symbol) & ~grey
    n, comp = cv2.connectedComponents(area.astype(np.uint8), connectivity=4)
    road = np.bincount(comp[votes_road], minlength=n)
    ground = np.bincount(comp[votes_ground], minlength=n)
    out[area] = np.where(road > ground, ROAD, GROUND).astype(np.uint8)[comp[area]]
    out[symbol] = ROAD
    # A speck of a class is a rest of lettering, not an object.
    for cls, least in ((GROUND, 60), (ROAD, 60), (BUILDING, 25), (ELEVATED, 60), (WATER, 60)):
        k, lab, stat, _ = cv2.connectedComponentsWithStats((out == cls).astype(np.uint8), connectivity=4)
        out[(stat[:, cv2.CC_STAT_AREA] < least)[lab] & (out == cls)] = EDGE
    out[~some] = NODATA
    out = fill_unknown(out, out == EDGE)
    mixed = np.minimum(road, ground) > 0.3 * np.maximum(road, ground)
    return out, int(mixed[1:][np.bincount(comp.ravel(), minlength=n)[1:] > 500].sum())


def split_buildings(building, split_alpha, gap=2, min_px=15):
    """Label image of single buildings: the building area cut along the dashed split lines.

    The dashes are thickened until they join, the pieces between them are seeds, and the seeds grow back
    until they meet in the middle of the line.
    """
    lines = cv2.dilate((split_alpha > 40).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1,) * 2))
    # Dashes along the outer wall must not eat the seeds of narrow houses, only separate them.
    seeds = building & (lines == 0)
    n, lab, stat, _ = cv2.connectedComponentsWithStats(seeds.astype(np.uint8), connectivity=4)
    lab[(stat[:, cv2.CC_STAT_AREA] < min_px)[lab]] = 0
    # Areas without any seed are small buildings: they stay whole.
    whole, comp = cv2.connectedComponents(building.astype(np.uint8), connectivity=4)
    seeded = np.zeros(whole, bool)
    seeded[np.unique(comp[lab > 0])] = True
    rest = building & ~seeded[comp]
    lab = np.where(rest, comp + n, lab)
    grown = _grow(lab, building)
    ids, packed = np.unique(grown, return_inverse=True)
    return packed.reshape(grown.shape).astype(np.int32) if ids[0] == 0 else (packed.reshape(grown.shape) + 1).astype(np.int32)


def _grow(labels, inside):
    """Nearest label inside `inside`, without jumping across a gap between two buildings."""
    out = labels.copy()
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(200):
        todo = inside & (out == 0)
        if not todo.any():
            break
        grown = cv2.dilate(out.astype(np.float32), kernel)
        hit = todo & (grown > 0)
        if not hit.any():
            break
        out[hit] = grown[hit].astype(out.dtype)
    out[~inside] = 0
    return out


def closeness(ink):
    """Weight for matching an edge to drawn lines: 1 on the ink, 0.7 on the pixel next to it, else 0."""
    beside = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) > 0
    return np.where(ink, 1.0, np.where(beside, 0.7, 0.0)).astype(np.float32)


def topo_masks(topo):
    """Line work of the 1/1000 map by ink colour."""
    ink = topo[:, :, 3] > 127
    r, g, b = (topo[:, :, i] > 127 for i in range(3))
    return {"black": ink & ~r & ~g & ~b, "red": ink & r & ~g & ~b, "cyan": ink & ~r & g & b,
            "green": ink & ~r & g & ~b, "blue": ink & ~r & ~g & b}
