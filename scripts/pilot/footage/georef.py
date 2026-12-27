"""Put a video reconstruction (model.npz from sfm.py) into the pilot's frame, and measure how good it is.

Scale, direction and level come from the drone's own track (satellite position and barometer): no map is used,
so heights and distances are independent of every map. Only the level position is then improved by laying the
model's roofs on the map; the size of that step is reported, because it is the error of the track.
"""
import numpy as np


def centres(rotation, translation):
    """Camera positions from world-to-camera poses."""
    return -np.einsum("nji,nj->ni", rotation, translation)


def similarity(a, b):
    """(scale, rotation, shift) with b = scale * R a + shift, least squares (Umeyama)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ma, mb = a.mean(0), b.mean(0)
    u, d, vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1
    r = u @ s @ vt
    scale = np.trace(np.diag(d) @ s) / ((a - ma) ** 2).sum() * len(a)
    return float(scale), r, mb - scale * r @ ma


def robust_similarity(a, b, tol=2.5, tries=500, seed=0):
    """Similarity that ignores wrong poses. Returns (scale, R, t, inlier flags) or None."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng, best = np.random.default_rng(seed), None
    for _ in range(tries):
        i = rng.choice(len(a), 4, replace=False)
        try:
            s, r, t = similarity(a[i], b[i])
        except np.linalg.LinAlgError:
            continue
        ok = np.linalg.norm(s * a @ r.T + t - b, axis=1) < tol
        if best is None or ok.sum() > best.sum():
            best = ok
    if best is None or best.sum() < 10:
        return None
    for _ in range(5):
        s, r, t = similarity(a[best], b[best])
        best = np.linalg.norm(s * a @ r.T + t - b, axis=1) < tol
    return s, r, t, best


def apply(model, s, r, t):
    """Model in map metres: rotation (world to camera), centres, points."""
    c = s * centres(model["rotation"], model["translation"]) @ r.T + t
    return {"names": model["names"], "rotation": model["rotation"] @ r.T, "centre": c, "camera": model["camera"],
            "points": s * model["points"] @ r.T + t, "error": model["error"], "seen": model["seen"]}


def project(world, rotation, centre, camera, size):
    """Pixels of world points in one picture (SIMPLE_RADIAL camera f, cx, cy, k); nan where behind or outside."""
    q = (np.asarray(world, float) - centre) @ rotation.T
    f, cx, cy, k = camera
    z = np.where(q[:, 2] > 0.5, q[:, 2], np.nan)
    x, y = q[:, 0] / z, q[:, 1] / z
    r2 = x * x + y * y
    bad = r2 > 1.5
    d = 1 + k * r2
    u, v = f * x * d + cx, f * y * d + cy
    out = bad | ~(u > 2) | ~(v > 2) | ~(u < size[0] - 3) | ~(v < size[1] - 3)
    return np.where(out, np.nan, u), np.where(out, np.nan, v)


def looking_down(rotation, most_deg=25):
    """Pictures whose axis is within most_deg of straight down."""
    return -rotation[:, 2, 2] > np.cos(np.radians(most_deg))
