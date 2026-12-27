"""Where does an outline really lie in an orthophoto, and how much of that is only the roof leaning over?

An ordinary orthophoto is corrected for the terrain, not for buildings: a roof of height h is drawn off its
true place by k * h, and k depends on where the aircraft was. Every flight has another k. The ground does not
move. So for many roofs together

    offset of roof = ground shift of the photo + k * height

The intercept is a check of the map against the photo that tall roofs cannot spoil, and k * height is known
for the check of a single roof corner. Several flights give several independent looks.
All arrays are in map pixels unless a name says metres.
"""
import math

import cv2
import numpy as np


def edge_field(gray, blur=0.8):
    """(gx, gy) of the picture, each divided by the local strength of edges, so that a dark street counts too."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), blur)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
    size = np.hypot(gx, gy)
    local = cv2.GaussianBlur(size, (0, 0), 12) + 1.0
    return gx / local, gy / local


def outline_points(ring, least=6.0, trim=1.5):
    """Points every pixel along the longer edges of a ring, with their unit normals."""
    c = np.asarray(ring, float)[:, :2]
    pts, nrm = [], []
    for a, b in zip(c, c[1:]):
        n = math.dist(a, b)
        if n < least:
            continue
        u = (b - a) / n
        t = np.arange(trim, n - trim + 1e-9, 1.0)
        pts.append(a + t[:, None] * u)
        nrm.append(np.repeat([[-u[1], u[0]]], len(t), 0))
    return (np.vstack(pts), np.vstack(nrm)) if pts else (np.empty((0, 2)), np.empty((0, 2)))


def score_map(field, pts, nrm, reach, top=3.0):
    """Mean edge strength across the outline for every whole-pixel shift; array [dy + reach, dx + reach]."""
    gx, gy = field
    h, w = gx.shape
    col, row = np.floor(pts[:, 0]).astype(int), np.floor(pts[:, 1]).astype(int)
    out = np.zeros((2 * reach + 1,) * 2, np.float32)
    # One correlation per wall direction: the points of that wall against the strength across it.
    turn = np.round(np.degrees(np.arctan2(nrm[:, 1], nrm[:, 0])) % 180, 1)
    for t in np.unique(turn):
        k = turn == t
        x0, x1, y0, y1 = col[k].min(), col[k].max() + 1, row[k].min(), row[k].max() + 1
        if x0 < reach or y0 < reach or x1 + reach > w or y1 + reach > h:
            return None
        cut = slice(y0 - reach, y1 + reach), slice(x0 - reach, x1 + reach)
        nx, ny = (float(v) for v in nrm[k][0])
        across = np.minimum(np.abs(gx[cut] * nx + gy[cut] * ny), top)
        at = np.zeros((y1 - y0, x1 - x0), np.float32)
        np.add.at(at, (row[k] - y0, col[k] - x0), 1)
        out += cv2.matchTemplate(across, at, cv2.TM_CCORR)
    return out / len(pts)


def peak(score, reach, apart=4):
    """(dx, dy, clearness) of the best shift, to a part of a pixel. Clearness compares it with the best
    shift at least `apart` pixels away, in units of the spread of the whole map."""
    j, i = np.unravel_index(int(np.argmax(score)), score.shape)
    n = len(score)
    yy, xx = np.mgrid[:n, :n]
    other = score[(np.hypot(xx - i, yy - j) >= apart)]
    clear = float((score[j, i] - other.max()) / (score.std() + 1e-9))
    edge = min(i, j, n - 1 - i, n - 1 - j) == 0

    def vertex(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d >= 0 else float(np.clip((a - c) / (2 * d), -0.5, 0.5))
    fx = 0.0 if edge else vertex(score[j, i - 1], score[j, i], score[j, i + 1])
    fy = 0.0 if edge else vertex(score[j - 1, i], score[j, i], score[j + 1, i])
    return i - reach + fx, j - reach + fy, -1.0 if edge else clear


def fit_lean(offsets, heights, rounds=12, scale=0.4):
    """offset = ground + k * height by weighted least squares that ignores wrong matches.

    offsets: n x 2 metres. Returns {"ground", "k", "se_ground", "se_k", "rest_median", "n", "used"} or None."""
    o, h = np.asarray(offsets, float), np.asarray(heights, float)
    if len(h) < 6 or np.ptp(h) < 3:
        return None
    a = np.column_stack([np.ones(len(h)), h])
    w = np.ones(len(h))
    # Start from the pair of values that most roofs agree with, not from the mean of right and wrong ones.
    best = None
    rng = np.random.default_rng(0)
    for _ in range(300):
        i, j = rng.choice(len(h), 2, replace=False)
        if abs(h[i] - h[j]) < 3:
            continue
        k = (o[i] - o[j]) / (h[i] - h[j])
        g = o[i] - k * h[i]
        if np.hypot(*g) > 4 or np.hypot(*k) > 0.6:
            continue
        hit = np.exp(-0.5 * (np.hypot(*(o - g - h[:, None] * k).T) / scale) ** 2).sum()
        if best is None or hit > best[0]:
            best = (hit, np.vstack([g, k]))
    if best is None:
        return None
    x = best[1]
    for _ in range(rounds):
        r = np.hypot(*(o - a @ x).T)
        w = 1 / (1 + (r / scale) ** 2) ** 2
        x = np.linalg.solve((a * w[:, None]).T @ a, (a * w[:, None]).T @ o)
    r = np.hypot(*(o - a @ x).T)
    used = r < 3 * scale
    if used.sum() < 6:
        return None
    var = (r[used] ** 2).sum() / max(1, 2 * (used.sum() - 2))
    cov = np.linalg.inv(a[used].T @ a[used]) * var
    return {"ground": x[0].tolist(), "k": x[1].tolist(), "se_ground": float(math.sqrt(cov[0, 0])),
            "se_k": float(math.sqrt(cov[1, 1])), "rest_median": float(np.median(r[used])), "n": len(h), "used": int(used.sum())}


class Flight:
    """How roofs lean in one orthophoto. The photo is a mosaic: each piece was seen from one camera place, so
    inside a piece  offset = ground + height * (s * position - m)  with one s, m and ground shift."""

    def __init__(self, pieces, seeds, labels):
        self.pieces, self.seeds, self.labels = pieces, seeds, labels

    def at(self, x, y, near=7):
        """(ground shift, lean per metre of height, share of the neighbours that agree on the piece)"""
        order = np.argsort((self.seeds[:, 0] - x) ** 2 + (self.seeds[:, 1] - y) ** 2)[:near]
        votes = np.bincount(self.labels[order], minlength=len(self.pieces))
        k = int(np.argmax(votes))
        g, s, m = self.pieces[k]
        return g, s * np.array([x, y]) - m, votes[k] / len(order)


def _piece(rows):
    """Least squares for one piece. rows: x, y, height, dx, dy, weight."""
    x, y, h, dx, dy, w = rows.T
    n, z, o = len(x), np.zeros(len(x)), np.ones(len(x))
    a = np.vstack([np.column_stack([o, z, h * x, -h, z]), np.column_stack([z, o, h * y, z, -h])])
    ww = np.sqrt(np.concatenate([w, w]))
    v, *_ = np.linalg.lstsq(a * ww[:, None], np.concatenate([dx, dy]) * ww, rcond=None)
    return v[:2], v[2], v[3:]


def _rest(piece, rows):
    g, s, m = piece
    lean = s * rows[:, :2] - m
    return np.hypot(*(rows[:, 3:5] - g - rows[:, 2:3] * lean).T)


def fit_flight(xy, heights, offsets, most=4, tol=0.7, least=25, tries=4000, seed=0):
    """Find the pieces of one photo from the measured offsets of many roofs, largest piece first."""
    mid = np.mean(xy, 0)
    rows = np.column_stack([xy, heights, offsets, np.ones(len(xy))]).astype(float)
    rows[:, :2] = (rows[:, :2] - mid) / 1000  # better conditioned
    rng, left, pieces, labels = np.random.default_rng(seed), np.ones(len(rows), bool), [], np.full(len(rows), -1)
    while len(pieces) < most and left.sum() >= least:
        pool, best = np.flatnonzero(left), None
        for _ in range(tries):
            # Neighbouring roofs are more likely to be on one piece.
            i = rng.choice(pool)
            d = np.hypot(*(rows[pool, :2] - rows[i, :2]).T)
            near = pool[d < 0.45]
            if len(near) < 5:
                continue
            pick = rng.choice(near, 5, replace=False)
            if np.ptp(rows[pick, 2]) < 6:
                continue
            p = _piece(rows[pick])
            if np.hypot(*p[0]) > 3 or not 0.05 < p[1] < 1.2:
                continue
            hit = int((_rest(p, rows[pool]) < tol).sum())
            if best is None or hit > best[0]:
                best = (hit, p)
        if best is None or best[0] < least:
            break
        p = best[1]
        for _ in range(15):
            r = _rest(p, rows)
            rows[:, 5] = np.where(left, 1 / (1 + (r / (tol / 2)) ** 2) ** 2, 0)
            p = _piece(rows)
        mine = left & (_rest(p, rows) < tol)
        if mine.sum() < least:
            break
        labels[mine] = len(pieces)
        pieces.append(p)
        left &= ~mine
    if not pieces:
        return None
    used = labels >= 0
    back = [(np.asarray(g), s / 1000, np.asarray(m) + s * mid / 1000) for g, s, m in pieces]
    return Flight(back, np.asarray(xy, float)[used], labels[used])


def sweep(maps, grounds, leans, reach, px, top_height=90.0, step=0.5, slack_px=6):
    """One roof in several flights at once: the height and the small shift of the outline itself that put it on
    an edge in every photo.

    maps: one score_map per flight; grounds, leans: metres and metres per metre, x east, y north.
    Returns {"height", "dx", "dy", "score", "clear", "at_zero"}; dx, dy (metres) say where the true wall is
    relative to the outline. `clear` compares with the best answer that is more than 4 m of height away, in
    units of the spread over all heights. None if the roof leaves the search window everywhere.
    """
    hs = np.arange(0.0, top_height + step / 2, step)
    n = 2 * slack_px + 1
    total, seen = np.zeros((len(hs), n, n), np.float32), np.zeros(len(hs))
    span = np.arange(-slack_px, slack_px + 1)
    for s, g, k in zip(maps, grounds, leans):
        cx = (g[0] + hs * k[0]) / px + reach
        cy = -(g[1] + hs * k[1]) / px + reach
        ok = (cx > slack_px + 1) & (cx < 2 * reach - slack_px - 1) & (cy > slack_px + 1) & (cy < 2 * reach - slack_px - 1)
        if not ok.any():
            continue
        gx = (cx[ok][:, None, None] + span[None, None, :]).astype(np.float32)
        gy = (cy[ok][:, None, None] + span[None, :, None]).astype(np.float32)
        gx, gy = np.broadcast_arrays(gx, gy)
        # Photos differ in contrast: compare each with its own usual level.
        z = (s - s.mean()) / (s.std() + 1e-6)
        got = cv2.remap(z, gx.reshape(len(gx), -1).copy(), gy.reshape(len(gy), -1).copy(), cv2.INTER_LINEAR)
        total[ok] += got.reshape(-1, n, n)
        seen += ok
    use = seen >= max(2, len(maps) - 1)
    if not use.any():
        return None
    mean = np.full_like(total, -9.0)
    mean[use] = total[use] / seen[use][:, None, None]
    mean -= 0.02 * np.hypot(*np.meshgrid(span, span))  # of two equal answers, take the one near the map
    best = mean.reshape(len(hs), -1).max(1)
    i = int(np.argmax(best))
    j, k = np.unravel_index(int(np.argmax(mean[i])), (n, n))
    far = use & (np.abs(hs - hs[i]) > 4)
    clear = float((best[i] - best[far].max()) / (best[use].std() + 1e-6)) if far.any() else 0.0

    def vertex(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d >= 0 else float(np.clip((a - c) / (2 * d), -0.5, 0.5))
    dh = vertex(best[i - 1], best[i], best[i + 1]) if 0 < i < len(hs) - 1 and use[i - 1] and use[i + 1] else 0.0
    fx = vertex(*mean[i, j, k - 1:k + 2]) if 0 < k < n - 1 else 0.0
    fy = vertex(*mean[i, j - 1:j + 2, k]) if 0 < j < n - 1 else 0.0
    return {"height": float(hs[i] + dh * step), "dx": float((k - slack_px + fx) * px), "dy": float(-(j - slack_px + fy) * px),
            "score": float(best[i]), "clear": clear, "flights": int(seen[i]), "at_limit": bool(i in (0, len(hs) - 1) or j in (0, n - 1) or k in (0, n - 1))}
