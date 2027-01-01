"""Flat map polygons laid on the terrain without gaps or floating pieces.

The terrain is a regular grid, each cell cut into two triangles. Every polygon is split along those triangles,
so each piece lies in one plane and two layers that share an edge also share its height.
"""
import numpy as np
import shapely
from shapely.geometry import Polygon

BLOCK = 12  # cells


class Terrain:
    def __init__(self, x0, y0, step, z):
        """z[row, column] at (x0 + column * step, y0 + row * step)"""
        self.x0, self.y0, self.step, self.z = float(x0), float(y0), float(step), np.asarray(z, float)
        rows, cols = self.z.shape
        cells, s = [], self.step
        for r in range(rows - 1):
            for c in range(cols - 1):
                x, y = self.x0 + c * s, self.y0 + r * s
                cells.append(Polygon([(x, y), (x + s, y), (x + s, y + s)]))
                cells.append(Polygon([(x, y), (x + s, y + s), (x, y + s)]))
        self.cells = np.array(cells, dtype=object)
        # blocks of whole cells: cutting a large outline block by block first is much faster
        row, col = np.repeat(np.arange(rows - 1), 2 * (cols - 1)) // BLOCK, np.tile(np.arange(cols - 1).repeat(2), rows - 1) // BLOCK
        self.blocks = []
        for r in range((rows - 2) // BLOCK + 1):
            for c in range((cols - 2) // BLOCK + 1):
                own = self.cells[(row == r) & (col == c)]
                self.blocks.append((shapely.box(*shapely.total_bounds(own)), own))

    @property
    def box(self):
        rows, cols = self.z.shape
        return shapely.box(self.x0, self.y0, self.x0 + (cols - 1) * self.step, self.y0 + (rows - 1) * self.step)

    def at(self, xy):
        """Heights at an (n, 2) array; outside the grid the edge value holds."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        rows, cols = self.z.shape
        u = np.clip((xy[:, 0] - self.x0) / self.step, 0, cols - 1)
        v = np.clip((xy[:, 1] - self.y0) / self.step, 0, rows - 1)
        c, r = np.minimum(u.astype(int), cols - 2), np.minimum(v.astype(int), rows - 2)
        u, v = u - c, v - r
        a, b, d, e = self.z[r, c], self.z[r, c + 1], self.z[r + 1, c + 1], self.z[r + 1, c]
        return np.where(u >= v, a + u * (b - a) + v * (d - b), a + v * (e - a) + u * (d - e))

    def pieces(self, geometry):
        """The geometry cut along the terrain triangles."""
        out = []
        shapely.prepare(geometry)
        for box, cells in self.blocks:
            if not geometry.intersects(box):
                continue
            part = geometry.intersection(box)
            shapely.prepare(part)
            whole = shapely.covers(part, cells)
            rest = cells[~whole & shapely.intersects(part, cells)]
            out += [cells[whole], shapely.get_parts(shapely.intersection(rest, part))]
        return np.concatenate(out) if out else np.array([], dtype=object)


def surface(polygon, terrain, lift=0.0, least=1e-6):
    """(vertices, triangles) of a draped polygon, normals up; shared corners are welded."""
    pieces = [p for p in terrain.pieces(polygon) if p.geom_type == "Polygon" and p.area > least]
    if not pieces:
        return np.empty((0, 3)), np.empty((0, 3), int)
    tris = shapely.get_parts(shapely.constrained_delaunay_triangles(np.array(pieces, dtype=object)))
    xy = shapely.get_coordinates(tris).reshape(-1, 4, 2)[:, :3]
    a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    xy[area < 0] = xy[area < 0][:, ::-1]
    flat, back = np.unique(np.round(xy[np.abs(area) > 1e-9].reshape(-1, 2), 4), axis=0, return_inverse=True)
    faces = back.reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    return np.column_stack([flat, terrain.at(flat) + lift]), faces


def kerb(lines, terrain, top):
    """(vertices, quads) of an upright strip from the road up to `top` above it."""
    verts, faces = [], []
    for g in terrain.pieces(lines):
        if g.geom_type != "LineString" or g.length < 1e-4:
            continue
        xy = shapely.get_coordinates(g)
        z, n = terrain.at(xy), len(verts)
        verts += [(x, y, h) for (x, y), h in zip(xy, z)] + [(x, y, h + top) for (x, y), h in zip(xy, z)]
        k = len(xy)
        faces += [(n + i, n + i + 1, n + k + i + 1, n + k + i) for i in range(k - 1)]
    return np.array(verts).reshape(-1, 3), np.array(faces, int).reshape(-1, 4)
