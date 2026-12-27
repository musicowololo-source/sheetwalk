"""The winding field: a smooth function that gives every place of a zone its winding number.

On sheet number w the field is w plus the turns made since that winding began, so it has no step
anywhere around the axis. Two things are known about it:

- at the numbered crossings of a store, its value
- everywhere in the papyrus, its slope: across the sheets it grows by their density, along them
  only by the angle. Both come from the Lasagna fields.

This makes a sparse system of linear equations, one unknown per grid node. It is solved by
conjugate gradients on three grids, each finer than the last, a few times on each: crossings
and slopes that do not fit lose their weight from one round to the next. So a wrong number
among right ones does no harm. A zone of 576 slices takes well under a minute on two cores.

A whole scroll is solved zone by zone. The zones overlap, and are blended when they are read.
"""

import json
from pathlib import Path

import numba as nb
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from . import orient, store
from .inputs import RAYS
from .kernels import _field_row
from .numbering import NONE, angles
from .volumes import Window, walk

GRIDS = (96, 48, 24)  # distance of the grid nodes in voxels, each half the one before
FIRST = (8.0, 4.0, 2.0, 1.0, 0.7)  # misfit in windings that halves a weight, round by round, first grid
LATER = (1.0, 0.6, 0.4, 0.3)  # the same on the finer grids
STEPS = (300, 60)  # most steps of the solver in a round: first grid, finer grids
CROSSING = 0.2  # spread of a right crossing around the field, in windings
SLOPE = 0.4  # spread of the slope over 24 voxels, in windings
LOOSE = 1e-3  # weight of the slope where there is no papyrus: none is expected
AIR = 0.02  # weight outside the scroll: there the field goes on growing, or windings that leave could not return
SECTORS = 72  # directions in which the end of the papyrus is looked for
UNIT_CELL, UNIT_MOST, UNIT_PRIOR = 192.0, 300, 30.0  # see `density_unit`
FEWEST = 100  # numbered crossings that a zone must have, there may be none at the ends of a scroll
ZONE, OVER = 576, 96  # voxels along z solved at once, and how far a zone goes beyond on both sides
AROUND = 300  # voxels around the seeds of all rays that the field covers
FOLDER, STEPS_STORED = "winding_field", 200  # where zones are kept, as whole numbers of this many steps per winding


@nb.njit(parallel=True, nogil=True)
def tensors(f, lo, h, cells):
    """Sums over the Lasagna samples of each cell: density times n n' (zz yy xx zy zx yx), density, samples used, all."""
    out = np.zeros((cells[0], cells[1], cells[2], 9), np.float32)
    c, s = f.nx.shape[1], f.scale
    for i in nb.prange(cells[0]):
        for a in range(int(np.ceil((lo[0] + i * h) / s)), int(np.ceil((lo[0] + (i + 1) * h) / s))):
            if a * s < f.lo or a * s >= f.hi:
                continue
            for j in range(cells[1]):
                for b in range(int(np.ceil((lo[1] + j * h) / s)), int(np.ceil((lo[1] + (j + 1) * h) / s))):
                    for k in range(cells[2]):
                        o = out[i, j, k]
                        for d in range(int(np.ceil((lo[2] + k * h) / s)), int(np.ceil((lo[2] + (k + 1) * h) / s))):
                            o[8] += 1
                            row = _field_row(f, a, b, d)
                            if row < 0:
                                continue
                            p, q, r = a % c, b % c, d % c
                            u, v, w = f.nx[row, p, q, r], f.ny[row, p, q, r], float(f.density[row, p, q, r])
                            if (u == 0 and v == 0) or w == 0:
                                continue
                            x, y = (u - 128) / 127.0, (v - 128) / 127.0
                            z = np.sqrt(max(0.0, 1.0 - x * x - y * y))
                            o[0] += w * z * z
                            o[1] += w * y * y
                            o[2] += w * x * x
                            o[3] += w * z * y
                            o[4] += w * z * x
                            o[5] += w * y * x
                            o[6] += w
                            o[7] += 1
    return out


def halved(t):
    """The tensors of cells twice as large."""
    t = np.pad(t, [(0, n % 2) for n in t.shape[:3]] + [(0, 0)])
    n = [k // 2 for k in t.shape[:3]]
    return t.reshape(n[0], 2, n[1], 2, n[2], 2, 9).sum((1, 3, 5))


def slopes(t):
    """Normal times density per voxel (z y x, sign open), how parallel the normals are, share of papyrus."""
    full = np.empty(t.shape[:3] + (3, 3))
    for k, (a, b) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        full[..., a, b] = full[..., b, a] = t[..., k]
    size, vector = np.linalg.eigh(full)
    size, vector = np.maximum(size[..., -1], 0), vector[..., -1]
    parallel = size / np.maximum(t[..., 6], 1e-9)
    density = t[..., 6] / np.maximum(t[..., 8], 1) / 1000 * np.sqrt(parallel)
    return vector * density[..., None], parallel, t[..., 7] / np.maximum(t[..., 8], 1)


def turn_slope(points, axis, sense):
    """Slope (z y x) of the turns around the axis."""
    centre, lean = axis(points[:, 0]), (axis(points[:, 0] + 5) - axis(points[:, 0] - 5)) / 10
    y, x = points[:, 1] - centre[:, 0], points[:, 2] - centre[:, 1]
    square = np.maximum(y * y + x * x, 900.0) * 2 * np.pi
    sign = 1 if sense == "CW" else -1
    along_y, along_x = sign * x / square, -sign * y / square
    return np.stack([-(along_y * lean[:, 0] + along_x * lean[:, 1]), along_y, along_x], -1)


@nb.njit(nogil=True, cache=True)
def _corners(points, lo, h, shape, index, share):
    for c in range(len(points)):
        q = np.empty(3)
        b = np.empty(3, np.int64)
        for d in range(3):
            q[d] = (points[c, d] - lo[d]) / h
            b[d] = min(max(int(np.floor(q[d])), 0), shape[d] - 2)
            q[d] = min(max(q[d] - b[d], 0.0), 1.0)
        for e in range(8):
            u, v, w = e >> 2, (e >> 1) & 1, e & 1
            index[c, e] = ((b[0] + u) * shape[1] + b[1] + v) * shape[2] + b[2] + w
            share[c, e] = (q[0] if u else 1 - q[0]) * (q[1] if v else 1 - q[1]) * (q[2] if w else 1 - q[2])


@nb.njit(nogil=True, cache=True)
def _gather(index, share, values):
    out = np.zeros(len(index))
    for c in range(len(index)):
        for e in range(8):
            out[c] += share[c, e] * values[index[c, e]]
    return out


@nb.njit(nogil=True)
def _scatter(index, share, values, power, out):
    for c in range(len(index)):
        for e in range(8):
            out[index[c, e]] += share[c, e] ** power * values[c]


class Field:
    """Values on the nodes of a regular grid, trilinear in between."""

    def __init__(self, lo, h, shape, values=None):
        self.lo, self.h, self.shape = np.asarray(lo, float), float(h), tuple(int(n) for n in shape)
        self.values = values

    def corners(self, points):
        index, share = np.empty((len(points), 8), np.int64), np.empty((len(points), 8), np.float32)
        _corners(np.asarray(points, float), self.lo, self.h, np.array(self.shape), index, share)
        return index, share

    def nodes(self):
        grid = np.meshgrid(*(np.arange(n) for n in self.shape), indexing="ij")
        return self.lo + np.stack(grid, -1).reshape(-1, 3) * self.h

    def __call__(self, points):
        out, values = np.empty(len(points)), self.values.ravel()
        for a in range(0, len(points), 1 << 20):
            out[a : a + (1 << 20)] = _gather(*self.corners(points[a : a + (1 << 20)]), values)
        return out

    def windings(self, points, axis, sense):
        """Winding number at each point, a whole one on a sheet."""
        return self(points) - angles(np.asarray(points, float), axis, sense) / (2 * np.pi)


@nb.njit(parallel=True, nogil=True, fastmath=True)
def _apply(x, w, diagonal, index, share, weight, first, last, out):
    """Product of the matrix with x: slopes between neighbouring nodes, then the crossings.

    first, last: the crossings, sorted by z, of each layer of cells. Layers with a free one
    between them share no node, so they can be worked on at the same time.
    """
    n0, n1, n2 = w.shape[1:]
    s0, s1 = n1 * n2, n2
    for i in nb.prange(n0):
        for j in range(n1):
            for k in range(n2):
                p = (i * n1 + j) * n2 + k
                s = diagonal[p] * x[p]
                if i > 0:
                    s -= w[0, i - 1, j, k] * x[p - s0]
                if i < n0 - 1:
                    s -= w[0, i, j, k] * x[p + s0]
                if j > 0:
                    s -= w[1, i, j - 1, k] * x[p - s1]
                if j < n1 - 1:
                    s -= w[1, i, j, k] * x[p + s1]
                if k > 0:
                    s -= w[2, i, j, k - 1] * x[p - 1]
                if k < n2 - 1:
                    s -= w[2, i, j, k] * x[p + 1]
                out[p] = s
    for odd in range(2):
        for half in nb.prange((len(first) + 1 - odd) // 2):
            for c in range(first[2 * half + odd], last[2 * half + odd]):
                v = 0.0
                for e in range(8):
                    v += share[c, e] * x[index[c, e]]
                v *= weight[c]
                for e in range(8):
                    out[index[c, e]] += share[c, e] * v


@nb.njit(parallel=True, nogil=True, fastmath=True)
def _step(x, r, z, p, q, diagonal, rz):
    """One step of preconditioned conjugate gradients, q is the product with p."""
    pq = 0.0
    for i in nb.prange(len(p)):
        pq += p[i] * q[i]
    a, new = rz / pq, 0.0
    for i in nb.prange(len(p)):
        x[i] += a * p[i]
        r[i] -= a * q[i]
        z[i] = r[i] / diagonal[i]
        new += r[i] * z[i]
    for i in nb.prange(len(p)):
        p[i] = z[i] + new / rz * p[i]
    return new


class Level:
    """The equations on one grid."""

    def __init__(self, lo, h, slope, trust, points, coarse):
        """slope: of the field, per voxel, in each cell; trust: weight of each cell"""
        self.field = f = Field(lo, h, [n + 1 for n in trust.shape])
        self.index, self.share = f.corners(points)
        layer = np.clip(np.floor((points[:, 0] - f.lo[0]) / h), 0, f.shape[0] - 2)
        self.first = np.searchsorted(layer, np.arange(f.shape[0] - 1))
        self.last = np.searchsorted(layer, np.arange(f.shape[0] - 1), side="right")
        self.x = None if coarse is None else coarse(f.nodes())
        # weight and expected difference of each pair of neighbouring nodes, from the four cells around it
        self.trust, self.want = np.zeros((2, 3) + f.shape, np.float32)
        for d in range(3):
            total, weight = slope[..., d] * trust * h, trust
            for e in range(3):
                if e != d:
                    total, weight = _between(total, e), _between(weight, e)
            inside = tuple(slice(0, n) for n in weight.shape)
            self.trust[(d, *inside)] = weight
            self.want[(d, *inside)] = total / np.maximum(weight, 1e-6)

    def solve(self, target, misfit, most):
        """One round: weights from the present field, then the best field for them. misfit None: all count."""
        f, size = self.field, self.field.shape
        weight = np.full(len(target), 1 / CROSSING**2)
        w = np.maximum(self.trust, LOOSE).astype(float) * (f.h / 24 / SLOPE**2)
        if misfit:
            weight /= (1 + ((_gather(self.index, self.share, self.x) - target) / misfit) ** 2) ** 2
            most_off = max(0.3, misfit) * f.h / 24
        diagonal, b = np.zeros((2,) + size)
        for d in range(3):
            up, down, end = _ends(d)
            if misfit:
                off = np.diff(self.x.reshape(size), axis=d) - self.want[d][down]
                w[d][down] /= 1 + (off / most_off) ** 2
            w[d][end] = 0
            diagonal[up] += w[d][down]
            diagonal[down] += w[d][down]
            pull = w[d][down] * self.want[d][down]
            b[up] += pull
            b[down] -= pull
        diagonal, b = diagonal.ravel(), b.ravel()
        _scatter(self.index, self.share, weight * target, 1, b)
        whole = diagonal.copy()
        _scatter(self.index, self.share, weight, 2, whole)
        x = np.full(len(b), np.median(target)) if self.x is None else self.x
        q = np.empty_like(b)
        system = (w, diagonal, self.index, self.share, weight, self.first, self.last, q)
        _apply(x, *system)
        r = b - q
        z = r / whole
        p, rz = z.copy(), float(r @ z)
        enough = rz * 1e-6
        for _ in range(most):
            if rz <= enough:
                break
            _apply(p, *system)
            rz = _step(x, r, z, p, q, whole, rz)
        self.x, f.values = x, x.reshape(size)
        return self.misfit(target)

    def misfit(self, target):
        return np.abs(_gather(self.index, self.share, self.x) - target)


def _between(a, axis):
    """Means of neighbours along an axis, with a cell of zeros added at both ends."""
    a = np.pad(a, [(1, 1) if e == axis else (0, 0) for e in range(3)])
    return (a.take(range(1, a.shape[axis]), axis) + a.take(range(a.shape[axis] - 1), axis)) / 2


def _ends(axis):
    part = lambda s: tuple(s if e == axis else slice(None) for e in range(3))
    return part(slice(1, None)), part(slice(None, -1)), part(slice(-1, None))


def density_unit(points, number, ray, slope, lo, h):
    """Density over one winding, on a coarse grid: it is not one everywhere, so it is measured.

    Each pair of neighbouring crossings one winding apart gives a value; the medians of the
    cells help each other, and all of them together where there are few.
    """
    a = np.flatnonzero((np.diff(ray) == 0) & (np.diff(number) == 1))
    middle, way = (points[a] + points[a + 1]) / 2, points[a + 1] - points[a]
    cell = np.floor((middle - lo) / h).astype(int)
    inside = ((cell >= 0) & (cell < slope.shape[:3])).all(1)
    value = np.abs((slope[tuple(cell[inside].T)] * way[inside]).sum(1))
    shape = np.ceil(np.array(slope.shape[:3]) * h / UNIT_CELL).astype(int)
    place = np.ravel_multi_index(np.minimum((middle[inside] - lo) // UNIT_CELL, shape - 1).astype(int).T, shape)
    order = np.lexsort((value, place))
    place, value = place[order], value[order]
    edge = np.flatnonzero(np.diff(place, prepend=-1))
    total, weight = np.zeros((2,) + tuple(shape))
    for first, last in zip(edge, np.append(edge[1:], len(place))):
        w = min(last - first, UNIT_MOST)
        weight.flat[place[first]], total.flat[place[first]] = w, w * value[(first + last) // 2]
    total, weight = (gaussian_filter(v, 0.8, mode="constant") for v in (total, weight))
    usual = np.median(value) if len(value) else 1.0
    return (total + UNIT_PRIOR * usual) / (weight + UNIT_PRIOR)


def _outside(points, papyrus, axis):
    """Which cells lie further from the axis than any papyrus in their direction."""
    offset = points[:, 1:] - axis(points[:, 0])
    away = np.linalg.norm(offset, axis=1)
    sector = np.floor(np.arctan2(offset[:, 0], offset[:, 1]) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
    layer = np.unravel_index(np.arange(len(points)), papyrus.shape)[0]
    end, k = np.zeros((len(papyrus), SECTORS)), papyrus.ravel()
    np.maximum.at(end, (layer[k], sector[k]), away[k])
    end = np.maximum(end, 0.9 * np.maximum(np.roll(end, 1, 1), np.roll(end, -1, 1)))
    return away > end[layer, sector], offset / np.maximum(away, 1)[:, None]


def solve(points, number, ray, axis, sense, fields, z_range, box=None, log=print):
    """The winding field of a zone, or None where next to no crossing has a number.

    points, number, ray: the crossings of a store with their winding numbers and rays
    fields: the Lasagna fields as `volumes.Window` gives them, for z_range
    box: y0, y1, x0, x1 to cover (default: all crossings)
    """
    known = (number > NONE) & (points[:, 0] >= z_range[0]) & (points[:, 0] < z_range[1])
    if known.sum() < FEWEST:
        return None
    order = np.argsort(points[known, 0], kind="stable")
    x, turns = points[known].astype(float), angles(points[known].astype(float), axis, sense) / (2 * np.pi)
    if box is None:
        box = np.stack([x[:, 1:].min(0) - 100, x[:, 1:].max(0) + 100], 1).ravel()
    lo, hi = np.array([z_range[0], *box[::2]], float), np.array([z_range[1], *box[1::2]], float)
    parts = [tensors(fields, lo, float(GRIDS[-1]), np.ceil((hi - lo) / GRIDS[-1]).astype(np.int64))]
    for _ in GRIDS[1:]:
        parts.append(halved(parts[-1]))
    fine = slopes(parts[0])[0]
    along = number[known] + np.append(0, np.cumsum(np.round(np.diff(turns)))) * (np.diff(ray[known], prepend=-1) == 0)
    unit = density_unit(x, along, ray[known], fine, lo, GRIDS[-1])
    x, target, field = x[order], (number[known] + turns)[order], None
    for h, tensor in zip(GRIDS, parts[::-1]):
        slope, parallel, share = slopes(tensor)
        cells = lo + (np.stack(np.meshgrid(*(np.arange(n) for n in share.shape), indexing="ij"), -1) + 0.5) * h
        slope /= map_coordinates(unit, np.moveaxis((cells - lo) / UNIT_CELL - 0.5, -1, 0), order=1, mode="nearest")[
            ..., None
        ]
        cells, slope, has = cells.reshape(-1, 3), slope.reshape(-1, 3), share.ravel() > 0
        size = np.linalg.norm(slope[has], axis=1)
        normal, turning = slope[has] / np.maximum(size, 1e-9)[:, None], turn_slope(cells, axis, sense)
        if field is None:
            scale = orient.CELL / h
            there = lambda z: (axis(z / scale + lo[0]) - lo[1:]) * scale
            sign = orient.outward(np.round((cells[has] - lo) * scale).astype(int), normal, there)
        else:  # the coarser field already knows where outward is
            gain = field(cells[has] + 24 * normal) - field(cells[has] - 24 * normal)
            sign = np.where(gain >= 48 * (turning[has] * normal).sum(1), 1.0, -1.0)
        slope[has] *= sign[:, None]
        trust = np.where(has, share.ravel() * np.clip(2 * parallel.ravel() - 1, 0.05, 1), 0)
        air, away = _outside(cells, share > 0.2, axis)
        slope[air, 0], slope[air, 1:] = 0, away[air] * np.median(size)
        slope[has | air] += turning[has | air]
        trust[air] = AIR
        level = Level(lo, h, slope.reshape(share.shape + (3,)), trust.reshape(share.shape), x, field)
        for k, misfit in enumerate(FIRST if field is None else LATER):
            off = level.solve(target, None if field is None and k == 0 else misfit, STEPS[field is not None])
        field = level.field
        log(
            f"grid of {h}: {np.mean(off < 0.5):.1%} of the crossings within half a winding, {np.mean(off < 0.25):.1%} within a quarter"
        )
    return field


def build(scroll, folder, z_range=None, log=print):
    """Solve the zones of z_range that `folder` does not have yet, from the store in it."""
    out = Path(folder) / FOLDER
    out.mkdir(exist_ok=True)
    low, high, numbering = store.extent(Path(folder) / RAYS)
    box = np.stack([np.maximum(low - AROUND, 0), np.minimum(high + AROUND, scroll.shape)], 1)[1:].ravel() // 24 * 24
    facts = dict(box=box.tolist(), spacing=GRIDS[-1], zone=ZONE, over=OVER, steps=STEPS_STORED, **numbering)
    text, described = json.dumps(facts, indent=1) + "\n", out / "field.json"
    if described.exists() and described.read_text() != text:
        for file in out.glob("zone_*.npy"):  # of another count
            file.unlink()
    described.write_text(text)
    z0, z1 = z_range or (0, scroll.shape[0])
    todo = [z for z in range(z0 // ZONE * ZONE, z1, ZONE) if not _zone(out, z).exists()]
    todo = [z for z in todo if low[0] - OVER < z + ZONE and z < high[0] + OVER]
    if not todo:
        return
    window = Window(scroll, 2 * (ZONE + 2 * OVER), box.tolist(), only="fields")
    reach = lambda z: (max(z - OVER, 0), min(z + ZONE + OVER, scroll.shape[0]))
    for z, (_, fields) in walk(window, todo, reach):
        rays = store.read(Path(folder) / RAYS, (z - OVER - 200, z + ZONE + OVER + 200))
        ray = np.repeat(np.arange(len(rays["origin"])), np.diff(rays["offsets"]))
        points = rays["origin"][ray] + rays["t"][:, None] * rays["step"][ray]
        log(f"winding field from z {z} to {z + ZONE}")
        sense = numbering["spiral_outward_sense"]
        field = solve(points, rays["winding"], ray, scroll.axis, sense, fields, reach(z), box, log)
        if field is None:
            log("no numbered crossings there, so no windings")
            continue
        part = _zone(out, z).with_suffix(".part")
        with open(part, "wb") as file:
            np.save(file, np.round(field.values * STEPS_STORED).astype(np.int16))
        part.rename(_zone(out, z))


def _zone(folder, z):
    return Path(folder) / f"zone_{z:05d}.npy"


def read(folder, z_range):
    """The field of a scroll for a range of z, blended from the zones around it."""
    folder = Path(folder) / FOLDER
    facts = json.loads((folder / "field.json").read_text())
    h, zone, over = (facts[k] for k in ("spacing", "zone", "over"))
    first, last = max(0, int(z_range[0] // h)), int(-(-z_range[1] // h)) + 1
    total = weight = None
    for z in range((first * h - over) // zone * zone, last * h + over, zone):
        if not _zone(folder, z).exists():
            continue
        values = np.load(_zone(folder, z), mmap_mode="r")
        begin = max(z - over, 0) // h
        a, b = max(first, begin), min(last, begin + len(values))
        if a >= b:
            continue
        if total is None:
            total, weight = np.zeros((last - first,) + values.shape[1:], np.float32), np.zeros(last - first, np.float32)
        level = np.arange(a, b) * h
        inside = np.minimum(level - (z - over), z + zone + over - level) / (2 * over)
        share = np.clip(inside, 1e-3, 1).astype(np.float32)
        total[a - first : b - first] += values[a - begin : b - begin] * share[:, None, None]
        weight[a - first : b - first] += share
    if total is None:
        return None
    total /= np.where(weight > 0, weight, np.nan)[:, None, None] * facts["steps"]
    return Field([first * h, facts["box"][0], facts["box"][2]], h, total.shape, total)
