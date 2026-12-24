"""The scan around an unrolled winding, as a stack of layers: what ink detectors read.

Layer 0 is the outermost. The middle one lies on the surface, and the layers are as far apart as
the pixels, so the stack is a flat, undistorted block of papyrus.
"""

import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np

from .volumes import WORKERS

BLOCK = 96  # pixels: edge of the parts of a surface that are sampled at once
KEPT = 1.2e9  # bytes of decoded chunks kept in memory
WIDEST = 900  # voxels; a part that spans more is torn and stays empty


@nb.njit(nogil=True)
def _sample(volume, corner, points, normals, offsets, out):
    """Trilinear values at points + offset * normal, into out[layer, row, column]."""
    for k in range(len(offsets)):
        for i in range(points.shape[0]):
            for j in range(points.shape[1]):
                z = points[i, j, 0] + offsets[k] * normals[i, j, 0] - corner[0]
                y = points[i, j, 1] + offsets[k] * normals[i, j, 1] - corner[1]
                x = points[i, j, 2] + offsets[k] * normals[i, j, 2] - corner[2]
                if not (0 <= z < volume.shape[0] - 1 and 0 <= y < volume.shape[1] - 1 and 0 <= x < volume.shape[2] - 1):
                    continue
                p, q, r = int(z), int(y), int(x)
                a, b, c = z - p, y - q, x - r
                near = (1 - b) * ((1 - c) * volume[p, q, r] + c * volume[p, q, r + 1])
                near += b * ((1 - c) * volume[p, q + 1, r] + c * volume[p, q + 1, r + 1])
                far = (1 - b) * ((1 - c) * volume[p + 1, q, r] + c * volume[p + 1, q, r + 1])
                far += b * ((1 - c) * volume[p + 1, q + 1, r] + c * volume[p + 1, q + 1, r + 1])
                out[k, i, j] = (1 - a) * near + a * far + 0.5


@nb.njit(nogil=True)
def strongest(points, normals, offsets, scale, layer, slots, data, out):
    """The largest value among the voxels at points + offset * normal, into out[row, column].

    data: chunks of one layer, side by side in the volume. slots: where in it each of them is, or -1
    scale: how many voxels of the points one voxel of the volume is long
    """
    deep, tall, wide = data.shape[1:]
    for i in range(points.shape[0]):
        for j in range(points.shape[1]):
            for offset in offsets:
                z = (points[i, j, 0] + offset * normals[i, j, 0] + 0.5) / scale
                y = (points[i, j, 1] + offset * normals[i, j, 1] + 0.5) / scale
                x = (points[i, j, 2] + offset * normals[i, j, 2] + 0.5) / scale
                if not (z >= layer * deep and z < (layer + 1) * deep and y >= 0 and x >= 0):
                    continue
                p, q, r = int(z), int(y), int(x)
                if q // tall < slots.shape[0] and r // wide < slots.shape[1]:
                    slot = slots[q // tall, r // wide]
                    if slot >= 0:
                        out[i, j] = max(out[i, j], data[slot, p % deep, q % tall, r % wide])


class Chunks:
    """Boxes of a zarr array, read by several threads. The chunks used last stay in memory.

    scale: how many voxels of the count one of its voxels is long
    """

    def __init__(self, array, scale=1):
        self.array, self.most = array, max(24, int(KEPT / np.prod(array.chunks) / array.dtype.itemsize))
        self.scale = float(scale)
        self.held, self.lock = OrderedDict(), threading.Lock()

    def chunk(self, index):
        with self.lock:
            entry = self.held.get(index)
            first = entry is None
            if first:
                entry = self.held[index] = [threading.Event(), None]
                if len(self.held) > self.most:
                    self.held.popitem(last=False)
            else:
                self.held.move_to_end(index)
        if first:
            try:
                entry[1] = self.array.chunk(*index)
            finally:
                entry[0].set()
        entry[0].wait()
        return entry[1]

    def box(self, lo, hi):
        size, grid = self.array.chunks, self.array.grid()
        out = np.zeros([b - a for a, b in zip(lo, hi)], self.array.dtype)
        spans = [range(max(0, a // c), min((b - 1) // c, n - 1) + 1) for a, b, c, n in zip(lo, hi, size, grid)]
        for index in ((i, j, k) for i in spans[0] for j in spans[1] for k in spans[2]):
            data = self.chunk(index)
            if data is None:
                continue
            first = [i * c for i, c in zip(index, size)]
            both = [(max(a, f), min(b, f + c)) for a, b, f, c in zip(lo, hi, first, size)]
            to = tuple(slice(p - a, q - a) for (p, q), a in zip(both, lo))
            out[to] = data[tuple(slice(p - f, q - f) for (p, q), f in zip(both, first))]
        return out


def finer(points, step, rows, columns=None):
    """A surface with one point per pixel, for these rows and columns of pixels, smooth between the points given.

    points: grid of points z y x, NaN where there are none, `step` pixels from one to the next
    """
    if columns is None:
        columns = np.arange(int((points.shape[1] - 1) * step) + 1)
    for axis, at in enumerate((np.asarray(rows), np.asarray(columns))):
        i = np.clip((at / step).astype(int), 0, points.shape[axis] - 2)
        t = (at / step - i).astype(np.float32).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        edge = np.full_like(np.take(points, [0], axis), np.nan)
        padded = np.concatenate([edge, points, edge], axis)
        a, b, c, d = (np.take(padded, i + k, axis) for k in range(4))
        # Catmull-Rom splines, that run out straight at an edge
        a, d = np.where(np.isfinite(a), a, 2 * b - c), np.where(np.isfinite(d), d, 2 * c - b)
        points = b + t / 2 * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
    return points


def sample(points, normals, chunks, offsets):
    """The volume behind `chunks` in layers around a surface: layer, row, column. 0 where there is none."""
    offsets = np.asarray(offsets, float)
    out = np.zeros((len(offsets),) + points.shape[:2], np.uint8)

    def part(corner):
        at = tuple(slice(c, c + BLOCK) for c in corner)
        p, n = points[at], normals[at]
        ends = np.stack([p + offsets[0] * n, p + offsets[-1] * n]).reshape(-1, 3)
        ends = ends[np.isfinite(ends).all(1)]
        if not len(ends):
            return
        lo, hi = np.floor(ends.min(0)).astype(int) - 1, np.ceil(ends.max(0)).astype(int) + 2
        if (hi - lo).max() < WIDEST:
            volume = chunks.box(lo.tolist(), hi.tolist())
            _sample(volume, lo.astype(float), p, n, offsets, out[(slice(None),) + at])

    corners = [(i, j) for i in range(0, points.shape[0], BLOCK) for j in range(0, points.shape[1], BLOCK)]
    with ThreadPoolExecutor(WORKERS // 4) as pool:
        list(pool.map(part, corners))
    return out
