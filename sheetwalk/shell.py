"""Outer shell and winding count: two more inputs of the spiral fit, from a finished store.

The fit holds one winding, number `num_windings`, on a closed surface around the scroll. Which
number belongs to a given surface is guesswork unless the windings are counted. Here both come
from the same count: the number is the one that is still met in most directions, and the
surface is drawn where that winding runs. Where the outer windings are lost, it lies as many
sheet distances further out as windings are missing.
"""

import numpy as np

from . import numbering, store

SHARE = 8  # crossings per winding in each patch in which the outermost sheets are looked at
LEAST = 6  # crossings that must have a number or a larger one for it to count in a patch
INNER = 8  # windings over which the distance of the sheets is measured
COVERED = 0.9  # share of the directions in which the outermost number may not be larger


def outermost(z, column, number, radius, shape):
    """Per patch the outermost number, its radius, and the distance of the sheets inside it."""
    top, at, gap = (np.full(shape, np.nan) for _ in range(3))
    patch = z * shape[1] + column
    order = np.lexsort((-number, patch))
    edge = np.flatnonzero(np.diff(patch[order], prepend=-1))
    for lo, hi in zip(edge, np.append(edge[1:], len(order))):
        k = order[lo:hi]
        if len(k) < 4 * LEAST:
            continue
        n, r, where = number[k], radius[k], divmod(int(patch[k[0]]), shape[1])
        top[where] = n[LEAST - 1]
        at[where] = np.median(r[n == top[where]])
        near = n >= top[where] - INNER
        if np.ptp(n[near]) >= INNER // 2:
            gap[where] = -np.polyfit(n[near] * -1.0, r[near], 1)[0]
    return top, at, gap


def smooth(values, size):
    """Median over neighbouring patches, closed around the axis, ignoring those without a value."""
    h = size // 2
    wide = np.pad(np.pad(values, ((h, h), (0, 0)), "edge"), ((0, 0), (h, h)), "wrap")
    return np.nanmedian(np.lib.stride_tricks.sliding_window_view(wide, (size, size)), axis=(2, 3))


def shell(root, axis, z_range=None):
    """Winding count, and the radius of that winding by z and direction.

    Directions are angles of the spiral, see `numbering.angles`. Returns the count, the heights
    of the rows, the radius, and the outermost number that was met there.
    """
    rays = store.read(root, z_range)
    sense = rays["manifest"]["numbering"]["spiral_outward_sense"]
    ray = np.repeat(np.arange(len(rays["origin"])), np.diff(rays["offsets"]))
    known = rays["winding"] > numbering.NONE
    points = (rays["origin"][ray] + rays["t"][:, None] * rays["step"][ray])[known]
    number, first = rays["winding"][known].astype(int), points[:, 0].min()
    radius = np.linalg.norm(points[:, 1:] - axis(points[:, 0]), axis=1)
    # patches of equal height and width, on the outermost winding
    height, wide, windings = np.ptp(points[:, 0]) + 1, np.quantile(radius, 0.98), np.quantile(number, 0.98)
    side = np.sqrt(SHARE * height * np.pi * wide * max(windings, 1) / len(points))
    shape = max(1, round(height / side)), max(8, round(2 * np.pi * wide / side))
    side = height / shape[0]
    row = np.minimum((points[:, 0] - first) / side, shape[0] - 1).astype(int)
    column = (numbering.angles(points, axis, sense) / (2 * np.pi) * shape[1]).astype(int) % shape[1]
    top, at, gap = outermost(row, column, number, radius, shape)
    count = int(np.nanquantile(top, COVERED))
    gap = np.clip(smooth(gap, 5), 4, 60)
    out = smooth(at + (count - top) * gap, 5)
    out = np.where(np.isfinite(out), out, smooth(out, 11))  # small holes only
    return count, first + (np.arange(shape[0]) + 0.5) * side, out, top
