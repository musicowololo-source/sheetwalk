"""Find the axis of a scroll (its umbilicus) from the Lasagna model.

The axis is the deepest place: whichever way one leaves the scroll from there, one crosses all
of its windings. So the sheets are counted along straight lines from every place in every
direction, and the axis is the smooth path from bottom to top on which their mean is highest.
Unlike the shape of the sheets this still works on a crushed scroll, where they are round nowhere.
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np

from .volumes import WORKERS, Axis

CELL = 32  # voxels per cell of the cross-sections
EVERY = 256  # voxels between cross-sections
WAYS = 48  # directions in which the sheets are counted
STIFF = 0.002  # cost of a step of one cell from one cross-section to the next, squared; the deepest place counts 1
MOVES = 6  # largest such step, in cells


def section(scroll, z, pool):
    """Means per cell near height z: density times n n' (yy yx xx) for the sheet normals n, then the density."""
    fields = [scroll.fields[key] for key in ("grad_mag", "ny", "nx")]
    size, chunk = scroll.scale, fields[0].chunks[0]
    layer = int(z / size) // chunk
    per = int(CELL / size)  # samples per cell
    cells = chunk // per
    grid = fields[0].grid()[1:]
    out = np.zeros((grid[0] * cells, grid[1] * cells, 4), np.float32)

    def load(place):
        j, k = place
        density = fields[0].chunk(layer, j, k)
        if density is None or not density.any():
            return
        w = density[::4].astype(np.float32) / 1000
        y, x = ((field.chunk(layer, j, k)[::4].astype(np.float32) - 128) / 127 for field in fields[1:])
        part = out[j * cells : (j + 1) * cells, k * cells : (k + 1) * cells]
        for i, value in enumerate((w * y * y, w * y * x, w * x * x, w)):
            part[..., i] = value.mean(0).reshape(cells, per, cells, per).mean((1, 3))

    list(pool.map(load, np.ndindex(*grid)))
    return out


@nb.njit(parallel=True, nogil=True)
def depth(cross):
    """How many sheets lie between each cell and the outside, on average over all ways out."""
    height, width = cross.shape[:2]
    out = np.zeros((height, width))
    for i in nb.prange(height):
        for j in range(width):
            if cross[i, j, 3] == 0:
                continue
            for way in range(WAYS):
                dy, dx = np.sin(2 * np.pi * way / WAYS), np.cos(2 * np.pi * way / WAYS)
                y, x = i + 0.5, j + 0.5
                while 0 <= y < height and 0 <= x < width:
                    yy, yx, xx, density = cross[int(y), int(x)]
                    out[i, j] += np.sqrt(max(0.0, (yy * dy * dy + 2 * yx * dy * dx + xx * dx * dx) * density))
                    y += dy
                    x += dx
    return out * CELL / WAYS


def best_path(maps, stiff):
    """Row and column per map for the path with the largest sum of answers less its bends."""
    span = 2 * MOVES + 1
    shape, total, came_from = maps[0].shape, maps[0], []
    for current in maps[1:]:
        padded = np.pad(total, MOVES, constant_values=-1e9)
        best, move = np.full(shape, -1e9), np.zeros(shape, np.int64)
        for i, j in np.ndindex(span, span):
            value = padded[i : i + shape[0], j : j + shape[1]] - stiff * ((i - MOVES) ** 2 + (j - MOVES) ** 2)
            better = value > best
            best[better], move[better] = value[better], i * span + j
        came_from.append(move)
        total = best + current
    y, x = np.unravel_index(total.argmax(), shape)
    path = [(y, x)]
    for move in reversed(came_from):
        i, j = divmod(int(move[y, x]), span)
        y, x = y + i - MOVES, x + j - MOVES
        path.append((y, x))
    return np.array(path[::-1])


def find_axis(scroll, z_range=None, log=print):
    """The axis, and the number of sheets around each of its points."""
    z0, z1 = z_range or (0, scroll.shape[0])
    heights = np.arange(EVERY // 2, scroll.shape[0], EVERY)
    heights = heights[(heights > z0 - EVERY) & (heights < z1 + EVERY)]
    with ThreadPoolExecutor(WORKERS) as pool:
        maps = []
        for z in heights:
            maps.append(depth(section(scroll, z, pool)))
            log(f"cross-section at {z} of {scroll.shape[0]}: {maps[-1].max():.0f} sheets around the deepest place")
    path = best_path([m / max(m.max(), 1e-9) for m in maps], STIFF)
    around = np.array([m[tuple(p)] for m, p in zip(maps, path)])
    return Axis(np.column_stack([heights, (path + 0.5) * CELL])), around


def write_axis(axis, path):
    """As control points in the layout of the published umbilicus files."""
    points = [dict(z=float(z), y=float(y), x=float(x)) for z, y, x in axis.points]
    path.write_text(json.dumps(dict(control_points=points), indent=1) + "\n")
