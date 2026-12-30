"""Windings as contours of the winding field: in every slice the line on which it has a whole number."""

import numba as nb
import numpy as np
from scipy.ndimage import uniform_filter1d

from .kernels import _surface_at

SPACING = 6.0  # voxels between neighbouring points of a winding
STRIDE = 4.0  # voxels per cell of the tracing
OVERLAP = 0.03  # turns a winding goes on after it has come around
LONGEST = 20000  # cells a winding may pass through
NEAR = 6  # voxels beside a contour within which a predicted sheet counts
WIDE, FEWEST = 101, 0.1  # points looked at together, and share with a sheet below which the contour is in the air


@nb.njit(nogil=True, inline="always")
def _value(f, lo, h, z, y, x):
    """The field at a place, NaN outside."""
    a, b, c = (z - lo[0]) / h, (y - lo[1]) / h, (x - lo[2]) / h
    i, j, k = int(np.floor(a)), int(np.floor(b)), int(np.floor(c))
    if i < 0 or j < 0 or k < 0 or i > f.shape[0] - 2 or j > f.shape[1] - 2 or k > f.shape[2] - 2:
        return np.nan
    a, b, c = a - i, b - j, c - k
    near = (1 - b) * ((1 - c) * f[i, j, k] + c * f[i, j, k + 1]) + b * (
        (1 - c) * f[i, j + 1, k] + c * f[i, j + 1, k + 1]
    )
    i += 1
    far = (1 - b) * ((1 - c) * f[i, j, k] + c * f[i, j, k + 1]) + b * (
        (1 - c) * f[i, j + 1, k] + c * f[i, j + 1, k + 1]
    )
    return (1 - a) * near + a * far


@nb.njit(nogil=True, inline="always")
def _number(f, lo, h, z, centre, side, corner, turns, angle):
    """Winding number at the corner of a cell, on the branch that belongs to these turns at this angle.

    Outside the field it is infinite: where papyrus is missing a winding leaves the field, and so
    it runs along the edge until it can come back.
    """
    more = np.arctan2(corner[0], corner[1]) / (2 * np.pi) - angle
    value = _value(f, lo, h, z, centre[0] + corner[0] * STRIDE, centre[1] + side * corner[1] * STRIDE)
    return np.inf if np.isnan(value) else value - turns - more + np.round(more)


@nb.njit(nogil=True, cache=True)
def _follow(f, lo, h, z, centre, side, winding, start, out):
    """The contour of one winding in one slice, through square cells of STRIDE voxels.

    It is kept between two corners of a cell: a lower value on its left, a higher one, which is
    outward, on its right. The two corners ahead tell through which side it leaves the cell, so
    it cannot get lost, however sharp a fold is. Corners count from the axis: first the way
    across the half plane where windings begin, in the direction they run, then the way along it.

    out: for every point y, x, how far it has come around in turns, and 1 if it is on the edge of the field, else 0.
    """
    left, right, turns, angle = (0, start), (0, start + 1), 0.0, 0.0
    low = _number(f, lo, h, z, centre, side, left, turns, angle)
    high = _number(f, lo, h, z, centre, side, right, turns, angle)
    for n in range(len(out)):
        share = (winding - low) / (high - low)
        a, b = left[0] + share * (right[0] - left[0]), left[1] + share * (right[1] - left[1])
        new = np.arctan2(a, b) / (2 * np.pi)
        turns += new - angle - np.round(new - angle)
        angle = new
        out[n, 0], out[n, 1] = centre[0] + a * STRIDE, centre[1] + side * b * STRIDE
        out[n, 2], out[n, 3] = turns, np.isinf(high)
        if turns >= 1 + OVERLAP:
            return n + 1, True
        if n > 0 and left == (0, start) and right == (0, start + 1) and abs(turns) < 0.5:
            return 0, False  # a ring that does not go around the axis
        up, along = right[1] - left[1], left[0] - right[0]
        far_left, far_right = (left[0] + up, left[1] + along), (right[0] + up, right[1] + along)
        p = _number(f, lo, h, z, centre, side, far_left, turns, angle)
        q = _number(f, lo, h, z, centre, side, far_right, turns, angle)
        if p >= winding and (q >= winding or low + high + p + q >= 4 * winding):
            right, high = far_left, p
        elif q < winding:
            left, low = far_right, q
        else:
            left, right, low, high = far_left, far_right, p, q
    return len(out), False


@nb.njit(nogil=True, cache=True)
def _trace(f, lo, h, z, centre, side, winding, out):
    """One winding in one slice: number of its points in `out`, and whether it came around."""
    start, last = 2, -np.inf
    while np.isfinite(last) or start == 2:
        start += 1
        value = _value(f, lo, h, z, centre[0], centre[1] + side * start * STRIDE)
        value = np.inf if np.isnan(value) else value
        if start > 3 and last < winding <= value:
            count, around = _follow(f, lo, h, z, centre, side, winding, start - 1, out)
            if count:
                return count, around
        last = value
    return 0, False


@nb.njit(nogil=True, cache=True)
def _trace_slices(f, lo, h, heights, centre, side, winding, most):
    points = np.empty((len(heights), most, 4))
    count, around = np.zeros(len(heights), np.int64), np.zeros(len(heights), np.bool_)
    for i in range(len(heights)):
        count[i], around[i] = _trace(f, lo, h, heights[i], centre[i], side, winding, points[i])
    return points, count, around


@nb.njit(nogil=True, cache=True)
def _sheet_near(mask, z, line):
    """Which points of a contour have a predicted sheet beside them."""
    out, last = np.zeros(len(line)), len(line) - 1
    for n in range(len(line)):
        before, after = line[max(n - 2, 0)], line[min(n + 2, last)]
        y, x = after[0] - before[0], after[1] - before[1]
        size = max(np.hypot(y, x), 1e-9)
        for k in range(-NEAR, NEAR + 1):
            if _surface_at(mask, z, line[n, 0] - k * x / size, line[n, 1] + k * y / size):
                out[n] = 1
                break
    return out


def way(line, centre):
    """How far it is along a contour to each of its points, in voxels.

    Where papyrus is missing the contour wanders through the air or along the edge of the field, often by
    a long way that is another one in the next slice. What counts there is the way around the axis from
    end to end.
    """
    step, bare = np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1), line[:, 3] > 0
    ends = np.flatnonzero(np.diff(np.concatenate([[False], bare[1:] | bare[:-1], [False]]).astype(int)))
    for a, b in ends.reshape(-1, 2):
        radius = np.linalg.norm(line[[a, b], :2] - centre, axis=1)
        gap = np.hypot(radius.mean() * 2 * np.pi * (line[b, 2] - line[a, 2]), radius[1] - radius[0])
        step[a:b] *= min(gap / max(step[a:b].sum(), 1e-9), 1)
    return np.append(0, np.cumsum(step))


def trace(field, axis, sense, winding, heights, mask=None):
    """The winding in each slice: points z y x by row and column, where they are known, which rows came around.

    Columns are lengths along the row, `flatten.lay_flat` puts the rows side by side.
    mask: the surface prediction. Points with no sheet of it around are not known.
    """
    heights = np.asarray(heights, float)
    centre = axis(heights)
    points, count, around = _trace_slices(
        field.values, field.lo, field.h, heights, centre, 1 if sense == "CW" else -1, float(winding), LONGEST
    )
    lines = [line[: max(n, 1)] for line, n in zip(points, count)]
    if mask is not None:
        for z, line in zip(heights, lines):
            in_air = uniform_filter1d(_sheet_near(mask, z, line), WIDE, mode="constant") < FEWEST
            line[in_air, 3] = 1
    lines = [(line, way(line, middle)) for line, middle in zip(lines, centre)]
    along = np.arange(int(max(length[-1] for _, length in lines) / SPACING) + 1) * SPACING
    grid, known = np.full((len(heights), len(along), 3), np.nan), np.zeros((len(heights), len(along)), bool)
    for i, (line, length) in enumerate(lines):
        if count[i] > 2:
            there = along <= length[-1]
            known[i] = there & (np.interp(along, length, line[:, 3]) < 0.5)
            grid[i, there, 0] = heights[i]
            grid[i, there, 1:] = np.stack([np.interp(along[there], length, line[:, k]) for k in (0, 1)], -1)
    return grid, known, around
