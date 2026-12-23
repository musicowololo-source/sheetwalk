"""Lay a winding flat: put the rows of its grid side by side as they were on the unrolled sheet.

Every row was measured from the half plane where windings begin. The sheet crosses that plane at
any angle, and a crushed sheet takes a longer way in one slice than in the next. So neighbouring
rows are out of step, by up to hundreds of voxels, and letters would be torn. Papyrus hardly
stretches, therefore the right places are those that keep lengths along the rows and have the
rows run side by side.

A tall scroll is laid flat in parts, one after the other. Each is laid on its own and then joined
to the one before.
"""

import numba as nb
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .contour import SPACING

BESIDE = 14.0  # voxels between a point and the next row at most, for the two to be neighbours
FIRST_BESIDE = 60  # columns in which the first neighbour is looked for
NODES = 4  # columns between the unknowns
STRETCH, SHEAR, ROUNDS = 1.5, 3.0, 3  # voxels of misfit that halve a weight: along a row, between rows; rounds
BRIDGE = 4  # rows without points that their neighbours can stand in for
APART, STEEP = (
    60.0,
    0.25,
)  # voxels between places at which two parts are compared, and by how much per voxel they may part
FADE = 36  # rows after which a part lies as if there were none before it


@nb.njit(parallel=True, nogil=True)
def _beside(points, known):
    """The nearest point of the next row for each point: its column, -1 where there is none, and
    how far along the sheet the place straight across lies beyond it."""
    rows, columns = points.shape[:2]
    column, beyond = np.full((rows - 1, columns), -1, np.int64), np.zeros((rows - 1, columns))
    for i in nb.prange(rows - 1):
        at, lost = -1, True
        for k in range(columns):
            if not known[i, k]:
                continue
            if lost:
                first, last = min(at + 1, k) - FIRST_BESIDE, max(at + 1, k) + FIRST_BESIDE
            else:
                first, last = at - 3, at + 5
            best, y, x = np.inf, points[i, k, 1], points[i, k, 2]
            for q in range(max(0, first), min(columns, last + 1)):
                square = (y - points[i + 1, q, 1]) ** 2 + (x - points[i + 1, q, 2]) ** 2
                if known[i + 1, q] and square < best:
                    best, at = square, q
            lost = best > (2 * BESIDE) ** 2
            if best > BESIDE**2 or min(k, at) == 0 or max(k, at) == columns - 1:
                continue
            if not (known[i, k - 1] and known[i, k + 1] and known[i + 1, at - 1] and known[i + 1, at + 1]):
                continue
            ay, ax = points[i, k + 1, 1] - points[i, k - 1, 1], points[i, k + 1, 2] - points[i, k - 1, 2]
            by, bx = (
                points[i + 1, at + 1, 1] - points[i + 1, at - 1, 1],
                points[i + 1, at + 1, 2] - points[i + 1, at - 1, 2],
            )
            a, b = max(np.hypot(ay, ax), 1e-9), max(np.hypot(by, bx), 1e-9)
            if ay * by + ax * bx < 0.3 * a * b:  # the two rows run in different directions
                continue
            ty, tx = ay / a + by / b, ax / a + bx / b
            way = ((y - points[i + 1, at, 1]) * ty + (x - points[i + 1, at, 2]) * tx) / np.hypot(ty, tx)
            if abs(way) < 2 * SPACING:
                column[i, k], beyond[i, k] = at, way
    return column, beyond


def places(points, known):
    """Place of each point along the flat sheet, in voxels.

    It should grow by one per voxel along a row, and not at all straight across to the next
    row. A crushed sheet does not take the same way in every slice, so both cannot hold
    everywhere: this is a least squares problem, with less weight on what does not fit.
    """
    rows, columns = known.shape
    a, b = np.nonzero(known[:, 1:] & known[:, :-1])
    step = np.full((rows, columns), SPACING)
    step[a, b + 1] = np.linalg.norm(points[a, b + 1, 1:] - points[a, b, 1:], axis=-1)
    place = np.cumsum(step, 1)
    column, beyond = _beside(points, known)
    i, k = np.nonzero(column >= 0)
    q, beyond = column[i, k], beyond[i, k]
    # whole rows first
    gap, edge = place[i, k] - beyond - place[i + 1, q], np.searchsorted(i, np.arange(rows))
    shift = [np.median(gap[m:n]) if n - m > 20 else 0.0 for m, n in zip(edge[:-1], edge[1:])]
    place += np.append(0, np.cumsum(shift))[:, None]

    # then corrections: unknown at every NODES-th column and linear in between
    before, share = np.arange(columns) // NODES, np.arange(columns) / NODES % 1
    nodes = before[-1] + 2

    def at(row, col):
        first = row * nodes + before[col]
        value, index = np.stack([1 - share[col], share[col]], 1), np.stack([first, first + 1], 1)
        return sparse.csr_matrix((value.ravel(), index.ravel(), 2 * np.arange(len(row) + 1)), (len(row), rows * nodes))

    along, across = at(a, b + 1) - at(a, b), at(i + 1, q) - at(i, k)
    want = place[i, k] - beyond - place[i + 1, q]
    weigh = lambda misfit, half: 1 / (1 + (misfit / half) ** 2)
    weights = np.ones(len(a)), weigh(want, 4 * SHEAR)
    for _ in range(ROUNDS):
        parts = (m.T @ m.multiply(w[:, None]) for m, w in zip((along, across), weights))
        system = sum(parts, 1e-6 * sparse.eye(rows * nodes)).tocsc()
        solver = splu(system, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0, options={"SymmetricMode": True})
        x = solver.solve(across.T @ (weights[1] * want))
        weights = weigh(along @ x, STRETCH), weigh(across @ x - want, SHEAR)
    x = x.reshape(rows, nodes)
    return place + x[:, before] * (1 - share) + x[:, before + 1] * share


def joined(place, known, laid):
    """The places, moved so that the first rows go on from `laid`, their places in the part before.

    Two parts never agree everywhere: a detour of some rows tears one of them and not the other. The
    first rows follow the part before, then the difference fades away. Kept, such tears would add
    up from part to part, until much of the papyrus lay on top of the rest.
    """
    rows, width = len(laid), min(place.shape[1], laid.shape[1])
    both = known[:rows, :width] & np.isfinite(laid[:, :width])
    if not both.any():
        return place
    here = place[:rows, :width][both]
    gap, box = laid[:, :width][both] - here, np.floor(here / APART)
    at = np.unique(box)
    more = np.array([np.median(gap[box == b]) for b in at])
    away = STEEP * APART * np.abs(at[:, None] - at)
    more = ((more + away).min(1) + (more - away).max(1)) / 2
    fade = np.clip(1 - np.arange(1 - rows, len(place) - rows + 1) / FADE, 0, 1)[:, None]
    common = np.median(gap)
    return place + common + fade * (np.interp(place, (at + 0.5) * APART, more) - common)


def lay_flat(points, known, laid=None):
    """The surface with its rows side by side, as they were on the flat sheet.

    Returns its points, which of them are known, the number of the first column (they count
    from the same place as in `laid`), and the places of the points given.
    """
    place = places(points, known)
    if laid is not None:
        place = joined(place, known, laid)
    inside = [np.flatnonzero(row) for row in known]
    inside = [k if len(k) > 2 else None for k in inside]
    ends = np.array([(place[i, k[0]], place[i, k[-1]]) for i, k in enumerate(inside) if k is not None])
    first = int(np.floor(ends[:, 0].min() / SPACING))
    at = np.arange(first, int(ends[:, 1].max() / SPACING) + 2) * SPACING
    flat, there = np.full((len(points), len(at), 3), np.nan), np.zeros((len(points), len(at)), bool)
    for i, k in enumerate(inside):
        if k is not None:
            way = np.maximum.accumulate(place[i, k] + 1e-6 * np.arange(len(k)))
            # beyond the ends of a row its last points are repeated, those are not `known`
            flat[i] = np.stack([np.interp(at, way, points[i, k, d]) for d in range(3)], -1)
            there[i] = (at >= way[0]) & (at <= way[-1]) & (np.interp(at, place[i], known[i].astype(float)) > 0.5)
    return _bridged(flat, there), there, first, np.where(known, place, np.nan)


def _bridged(flat, there):
    """Rows without points get those between their neighbours."""
    full = np.flatnonzero(np.isfinite(flat[:, 0, 0]))
    for i in np.setdiff1d(np.arange(len(flat)), full):
        k = np.searchsorted(full, i)
        a, b = full[max(k - 1, 0)], full[min(k, len(full) - 1)]
        share = (i - a) / (b - a) if b > a else 0.0
        flat[i] = (1 - share) * flat[a] + share * flat[b]
        there[i] = there[a] & there[b] & (b - a <= BRIDGE)
    return flat
