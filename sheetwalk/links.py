"""Which crossings of neighbouring rays lie on the same sheet?"""

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from . import kernels


def positions(rays):
    """z, y, x of every crossing."""
    ray = np.repeat(np.arange(len(rays["origin"])), np.diff(rays["offsets"]))
    return rays["origin"][ray] + rays["t"][:, None] * rays["step"][ray], ray


PER_CROSSING = ("t", "level", "score")


def join(parts):
    """Several sets of rays as one; crossings and rays keep their order."""
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "offsets"}
    length = np.concatenate([np.diff(p["offsets"]) for p in parts])
    out["offsets"] = np.append(0, np.cumsum(length)).astype(np.int64)
    return out


def select(rays, keep):
    """The rays marked in `keep`, and the numbers their crossings had."""
    length = np.diff(rays["offsets"])
    crossing = np.flatnonzero(np.repeat(keep, length))
    out = {k: v[crossing] if k in PER_CROSSING else v[keep] for k, v in rays.items() if k != "offsets"}
    out["offsets"] = np.append(0, np.cumsum(length[keep])).astype(np.int64)
    return out, crossing


def _candidates(points, ray, offsets, first_new, reach, nearest):
    """Pairs of rays with crossings close to each other: one before first_new, the other from there on.
    If first_new is None, all pairs."""
    tree = cKDTree(points)
    pairs = []
    new = np.arange(first_new or 0, len(offsets) - 1)
    ends = offsets[new], offsets[new + 1] - 1
    for at in (ends[0], (ends[0] + ends[1]) // 2, ends[1]):
        distance, near = tree.query(points[at], k=nearest, distance_upper_bound=reach, workers=-1)
        found = np.isfinite(distance)
        if first_new is not None:
            found[found] = ray[near[found]] < first_new
        a, b = np.repeat(new, found.sum(1)), ray[near[found]]
        pairs.append(np.minimum(a, b) * len(offsets) + np.maximum(a, b))
    pairs = np.unique(np.concatenate(pairs))
    a, b = pairs // len(offsets), pairs % len(offsets)
    return a[a != b], b[a != b]


@nb.njit(cache=True)
def _agreeing(match, start, a, offsets, level, points, reach):
    """Keep matches whose pair of rays mostly agrees on one difference of levels."""
    i_out = np.empty(len(match), np.int64)
    j_out = np.empty(len(match), np.int64)
    votes = np.empty(len(match), np.uint8)
    n = 0
    for q in range(len(a)):
        lo, hi = start[q], start[q + 1]
        total = 0
        for e in range(lo, hi):
            total += match[e] >= 0
        for e in range(lo, hi):
            if match[e] < 0:
                continue
            i, j = offsets[a[q]] + e - lo, match[e]
            same = 0
            for f in range(lo, hi):
                if match[f] >= 0:
                    same += level[match[f]] - level[offsets[a[q]] + f - lo] == level[j] - level[i]
            if 2 * same > total and ((points[i] - points[j]) ** 2).sum() < reach**2:
                i_out[n], j_out[n], votes[n] = i, j, min(same, 255)
                n += 1
    return i_out[:n], j_out[:n], votes[:n]


def sheet_links(view, rays, settings, first_new=None):
    """Pairs i, j of crossings on one sheet, and how many sheets the two rays agree on.

    With `first_new` only those between a ray before it and one from there on.
    """
    if len(rays["origin"]) <= max(first_new or 0, 1) or first_new == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.uint8)
    s, offsets = settings, rays["offsets"]
    points, ray = positions(rays)
    a, b = _candidates(points, ray, offsets, first_new, s.link_reach, s.link_nearest)
    start = np.append(0, np.cumsum(np.diff(offsets)[a]))
    match = kernels.match_sheets(
        *view,
        rays["origin"].astype(float),
        rays["step"].astype(float),
        rays["t"].astype(float),
        offsets,
        a,
        b,
        start,
        s.link_stride,
        s.link_snap,
        s.link_patience,
        s.link_steps,
        s.link_tolerance,
    )
    return _agreeing(match, start, a, offsets, rays["level"].astype(np.int64), points, s.link_reach)
