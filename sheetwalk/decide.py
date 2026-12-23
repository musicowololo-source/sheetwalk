"""From measurements along each ray to winding numbers."""

import numpy as np
from scipy.ndimage import gaussian_filter

from .kernels import MERGED, MORE, ONE, TWO

# Links on which the sideways walk is unanimous are single windings, whatever the scroll.
# Where verified patches of PHerc. Paris 4 give the exact answer, the median density of such
# links is 5 % above the median of all single windings.
SURE_AGREEMENT, SURE_STEPS, SURE_BIAS, SURE_LINKS = 0.98, 100, 1.05, 300
UNIT_CELL, UNIT_PRIOR = 512, 20  # voxels, and links that the median of the whole slab counts for


def measure(turns, votes, count):
    """Per ray and sheet, for the link to the next sheet: density, votes, and whether it exists."""
    link = np.arange(turns.shape[1] - 1)[None] + 1 < count[:, None]
    v = votes[:, :-1].astype(np.float32)
    walked = v[..., ONE] + v[..., TWO] + v[..., MORE] + v[..., MERGED]
    return dict(
        link=link,
        density=np.where(link, np.diff(turns, axis=1), 0),
        walked=walked,
        agreement=(v[..., ONE] + 0.5) / (walked + 1),
        double=(v[..., TWO] / (walked + 1) > 0.5) & (v[..., TWO] > 2 * v[..., MORE]),
    )


def winding_unit(m, points, fallback):
    """The density integral over one winding, for every link, and how many links it rests on.

    It is not the same everywhere: where the papyrus is thick or its layers come apart, the
    density counts up to 1.7 where the scroll has one winding. So it is measured near each
    link, on the links that are surely one winding.

    points: y, x of every link, fallback: the unit where there is nothing to measure
    """
    sure = m["link"] & (m["agreement"] > SURE_AGREEMENT) & (m["walked"] > SURE_STEPS)
    count = int(sure.sum())
    unit = np.full(sure.shape, float(fallback))
    if count < SURE_LINKS:
        return unit, fallback, count
    middle = float(np.median(m["density"][sure]))
    cell = np.floor(points / UNIT_CELL).astype(int)
    first = cell[sure].min(0)
    shape = tuple(cell[sure].max(0) - first + 1)
    place = np.ravel_multi_index((cell[sure] - first).T, shape)
    order = np.argsort(place, kind="stable")
    place, value = place[order], m["density"][sure][order]
    edge = np.flatnonzero(np.diff(place, prepend=-1))
    total, weight = np.zeros(shape), np.zeros(shape)
    for lo, hi in zip(edge, np.append(edge[1:], len(place))):
        w = min(hi - lo, SURE_LINKS)
        weight.flat[place[lo]], total.flat[place[lo]] = w, w * np.median(value[lo:hi])
    # neighbouring cells help each other, and the slab as a whole where all of them are poor
    total, weight = (gaussian_filter(a, 0.8, mode="constant") for a in (total, weight))
    grid = (total + UNIT_PRIOR * middle) / (weight + UNIT_PRIOR) / SURE_BIAS
    inside = ((cell >= first) & (cell < np.add(first, shape))).all(-1)
    unit[...] = middle / SURE_BIAS
    unit[inside] = grid[tuple((cell[inside] - first).T)]
    return unit, middle / SURE_BIAS, count


def link_steps(m, unit, settings):
    """Windings between each sheet and the next one: 1, 2, or 0 where the chain must stop.

    The second result is the score of the link: about 1 when density and walk both say one
    winding, larger the more they doubt it.
    """
    s, x = settings, m["density"] / unit
    score = x + s.doubt * (1 - m["agreement"])
    enough = m["link"] & (m["walked"] >= s.min_walked)
    one = enough & (score < s.max_score) & (x > s.min_density)
    two = enough & ~one & (x > 1.6) & (x < 2.5) & m["double"]
    return one.astype(np.int16) + 2 * two, score


def chains(sheets, count, steps, score, density):
    """Cut every ray where a link is refused. Returns one entry per piece.

    seed: index of the ray, offsets: ragged offsets, t and level: the crossings,
    score: per crossing the score of its link to the one before, 0 for the first of a piece
    density: per crossing the windings the density counts since the one before it on the ray,
    whether the link was accepted or not, 0 for the first of a ray
    """
    valid = np.arange(sheets.shape[1])[None] < count[:, None]
    ray, i = np.nonzero(valid)
    joined = np.zeros(len(ray), bool)  # is this sheet linked to the one before it?
    follows = i > 0
    joined[follows] = steps[ray[follows], i[follows] - 1] > 0
    start = np.flatnonzero(~joined)
    length = np.diff(np.append(start, len(ray)))
    rise = np.zeros(len(ray), np.int64)
    rise[joined] = steps[ray[joined], i[joined] - 1]
    level = np.cumsum(rise)
    level -= np.repeat(level[start], length)
    links, gap = np.zeros(len(ray), np.float32), np.zeros(len(ray), np.float32)
    links[joined] = score[ray[joined], i[joined] - 1]
    gap[follows] = density[ray[follows], i[follows] - 1]
    return dict(
        seed=ray[start],
        offsets=np.append(0, np.cumsum(length)).astype(np.int64),
        t=sheets[ray, i].astype(np.float32),
        level=level.astype(np.int16),
        score=links,
        density=gap,
    )


def misread(rays, axis_at):
    """Rays whose radius falls by more than half their length.

    The fitter takes them for inward rays and turns them round, whatever we know better.
    """
    first, last = rays["t"][rays["offsets"][:-1]], rays["t"][rays["offsets"][1:] - 1]

    def radius(t):
        p = rays["origin"] + t[:, None] * rays["step"]
        return np.linalg.norm(p[:, 1:] - axis_at(p[:, 0]), axis=1)

    return radius(last) - radius(first) < -0.5 * (last - first)
