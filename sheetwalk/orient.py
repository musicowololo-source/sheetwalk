"""Point every ray away from the scroll's axis, so that winding numbers grow outward."""

import numpy as np

CELL = 64  # one seed per brick
CLEAR = 0.5  # cosine between normal and radius above which the radius alone decides


def reach_back(seeds, directions, axis_at, reach):
    """How far each ray may go inward: behind the axis the windings would grow again."""
    radial = seeds[:, 1:] - axis_at(seeds[:, 0])
    along = (radial * directions[:, 1:]).sum(1)
    away = np.linalg.norm(radial, axis=1)
    # far from the axis, a ray that is not radial says nothing about the side it is on
    sure = (along > CLEAR * away) | ((along > 0) & (away < reach))
    nearest = along / np.maximum((directions[:, 1:] ** 2).sum(1), 1e-6)
    return np.where(sure, np.minimum(nearest, reach), reach)


def outward(seeds, normals, axis_at, rounds=30):
    """+1 or -1 per seed: the sign that turns its normal outward.

    Where a sheet runs nearly along the radius (folds, crushed scrolls) the radius says
    little. There the neighbours along the sheet decide, starting from the clear ones.
    """
    if not len(seeds):
        return np.ones(0)
    radial = seeds[:, 1:] - axis_at(seeds[:, 0])
    cosine = (radial * normals[:, 1:]).sum(1) / np.maximum(np.linalg.norm(radial, axis=1), 1e-6)
    sign = np.where(cosine >= 0, 1.0, -1.0)
    weak = np.flatnonzero(np.abs(cosine) < CLEAR)
    if not len(weak):
        return sign
    cell = seeds // CELL
    cell -= cell.min(0)
    grid = np.full(cell.max(0) + 3, -1)
    grid[tuple((cell + 1).T)] = np.arange(len(seeds))
    steps = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if a or b or c])
    near = grid[tuple(np.moveaxis(cell[weak][:, None] + 1 + steps[None], 2, 0))]
    offset = (seeds[near] - seeds[weak][:, None]).astype(float)
    offset /= np.maximum(np.linalg.norm(offset, axis=2), 1e-6)[..., None]
    across = np.abs((offset * normals[weak][:, None]).sum(2))
    parallel = (normals[near] * normals[weak][:, None]).sum(2)
    weight = np.where(near >= 0, parallel * np.abs(parallel) * (1 - across**2) ** 2, 0)
    own = cosine[weak] / CLEAR
    for _ in range(rounds):
        pull = own + (weight * sign[near]).sum(1)
        new = np.where(pull >= 0, 1.0, -1.0)
        if (new == sign[weak]).all():
            break
        sign[weak] = new
    return sign
