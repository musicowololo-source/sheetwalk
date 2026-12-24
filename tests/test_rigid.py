"""A traced sheet laid flat as a whole: it keeps the lengths and the angles it has in the scroll."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from sheetwalk import rigid

STEP = 18.0


def leaning(rows=60, columns=150, lean=(0.5, 0.2)):
    """A bent sheet that leans over, cut by slices: one row for each of them, with its points STEP apart."""
    angle = 0.9 * np.sin(np.arange(columns) * STEP / 400)
    curve = np.cumsum(np.stack([np.cos(angle), np.sin(angle)], -1), 0) * STEP
    points = np.zeros((rows, columns, 3))
    points[..., 0] = np.arange(rows)[:, None] * STEP + 1000
    points[..., 1:] = curve + np.arange(rows)[:, None, None] * STEP * np.array(lean) + 3000
    return points


def cells(points):
    """The two sides of every square of the grid, in steps."""
    return (np.diff(points, axis=k)[: len(points) - 1, : points.shape[1] - 1] / STEP for k in (0, 1))


def off(points):
    """By how much the squares of a grid are off: both sides in steps, and the cosine of the angle."""
    up, along = cells(points)
    size = [np.linalg.norm(way, axis=-1) for way in (up, along)]
    return np.stack([np.abs(size[0] - 1), np.abs(size[1] - 1), np.abs((up * along).sum(-1) / np.prod(size, 0))])


def area(points):
    return np.nansum(np.linalg.norm(np.cross(*cells(points)), axis=-1))


def test_a_sheet_that_leans_over_is_not_sheared():
    points = leaning()
    assert np.percentile(off(points), 95) > 0.4
    flat, more = rigid.lay_flat(points, STEP, points[..., ::-1])
    assert np.nanpercentile(off(flat), 95) < 0.02
    assert area(flat) == pytest.approx(area(points), rel=0.03)
    assert np.nanmax(np.abs(more[..., ::-1] - flat)) < 1e-6  # whatever is known about its points goes with them


def test_the_sheet_stands_upright_and_is_not_turned_over():
    points = leaning()
    flat, _ = rigid.lay_flat(points, STEP)
    up, along = cells(flat)
    assert np.nanmean(up[..., 0]) > 0.8 and abs(np.nanmean(along[..., 0])) < 0.02
    before, after = (np.nanmean(np.cross(*cells(p)), (0, 1)) for p in (points, flat))
    assert before @ after > 0.9 * np.linalg.norm(before) * np.linalg.norm(after)


def test_torn_rows_are_sewn_together():
    points, torn = leaning(), np.full((60, 170, 3), np.nan)
    for row, line in enumerate(points):
        torn[row, 9 * (row // 20) :][:150] = line
    flat, _ = rigid.lay_flat(torn, STEP)
    assert np.nanpercentile(off(flat), 95) < 0.03
    assert area(flat) == pytest.approx(area(points), rel=0.03)


def test_a_hole_stays_a_hole():
    points = leaning()
    points[20:31, 60:81] = np.nan
    flat, _ = rigid.lay_flat(points, STEP)
    assert np.nanpercentile(off(flat), 95) < 0.02
    assert area(flat) == pytest.approx(area(points), rel=0.04)
    known, found = (p[np.isfinite(p[..., 0])] for p in (points, flat))
    away = np.sqrt(((found[::7, None] - known) ** 2).sum(-1).min(1))
    assert away.max() < 1.1 * STEP


def test_slim_triangles_at_the_rim_throw_no_point_off_the_sheet():
    points = leaning()
    points[0, 5::7] = points[1, 5::7] - [0.01, 0, 0]
    flat, _ = rigid.lay_flat(points, STEP)
    away, _ = cKDTree(points.reshape(-1, 3)).query(flat[np.isfinite(flat[..., 0])])
    assert away.max() < 1.1 * STEP


def test_a_flat_sheet_stays_as_it_is():
    points = np.zeros((40, 50, 3)) + 500
    points[..., 0] += np.arange(40)[:, None] * STEP
    points[..., 1] += np.arange(50) * STEP
    flat, _ = rigid.lay_flat(points, STEP)
    assert flat.shape == points.shape and np.abs(flat - points).max() < 1e-3
    nothing = np.full((5, 5, 3), np.nan)
    assert np.isnan(rigid.lay_flat(nothing, STEP)[0]).all()
