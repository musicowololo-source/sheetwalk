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


def test_the_way_around_the_scroll_is_found():
    turn = np.linspace(0, 2 * np.pi * 1.02, 115)[1:]
    radius = 300 + 3 * turn  # so the end lies 19 voxels above the beginning
    line = np.stack([radius * np.sin(turn), radius * np.cos(turn)], -1) + 3000
    points = np.concatenate([np.full((60, 114, 1), 1000.0), np.broadcast_to(line, (60, 114, 2))], -1)
    points[..., 0] += np.arange(60)[:, None] * STEP
    way = np.array([np.cos(0.05), np.sin(0.05)])
    flat = np.stack([np.broadcast_to(radius * turn, (60, 114)), points[..., 0]], -1) @ np.array(
        [way, [-way[1], way[0]]]
    )
    found = rigid.around(flat.reshape(-1, 2), points.reshape(-1, 3), np.array([1.0, 0.0]), STEP)
    assert found @ way / np.linalg.norm(found) > np.cos(0.005)
    assert np.linalg.norm(found) == pytest.approx(2 * np.pi * 310, rel=0.03)
    less = flat[:, :90].reshape(-1, 2), points[:, :90].reshape(-1, 3)  # without its end
    assert rigid.around(*less, np.array([1.0, 0.0]), STEP) is None


def test_no_square_reaches_over_a_tear():
    points = leaning()
    points[:, 75:, 1:] += 300  # two parts side by side on the grid, but not in the scroll
    flat, _ = rigid.lay_flat(points, STEP)
    assert all(np.nanmax(np.linalg.norm(np.diff(flat, axis=k), axis=-1)) < 2 * STEP for k in (0, 1))
    assert area(flat) == pytest.approx(area(leaning()), rel=0.04)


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


@pytest.mark.parametrize("gap", [6, 40])
def test_loose_pieces_go_to_where_they_belong(gap):
    rows, columns, radius = 160, 340, 1000.0
    row, column = np.mgrid[:rows, :columns]
    turn = column * STEP / (2 * np.pi * radius)
    radius = radius + 20 * turn
    paper = np.stack(
        [row * STEP, 3000 + radius * np.sin(2 * np.pi * turn), 3000 + radius * np.cos(2 * np.pi * turn)], -1
    )
    paper[:60, 96:102] = paper[60 : 60 + gap, 102:] = np.nan
    paper[:4] = np.nan
    paper[5:12, 98:100] = paper[80:87, 98:100]  # a crumb of another place
    traced = np.full((rows, columns + 300, 3), np.nan)
    traced[:, :columns] = paper
    traced[:60, columns + 60 :] = paper[:60, 100:]  # one piece has gone on by 300 columns, or nearly a turn
    traced[:60, 102:columns] = np.nan
    ways = lambda points: np.arctan2(points[..., 1] - 3000, points[..., 2] - 3000) / (2 * np.pi) % 1
    flat, _ = rigid.lay_flat(traced, STEP, None, ways(traced))
    there = np.isfinite(flat[..., 0])
    assert there.sum() == pytest.approx(np.isfinite(paper[..., 0]).sum(), rel=0.03)
    off = (
        np.indices(there.shape).transpose(1, 2, 0)[there]
        - np.stack([flat[..., 0] / STEP, ways(flat) * (2 * np.pi * 1010) / STEP], -1)[there]
    )
    assert np.abs(off - np.median(off, 0)).max() < 4
    away, _ = rigid.lay_flat(traced, STEP)
    assert away.shape[1] > flat.shape[1] + 200
    back, _ = rigid.lay_flat(away, STEP, None, ways(away), laid=True)
    assert np.abs(np.subtract(back.shape, flat.shape)).max() < 3
    assert np.isfinite(back[..., 0]).sum() == pytest.approx(there.sum(), rel=0.02)


def test_a_piece_that_leads_away_from_the_axis_sends_the_others_nowhere():
    """The largest piece has nearly the same turn all along, so it does not tell how long the way around is."""
    traced = np.full((160, 260, 3), np.nan)
    row, column = np.mgrid[:160, :60] * STEP
    traced[:, :60] = np.stack([row, 3400 + column, 3000 + 0.02 * column], -1)
    row, turn = np.mgrid[:120, :30] * STEP
    turn = 3.5 + turn / 1000
    traced[20:140, 200:230] = np.stack([row + 20 * STEP, 3000 + 1000 * np.sin(turn), 3000 + 1000 * np.cos(turn)], -1)
    ways = np.arctan2(traced[..., 1] - 3000, traced[..., 2] - 3000) / (2 * np.pi) % 1
    flat, _ = rigid.lay_flat(traced, STEP, None, ways)
    there = np.isfinite(flat[..., 0])
    assert there.sum() == pytest.approx(np.isfinite(traced[..., 0]).sum(), rel=0.05)
    assert flat.shape[0] < 170 and flat.shape[1] < 500
