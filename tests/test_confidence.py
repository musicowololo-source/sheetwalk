"""How sure a winding number is: the recounts, and what becomes of them on the unrolled windings."""

import shutil

import numpy as np
import pytest
import tifffile

from sheetwalk import cli, confidence, numbering, rows, store, unroll, volumes
from sheetwalk.inputs import RAYS


@pytest.fixture(scope="module")
def counted(paper, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    cli.main(["make", str(paper.folder / "paper.json"), str(out)])
    return paper, out


def sheet(scroll, number, step=18):
    """A grid of points on one sheet of the scroll, and the ways across it."""
    turn = np.linspace(0.02, 0.98, int(2 * np.pi * number * scroll.spacing / step))
    z, turn = np.meshgrid(np.arange(0, 256, step), turn, indexing="ij")
    out = np.stack([np.sin(2 * np.pi * turn), np.cos(2 * np.pi * turn)], -1)
    points = np.concatenate([z[..., None], scroll.centre + scroll.spacing * (number + turn)[..., None] * out], -1)
    return points, np.concatenate([np.zeros((*z.shape, 1)), out], -1)


def test_chance_changes_weights_but_not_their_mean():
    assert (numbering.chance(0, "a", 5) == 1).all()
    first, again, other = (numbering.chance(*what, 100_000) for what in ((1, "a"), (1, "a"), (2, "a")))
    assert (first == again).all() and abs(np.corrcoef(first, other)[0, 1]) < 0.02
    assert first.min() > 0 and abs(first.mean() - 1) < 0.02


def test_a_crossing_is_firm_if_it_moves_with_those_around_it(tmp_path):
    rng, count = np.random.default_rng(0), 4000
    along = rng.uniform(0, 1000, count)
    points = np.column_stack([along, rng.uniform(0, 5, (count, 2))])
    rays = dict(origin=points, step=np.zeros((count, 3)), offsets=np.arange(count + 1), t=np.zeros(count))
    np.savez(tmp_path / "work.npz", **rays)
    # in one of two trials all beyond the middle comes out one higher, and what is near the end by chance
    x, loose = rng.integers(0, 50, count), along > 800
    trials = [x + 7], [x + (along > 500) + np.where(loose, rng.integers(0, 9, count), 0)]
    moved = numbering._recounts([x], trials, [np.ones(count, bool)])[0]
    assert (moved[:, 0] == 0).all() and (moved[~loose, 1] == (along > 500)[~loose]).all()
    firm = numbering._firmness(tmp_path, moved)
    assert (firm[(along < 400) | ((along > 600) & (along < 700))] == 100).all()
    assert np.median(firm[np.abs(along - 500) < 5]) == pytest.approx(75, abs=5)
    assert np.median(firm[along > 900]) == pytest.approx(50 + 50 / 9, abs=5)


def test_where_all_is_clear_every_number_is_firm(counted):
    rays = store.read(counted[1] / RAYS)
    assert len(rays["firmness"]) == len(rays["winding"])
    assert (rays["firmness"] == 100).mean() > 0.99
    assert (
        rays["recounts"].shape == (len(rays["winding"]), numbering.RECOUNTS) and (rays["recounts"] == 0).mean() > 0.99
    )


def test_a_row_ends_where_the_recounts_disagree(counted, tmp_path):
    scroll, out = counted
    axis = volumes.Axis.read(out / "umbilicus.json")
    shutil.copytree(out / RAYS, tmp_path / RAYS)
    whole = [number for *_, number in rows.rows(out / RAYS, axis, (0, 256))]
    middle = 10
    for shard in (tmp_path / RAYS).glob("shard_*"):
        winding, moved = (np.load(shard / f"crossing_{name}.npy") for name in ("winding", "recounts"))
        moved[winding > middle, 1] += 1
        np.save(shard / "crossing_recounts.npy", moved)
    parted = [number for *_, number in rows.rows(tmp_path / RAYS, axis, (0, 256))]
    assert sum(number[0] <= middle < number[-1] for number in whole) > 0.9 * len(whole)
    assert len(parted) > 0.5 * len(whole) and all(number[-1] <= middle or number[0] > middle for number in parted)


def test_a_strip_stays_on_its_sheet_and_ends_where_the_recounts_disagree(counted, tmp_path):
    scroll, out = counted
    axis = volumes.Axis.read(out / "umbilicus.json")
    whole = [points for _, points, _ in rows.strips(out / RAYS, axis, (0, 256))]
    assert sum(map(len, whole)) > 100
    for points in whole:
        # one winding further out for every turn that the points run around the axis
        turn = np.unwrap(numbering.angles(points, axis, scroll.sense)) / (2 * np.pi)
        away = np.linalg.norm(points[:, 1:] - scroll.centre, axis=1) / scroll.spacing
        assert np.ptp(away - turn) < 0.3 and (np.diff(turn) > 0).all() and turn[-1] - turn[0] <= rows.LONGEST
    middle = 8
    shutil.copytree(out / RAYS, tmp_path / RAYS)
    for shard in (tmp_path / RAYS).glob("shard_*"):
        winding, moved = (np.load(shard / f"crossing_{name}.npy") for name in ("winding", "recounts"))
        moved[winding > middle, 1] += 1
        np.save(shard / "crossing_recounts.npy", moved)
    parted = [points for _, points, _ in rows.strips(tmp_path / RAYS, axis, (0, 256))]
    crosses = lambda points: len(np.unique(np.round(scroll.winding(points)) > middle)) > 1
    assert any(map(crosses, whole)) and parted and not any(map(crosses, parted))


def test_wrong_numbers_are_seen_on_the_sheet(counted):
    scroll, out = counted
    rays = store.read(out / RAYS)
    ray = np.repeat(np.arange(len(rays["origin"])), np.diff(rays["offsets"]))
    high = (rays["origin"][ray] + rays["t"][:, None] * rays["step"][ray])[:, 0] > 128
    rays["winding"], rays["firmness"] = rays["winding"] + high, np.where(high, 50, 100)
    evidence = confidence.Evidence(rays, volumes.Axis.read(out / "umbilicus.json"), scroll.sense)
    points, across = sheet(scroll, 8)
    seen = evidence(points.reshape(-1, 3), across.reshape(-1, 3), np.full(points[..., 0].size, 8), 18.0)
    firmness, share = confidence.signs(seen.reshape(points.shape).astype(float), 18.0)
    assert seen[:, 0].mean() > 0.3 and firmness[0].min() > 0.9 and share[0].min() > 0.9
    assert firmness[-1].max() < 0.6 and share[-1].max() < 0.1
    sure = confidence.percent(seen.reshape(points.shape).astype(float), 18.0)
    assert sure[0].min() > sure[-1].max() + 30


def test_every_point_of_a_winding_has_a_confidence(counted):
    scroll, out = counted
    cli.main(["unroll", str(scroll.folder / "paper.json"), str(out)])
    for number in range(scroll.first + 1, scroll.windings):
        folder = out / unroll.FOLDER / f"w{number:03d}"
        there, sure = tifffile.imread(folder / "x.tif") > 0, tifffile.imread(folder / "confidence.tif")
        assert sure.dtype == np.uint8 and ((sure > 0) == there).all()
        # also past its end, where a winding runs on the next sheet
        best = 100 / (1 + np.exp(-sum(confidence.FORMULA)))
        assert np.median(sure[there]) == pytest.approx(best, abs=3) and np.quantile(sure[there], 0.02) > best - 15


def test_a_count_without_recounts_has_no_confidence(paper, tmp_path):
    entry = str(paper.folder / "paper.json")
    cli.main(["make", entry, str(tmp_path), "--recounts", "0"])
    cli.main(["unroll", entry, str(tmp_path), "--windings", "5", "6"])
    assert "firmness" not in store.read(tmp_path / RAYS)
    assert {f.name for f in (tmp_path / unroll.FOLDER / "w005").iterdir()} == {"x.tif", "y.tif", "z.tif", "meta.json"}
