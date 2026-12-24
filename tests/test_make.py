"""From volumes on disk to the inputs of a fit, on scrolls whose windings are known."""

import json

import numpy as np
import pytest
import tifffile

from sheetwalk import cli, generate, numbering, store, volumes


def crossings(root):
    rays = store.read(root)
    ray = np.repeat(np.arange(len(rays["origin"])), np.diff(rays["offsets"]))
    return rays, ray, rays["origin"][ray] + rays["t"][:, None] * rays["step"][ray]


@pytest.fixture(scope="module", params=["paper", "mirrored"])
def made(request, tmp_path_factory):
    scroll, out = request.getfixturevalue(request.param), tmp_path_factory.mktemp("out")
    cli.main(["make", str(scroll.folder / "paper.json"), str(out)])
    return scroll, out


def test_every_crossing_lies_on_the_sheet_it_is_numbered_for(made):
    scroll, out = made
    rays, ray, points = crossings(out / "winding_inference")
    true = scroll.winding(points)
    assert len(rays["origin"]) > 100
    assert np.abs(true - np.round(true)).max() < 0.2
    assert (rays["winding"] == np.round(true)).mean() > 0.999


def test_levels_count_from_the_seed_of_each_ray(made):
    scroll, out = made
    rays, ray, points = crossings(out / "winding_inference")
    first = rays["offsets"][:-1]
    steps = np.diff(rays["level"])[np.diff(ray) == 0]
    assert (steps > 0).all()
    zero = rays["level"] == 0
    assert (np.bincount(ray[zero], minlength=len(first)) == 1).all()
    rise = rays["winding"] - rays["winding"][first][ray]
    turned = np.round(scroll.winding(points) - scroll.winding(points)[first][ray])
    assert (rise == turned).mean() > 0.999


def test_the_sense_and_the_number_of_windings_are_found(made):
    scroll, out = made
    facts = json.loads((out / "spiral-inputs.json").read_text())
    assert facts["scroll"]["spiral_outward_sense"] == scroll.sense
    assert facts["scroll"]["num_windings"] == scroll.windings
    assert facts["winding_inference"] == "winding_inference"
    assert not list(out.glob("winding_inference/*/work.npz"))


def test_rows_of_points_are_numbered_like_the_windings_they_cross(made):
    scroll, out = made
    rows = json.loads((out / "relative_windings.json").read_text())["collections"].values()
    assert len(rows) > 30
    assert len({key for row in rows for key in row["points"]}) == sum(len(row["points"]) for row in rows)
    for row in rows:
        points = np.array([p["p"][::-1] for p in row["points"].values()])
        number = np.array([p["wind_a"] for p in row["points"].values()])
        away = np.hypot(points[:, 1] - scroll.centre[0], points[:, 2] - scroll.centre[1]) / scroll.spacing
        assert len(number) >= 8
        assert (number - number[0] == np.round(away - away[0])).all()


def test_the_shell_runs_along_the_outermost_winding(made):
    scroll, out = made
    points = np.stack([tifffile.imread(out / "outer_shell" / f"{k}.tif") for k in "zyx"], -1)
    assert (points > 0).all()
    assert np.allclose(points[:, 0], points[:, -1], atol=1e-3)
    y, x = points[..., 1] - scroll.centre[0], points[..., 2] - scroll.centre[1]
    # the winding of the shell is a step ahead where the angle starts again
    turn = np.arctan2(y, x if scroll.sense == "CW" else -x) % (2 * np.pi) / (2 * np.pi)
    inner = (turn > 0.1) & (turn < 0.9)
    assert np.abs(scroll.winding(points)[inner] - scroll.windings).max() < 0.35


def test_a_stopped_run_goes_on_and_gives_the_same(paper, tmp_path):
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    cli.main(["make", str(paper.folder / "paper.json"), str(whole), "--keep"])
    cli.main(["make", str(paper.folder / "paper.json"), str(parts), "--keep"])
    last = parts / "winding_inference" / "shard_00192"
    for file in last.iterdir():
        file.unlink()
    cli.main(["make", str(paper.folder / "paper.json"), str(parts)])
    a, b = (json.loads((p / "winding_inference" / "manifest.json").read_text()) for p in (whole, parts))
    assert a["shards"] == b["shards"]


def test_finished_trials_are_not_counted_again(paper, tmp_path, monkeypatch):
    call = ["make", str(paper.folder / "paper.json"), str(tmp_path), "--keep"]
    cli.main(call)
    first, solve, asked = store.read(tmp_path / "winding_inference"), numbering.solve_all, []
    for file in tmp_path.glob("winding_inference/*/count_[34].npz"):
        file.unlink()
    monkeypatch.setattr(
        numbering, "solve_all", lambda f, way, *a, **k: asked.append(way.trial) or solve(f, way, *a, **k)
    )
    cli.main(call)
    assert asked == [3, 4]
    again = store.read(tmp_path / "winding_inference")
    assert all((first[k] == again[k]).all() for k in ("winding", "firmness", "recounts", "level", "t"))
    # another range is another question
    cli.main([*call, "--z", "0", "150"])
    assert asked[2:] == [0, 1, 2, 3, 4]


def test_the_first_winding_is_the_innermost_that_is_found_anywhere(paper, tmp_path, monkeypatch):
    call = ["make", str(paper.folder / "paper.json"), str(tmp_path), "--keep"]
    cli.main(call)
    right, at_axis = store.read(tmp_path / "winding_inference")["winding"], numbering._number_at_axis
    # as if five windings of the core were missed at most heights
    monkeypatch.setattr(numbering, "_number_at_axis", lambda *a: at_axis(*a) + 5)
    cli.main(call)
    again = store.read(tmp_path / "winding_inference")["winding"]
    known = right != numbering.NONE
    assert right[known].min() == paper.first
    assert (right[known] - again[known] == paper.first - 1).all()


def test_a_wide_scroll_is_worked_through_in_tiles(paper, tmp_path):
    scroll = volumes.Scroll(**json.loads((paper.folder / "paper.json").read_text()))
    generate.generate(scroll, tmp_path / "rays", split=2)
    rays, ray, points = crossings(tmp_path / "rays")
    true = paper.winding(points)
    assert len(rays["origin"]) > 100
    assert (rays["winding"] == np.round(true)).mean() > 0.999
