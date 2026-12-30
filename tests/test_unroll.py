"""From a counted scroll to unrolled windings and pictures of them."""

import json
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from itertools import count, product

import numpy as np
import pytest
import tifffile
from conftest import write_zarr
from PIL import Image
from scipy.ndimage import map_coordinates

from sheetwalk import cli, contour, field, flatten, layers, patches, reading, rigid, unroll, volumes
from sheetwalk.inputs import read_surface, scan, write_surface
from sheetwalk.kernels import Mask, pack_bricks
from sheetwalk.numbering import NONE

STEP = unroll.EVERY * contour.SPACING


@pytest.fixture(scope="module", params=["paper", "mirrored"])
def unrolled(request, tmp_path_factory):
    scroll, out = request.getfixturevalue(request.param), tmp_path_factory.mktemp("out")
    cli.main(["make", str(scroll.folder / "paper.json"), str(out)])
    (left := out / "windings" / "w999").mkdir(parents=True)  # by an earlier count
    cli.main(["unroll", str(scroll.folder / "paper.json"), str(out)])
    assert not left.exists()
    return scroll, out


def surfaces(out):
    return {int(f.name[1:]): read_surface(f)[0] for f in sorted((out / "windings").iterdir())}


def test_the_field_has_the_number_of_every_place(unrolled):
    scroll, out = unrolled
    f = field.read(out, (60, 200))
    grid = np.stack(np.meshgrid(*(np.arange(n) for n in f.values.shape), indexing="ij"), -1) * f.h + f.lo
    true = np.hypot(grid[..., 1] - scroll.centre[0], grid[..., 2] - scroll.centre[1]) / scroll.spacing
    inside = (true > scroll.first + 1) & (true < scroll.windings)
    assert np.abs(f.values - true)[inside].max() < 0.25


def test_every_point_lies_on_the_sheet_of_its_winding(unrolled):
    scroll, out = unrolled
    found = surfaces(out)
    assert set(found) >= set(range(scroll.first + 1, scroll.windings))
    for number in range(scroll.first + 1, scroll.windings):
        points = found[number]
        seen = np.isfinite(points[..., 0])
        assert seen.mean() > 0.9
        # past its end a winding goes on for a little, there it has the number of the next one
        off = (scroll.winding(points[seen]) - number + 0.5) % 1 - 0.5
        assert np.abs(off).max() < 0.15


def test_there_are_no_windings_where_no_crossing_has_a_number(unrolled, tmp_path, monkeypatch):
    """So it is at the ends of many scrolls, and it may be so for a whole zone of the winding field."""
    (scroll, out), again = unrolled, tmp_path / "again"
    shutil.copytree(out, again, ignore=shutil.ignore_patterns("windings", "winding_field"))
    for shard in (again / "winding_inference").glob("*/"):
        z = np.load(shard / "ray_origin_zyx.npy")[:, 0]
        winding = np.load(shard / "crossing_winding.npy")
        winding[np.repeat(z < 150, np.diff(np.load(shard / "crossing_offsets.npy")))] = NONE
        np.save(shard / "crossing_winding.npy", winding)
    for module, name, value in [(field, "ZONE", 72), (field, "OVER", 24), (unroll, "PART", 8), (unroll, "BEYOND", 20)]:
        monkeypatch.setattr(module, name, value)
    cli.main(["unroll", str(scroll.folder / "paper.json"), str(again), "--windings", "1", "14"])
    assert not (again / "winding_field" / "zone_00000.npy").exists()
    z = surfaces(again)[7][..., 0]
    assert np.nanmin(z) > 72 and np.isfinite(z[np.nanmean(z, 1) > 160]).mean() > 0.9


def test_a_winding_is_as_long_as_its_way_around(unrolled):
    scroll, out = unrolled
    for number, points in surfaces(out).items():
        if scroll.first < number < scroll.windings:
            around = 2 * np.pi * (number + 0.5) * scroll.spacing
            assert points.shape[1] == pytest.approx((1 + contour.OVERLAP) * around / STEP, abs=1.5)


def test_the_grid_is_flat(unrolled):
    scroll, out = unrolled
    points = surfaces(out)[8]
    for axis in (0, 1):
        step = np.linalg.norm(np.diff(points, axis=axis), axis=-1)
        assert np.nanmedian(step) == pytest.approx(STEP, abs=0.2)
        assert np.nanpercentile(step, 95) < STEP + 1
    direction = np.exp(2j * np.pi * scroll.turn(points[2:-2, 3:-3]))
    aside = np.angle(direction / np.nanmean(direction, axis=0)) * 8.5 * scroll.spacing
    assert np.nanmax(np.abs(aside)) < 3  # voxels: a column runs straight along the scroll


def test_the_area_is_that_of_the_known_squares(unrolled):
    scroll, out = unrolled
    for number, points in surfaces(out).items():
        if not scroll.first < number < scroll.windings:
            continue
        there = np.isfinite(points[..., 0])
        squares = (there[1:, 1:] & there[1:, :-1] & there[:-1, 1:] & there[:-1, :-1]).sum()
        written = json.loads((out / "windings" / f"w{number:03d}" / "meta.json").read_text())
        assert written["area_cm2"] == pytest.approx(squares * (STEP * 9.4e-4) ** 2, rel=0.1)


def test_a_winding_says_what_it_is_and_in_which_scan_it_lies(unrolled):
    """VC3D imports a surface by its canonical UUID, and only into the scan that it names."""
    _, out = unrolled
    places = sorted((out / "windings").iterdir())
    written = [json.loads((place / "meta.json").read_text()) for place in places]
    assert [about["name"] for about in written] == [f"paper_{place.name}" for place in places]
    assert all(str(uuid.UUID(about["uuid"])) == about["uuid"] for about in written)
    assert len({about["uuid"] for about in written}) == len(places)
    assert {(about["volume_uuid"], about["scale_factor"]) for about in written} == {("1", 1)}
    # the spiral fit takes the volume of the shell from the manifest
    assert "volume_uuid" not in json.loads((out / "outer_shell" / "meta.json").read_text())


def test_the_same_winding_always_has_the_same_uuid(tmp_path):
    points = np.stack(np.meshgrid([10.0], np.arange(5.0, 9), np.arange(5.0, 9), indexing="ij"), -1)[0]
    write_surface(tmp_path, points, "PHerc0211_w019")
    assert json.loads((tmp_path / "meta.json").read_text())["uuid"] == "0d1bd1f6-c97a-5a78-b156-6397b6477224"


def test_the_scale_is_that_of_the_level_on_which_the_predictions_were_made():
    known = volumes.catalog()
    assert scan(known["PHerc0211"]) == dict(volume_uuid="20250821151803", scale_factor=1)
    assert scan(known["PHerc0332"]) == dict(volume_uuid="20251211183505", scale_factor=0.25)
    assert {scan(entry)["scale_factor"] for entry in known.values() if entry["voxel_size_um"] < 9.5} == {1}
    assert {scan(entry)["scale_factor"] for entry in known.values() if entry["voxel_size_um"] > 9.5} == {0.25}
    assert scan({}) == {}


def test_a_winding_that_cannot_be_laid_flat_is_left_out(unrolled, tmp_path, monkeypatch):
    (scroll, out), copy, calls, lay_flat = unrolled, tmp_path / "copy", count(), rigid.lay_flat
    copy.mkdir()
    for name in ("winding_inference", "winding_field", "spiral-inputs.json", "umbilicus.json"):
        (copy / name).symlink_to(out / name)

    def nothing_of_the_first(points, *others):
        flat, level = lay_flat(points, *others)
        return (np.full_like(flat, np.nan) if next(calls) == 0 else flat), level

    monkeypatch.setattr(rigid, "lay_flat", nothing_of_the_first)
    assert unroll.unroll(cli.open_scroll(str(scroll.folder / "paper.json")), copy, windings=(5, 7), log=str) == 2
    assert len(surfaces(copy)) == 2


def test_a_stopped_run_goes_on_and_gives_the_same(unrolled, tmp_path):
    scroll, out = unrolled
    copy = tmp_path / "copy"
    copy.mkdir()
    for name in ("winding_inference", "winding_field", "spiral-inputs.json", "umbilicus.json"):
        (copy / name).symlink_to(out / name)

    def stop(text):
        if "windings" in text:
            raise KeyboardInterrupt

    paper, seen = cli.open_scroll(str(scroll.folder / "paper.json")), []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(unroll, "PART", 24)
        with pytest.raises(KeyboardInterrupt):
            unroll.unroll(paper, copy, windings=(5, 7), log=stop)
        assert unroll.unroll(paper, copy, windings=(5, 7), log=seen.append) == 3
        assert len(seen) == 2  # one of the two parts was there already; the last line is their area
    for number, points in surfaces(copy).items():
        whole = surfaces(out)[number]
        assert points.shape == whole.shape
        assert np.nanmax(np.abs(points - whole)) < 2
    assert not (copy / "windings" / "work").exists()


def test_papyrus_is_seen_the_way_it_is_read(unrolled):
    scroll, out = unrolled
    number = scroll.mark["winding"]
    cli.main(["read", str(scroll.folder / "paper.json"), str(out), "--windings", str(number), str(number)])
    picture = np.asarray(Image.open(out / "read" / f"w{number:03d}_papyrus.png")).astype(float)
    bright = picture > 200
    share = 0.1 / (1 + contour.OVERLAP) * 50 / 256  # of the turn, and of the slices
    assert bright.mean() == pytest.approx(share, rel=0.15)
    row, column = (index.mean() for index in np.nonzero(bright))
    along, across = 1 - 0.15 / (1 + contour.OVERLAP), 65 / 256
    assert column / picture.shape[1] == pytest.approx(along, abs=0.04)
    assert row / picture.shape[0] == pytest.approx(1 - across if scroll.sense == "CW" else across, abs=0.04)


def test_a_line_runs_on_from_one_winding_to_the_next(unrolled, monkeypatch):
    scroll, out = unrolled
    paper, drawn = cli.open_scroll(str(scroll.folder / "paper.json")), {}
    for number, picture in reading.pictures(paper, out, windings=(5, 7)):
        points = surfaces(out)[number]
        turns = np.round(scroll.winding(points)) + scroll.turn(points)
        way = np.nanmedian(np.pi * scroll.spacing * turns**2, axis=0)  # voxels along the spiral
        height, width = picture["papyrus"].shape
        line = np.interp((np.arange(width) + 0.5) / STEP, np.arange(len(way)), way)
        drawn[number] = dict(way=reading.upright(np.tile(line, (height, 1)), scroll.sense))
    strip = reading.upright(reading.joined(paper, out, drawn)["way"], scroll.sense)[20:-20]
    begin, end = (np.pi * scroll.spacing * turns**2 for turns in (5, 8 + contour.OVERLAP))
    assert strip.shape[1] == pytest.approx(end - begin, abs=1.5 * STEP)
    way = strip[:, 10:-20] - np.arange(10, strip.shape[1] - 20)
    assert np.abs(way - np.median(way)).max() < 5  # pixels, across both seams

    marked = np.pi * scroll.spacing * (scroll.mark["winding"] + 0.15) ** 2
    for by in 1, 2:  # as large as the windings, then half as large
        monkeypatch.setattr(reading, "STRIP", strip.size * 1.5 / by**2)
        cli.main(["read", str(scroll.folder / "paper.json"), str(out), "--windings", "5", "7", "--join"])
        picture = np.asarray(Image.open(out / "read" / "w005-w007_papyrus.png")).astype(float)
        assert picture.shape == pytest.approx([n / by for n in (strip.shape[0] + 40, strip.shape[1])], abs=4)
        assert np.nonzero(picture > 200)[1].mean() * by == pytest.approx(end - marked, abs=20)


def test_a_seam_is_found_where_the_grids_lie_aslant(unrolled):
    scroll, out = unrolled
    inner, outer = (surfaces(out)[scroll.windings - k] for k in (2, 1))
    one, other = reading.seam(inner, outer, STEP)
    straight = np.median(one - other, 0)
    assert np.abs(one - other - straight).max() < 0.2

    row, column = np.indices((40, 90)) - np.array([12, 5])[:, None, None]
    c, s = np.cos(0.05), np.sin(0.05)
    turned = np.array([c * row - s * column, s * row + c * column])  # where on the outer winding the points now lie
    again = np.stack([map_coordinates(outer[..., k], turned, order=1, cval=np.nan) for k in range(3)], -1)
    one, other = reading.seam(inner, again, STEP)
    (r, k), way = other.T - np.array([[12], [5]]), np.empty((2, len(other)))
    way[0], way[1] = c * r - s * k, s * r + c * k
    assert np.abs(one.T - way - straight[:, None]).max() < 0.3
    assert len(np.unique(other[:, 0])) >= len(inner) - 2

    # torn off beside the seam in half of the rows: the windings lie near each other there, but it is not one sheet
    torn = len(inner) // 2
    inner[:torn, -30:], outer[:torn, :-30] = np.nan, np.nan
    one, other = reading.seam(inner, outer, STEP)
    assert np.abs(one - other - straight).max() < 0.2


def test_what_is_moved_on_the_strip_is_found_again():
    row, at = np.arange(60), np.array([7.0, 400.0])
    start = np.stack([0 * row + 3, 0.5 * np.sin(row / 9), 2 * np.cos(row / 7)], 1)
    end = np.stack([0 * row + 195, 0.5 * np.cos(row / 8), 0.05 * row], 1)
    part = reading.Strip(1, np.ones((60, 200), bool), at, start, end)
    grid = reading.moved(part)
    place = np.indices(grid.shape[1:]) + (reading.reach(part)[0] - at)[:, None, None]
    at_start, at_end, middle = grid[1] < 5, (grid[1] > 194.9) & (grid[1] < 195.1), np.abs(grid[1] - 99) < 0.2
    inside = (grid[0] >= 0) & (grid[0] <= 59)
    for here, line in (at_start, start), (at_end, end), (middle, 0 * start):
        by = np.stack([np.interp(grid[0][here & inside], row, line[:, k]) for k in (1, 2)])
        assert np.abs((place - grid)[:, here & inside] - by).max() < 0.03


def test_the_smallest_holes_are_bridged():
    whole = np.stack(np.meshgrid(np.arange(30.0), np.arange(40.0), [7.0], indexing="ij"), -1)[:, :, 0] * STEP
    points = whole.copy()
    points[5, 10:20] = points[12:14, 3:9] = points[20:26, 30] = np.nan  # a slit, a wider one, and one upright
    points[15:18, 15:18] = np.nan  # too large
    filled = reading.bridged(points, STEP)
    assert np.isnan(filled[..., 0]).sum() == 9 and np.isnan(filled[15:18, 15:18]).all()
    there = np.isfinite(filled)
    assert np.abs(filled - whole)[there].max() < 1e-3
    points[5:, :, 2] += 60  # across a tear nothing is bridged from above to below
    assert np.isnan(reading.bridged(points, STEP)[5, 12:18]).all()


def test_a_page_shows_dark_ink_on_evenly_lit_papyrus():
    papyrus = np.tile(np.linspace(100, 180, 1600, dtype=np.float32), (800, 1))
    papyrus[:, :100] = 0  # there is none
    ink = np.ones_like(papyrus)
    ink[300:500, 900:1000] = 0
    page = reading.page(papyrus, ink).astype(int)
    assert page.shape == (400, 800, 3) and (page[:, :50] == 255).all()
    assert page[150:250, 450:500].max() < 60
    row = page[50, 50:].mean(1)
    assert row.min() > 110 and np.ptp(row[250:-250]) < 5  # it would be 30


def test_the_overview_begins_with_the_outermost_winding(unrolled, monkeypatch):
    scroll, out = unrolled
    monkeypatch.setattr(reading, "COARSER", 0)  # the scan of the test has one resolution only
    monkeypatch.setattr(reading, "SHAPE", 1e9)  # all in one line
    wide = {n: points.shape[1] + reading.GAP for n, points in surfaces(out).items()}
    sheets, pixel = reading.overview(cli.open_scroll(str(scroll.folder / "paper.json")), out)
    picture = sheets["papyrus"]
    assert picture.shape[1] == sum(wide.values()) and pixel == pytest.approx(9.4 * 18)
    row, column = (index.mean() for index in np.nonzero(picture > 180))
    before = sum(w for n, w in wide.items() if n > scroll.mark["winding"])
    along = 1 - 0.15 / (1 + contour.OVERLAP)
    assert column == pytest.approx(before + along * wide[scroll.mark["winding"]], abs=2)
    assert (row > len(picture) / 2) == (scroll.sense == "CW")
    monkeypatch.setattr(reading, "SHAPE", 1.5)
    lines = reading.overview(cli.open_scroll(str(scroll.folder / "paper.json")), out)[0]["papyrus"]
    count, wide = len(lines) // (len(picture) + reading.GAP), lines.shape[1]
    assert count > 1 and 0 <= count * wide - picture.shape[1] < count
    assert 1 < wide / len(lines) < 2.25
    assert (lines[: len(picture)] == picture[:, :wide]).all()
    cli.main(["read", str(scroll.folder / "paper.json"), str(out), "--overview"])
    assert (out / "read" / "overview_papyrus.png").exists()


def test_the_overview_can_be_one_sheet(unrolled, monkeypatch):
    scroll, out = unrolled
    monkeypatch.setattr(reading, "COARSER", 0)
    monkeypatch.setattr(reading, "SHAPE", 1e9)
    sheet = reading.overview(cli.open_scroll(str(scroll.folder / "paper.json")), out, join=True)[0]["papyrus"]
    turns = np.array([min(surfaces(out)), max(surfaces(out)) + 1 + contour.OVERLAP, scroll.mark["winding"] + 0.15])
    begin, end, marked = np.pi * scroll.spacing * turns**2 / STEP
    assert sheet.shape[1] == pytest.approx(end - begin, rel=0.03)
    assert np.nonzero(sheet > 180)[1].mean() == pytest.approx(end - marked, rel=0.03)


@pytest.mark.parametrize("join", [False, True])
def test_the_overview_shows_the_ink_where_the_papyrus_is(unrolled, monkeypatch, tmp_path, join):
    scroll, out = unrolled
    monkeypatch.setattr(reading, "COARSER", 0)
    paper, number = cli.open_scroll(str(scroll.folder / "paper.json")), scroll.mark["winding"]
    drawn = dict(reading.pictures(paper, out, windings=(number, number)))[number]["papyrus"]
    reading.save(drawn < 180, tmp_path / f"w{number}.png")  # the bright mark for ink
    files = {"ink": lambda number: tmp_path / f"w{number}.png"}
    sheets = reading.overview(paper, out, (number - 1, number + 1), join, files)[0]
    ink, mark = sheets["ink"] < 0.5, sheets["papyrus"] > 180
    assert ink.shape == mark.shape and ink.sum() == pytest.approx(mark.sum(), abs=4)
    assert np.abs(np.argwhere(ink).mean(0) - np.argwhere(mark).mean(0)).max() < 1


@pytest.fixture(scope="module")
def ink_map(unrolled, tmp_path_factory):
    """A 3D map with ink where the bright mark is on the papyrus, in two resolutions."""
    scroll, folder = unrolled[0], tmp_path_factory.mktemp("ink") / "map.zarr"
    at = np.stack(np.meshgrid(0, np.arange(512), np.arange(512), indexing="ij"), -1)[0]
    there = (np.round(scroll.winding(at)) == scroll.mark["winding"]) & (np.abs(scroll.turn(at) - 0.15) < 0.05)
    z = np.arange(256)[:, None, None]
    ink = (there & (z >= scroll.mark["z"][0]) & (z < scroll.mark["z"][1])).astype(np.uint8) * 250
    write_zarr(folder / "0", ink, 128)
    write_zarr(folder / "1", ink.reshape(128, 2, 256, 2, 256, 2).max((1, 3, 5)), 128)
    return folder


@pytest.mark.parametrize("pixel", [reading.PIXEL, 3 * reading.PIXEL])
def test_a_map_of_the_ink_is_drawn_where_the_ink_lies(unrolled, ink_map, monkeypatch, pixel):
    scroll, out = unrolled
    monkeypatch.setattr(reading, "COARSER", 0)  # the scan of the test has one resolution only
    paper, number = cli.open_scroll(str(scroll.folder / "paper.json")), scroll.mark["winding"]
    assert reading.mapped(paper, ink_map, pixel).scale == (1 if pixel == reading.PIXEL else 2)
    drawn = dict(reading.pictures(paper, out, windings=(number - 1, number + 1), ink_map=ink_map, pixel=pixel))
    ink, mark = drawn[number]["ink"] < 0.5, drawn[number]["papyrus"] > 150
    assert ink.sum() == pytest.approx(mark.sum(), rel=0.1)
    assert (ink & mark).sum() > 0.9 * mark.sum()
    # past its end a winding goes on for a little on the next one
    assert all((drawn[n]["ink"] < 0.5).sum() < 0.02 * mark.sum() for n in (number - 1, number + 1))


def test_the_overview_shows_a_map_of_the_ink(unrolled, ink_map, monkeypatch):
    scroll, out = unrolled
    monkeypatch.setattr(reading, "COARSER", 0)
    command = ["read", str(scroll.folder / "paper.json"), str(out), "--overview", "--join", "--pixel", "50"]
    cli.main([*command, "--map", str(ink_map)])
    ink, papyrus = (np.asarray(Image.open(out / "read" / f"overview_{name}.png")) for name in ("ink", "papyrus"))
    assert ink.shape == papyrus.shape
    assert (ink < 128).sum() == pytest.approx((papyrus > 200).sum(), rel=0.2)
    assert ((ink < 128) & (papyrus > 200)).sum() > 0.9 * (ink < 128).sum()
    with pytest.raises(SystemExit, match="no 3D ink map"):
        cli.main([*command, "--map"])


def test_sure_pieces_know_their_winding(unrolled):
    scroll, out = unrolled
    cli.main(["patches", str(scroll.folder / "paper.json"), str(out), "--sure", "80"])
    pieces, whole = sorted((out / "patches").iterdir()), range(scroll.first + 1, scroll.windings)
    assert {int(f.name[1:4]) for f in pieces} >= set(whole[1:])  # the innermost one is too small
    for piece in pieces:
        points, step = read_surface(piece)
        seen, number = np.isfinite(points[..., 0]), int(piece.name[1:4])
        assert step == pytest.approx(STEP * patches.EVERY) and min(seen.shape) > 1
        if number in whole:
            assert np.abs((scroll.winding(points[seen]) - number + 0.5) % 1 - 0.5).max() < 0.15
    clicked = json.loads((out / patches.NUMBERS).read_text())["collections"].values()
    assert all(c["metadata"]["winding_is_absolute"] for c in clicked)
    clicked = np.array([[*p["p"][::-1], p["wind_a"]] for c in clicked for p in c["points"].values()])
    clicked = clicked[(clicked[:, 3] > scroll.first) & (clicked[:, 3] < scroll.windings)]
    assert set(clicked[:, 3]) >= set(whole[1:])
    assert np.abs(scroll.winding(clicked[:, :3]) - clicked[:, 3]).max() < 0.15


def test_pieces_are_cut_where_the_grid_is_not_sure():
    sure = np.ones((40, 60), bool)
    sure[:, 30] = False
    sure[5:35, 45:47] = False  # a hole does not cut
    sure[0, 31:] = sure[2, 31:] = False  # one row of points alone holds no square
    left, right = patches.pieces(sure)
    assert left[:2] == (slice(0, 40), slice(0, 30)) and left[2].all()
    assert right[:2] == (slice(3, 40), slice(31, 60))
    assert (right[2] == sure[3:, 31:]).all()
    assert not list(patches.pieces(sure[:, :1]))  # too narrow to hold any square


def test_blocks_of_a_picture_fit_together(unrolled):
    scroll, out = unrolled
    paper = cli.open_scroll(str(scroll.folder / "paper.json"))
    detectors = dict(mean=lambda stack: stack.mean(0) / 255)
    whole = dict(reading.pictures(paper, out, windings=(5, 7), detectors=detectors))
    for together, streams in ((reading.TOGETHER, 3), (1, 1)):  # all windings at the same time, or one after the other
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(reading, "TOGETHER", together)
            patch.setattr(reading, "SIDE", 100)
            patch.setattr(reading, "OVER", 30)
            blocks = dict(reading.pictures(paper, out, windings=(5, 7), detectors=detectors, streams=streams))
        assert list(whole) == list(blocks) == [5, 6, 7]
        for number, name in product(whole, ("papyrus", "mean")):
            a, b = whole[number][name], blocks[number][name]
            assert a.shape == b.shape
            assert np.percentile(np.abs(a - b), 99) < 0.02 * a.max()


def test_the_newest_scan_is_read_in_the_same_places(unrolled, tmp_path, monkeypatch):
    scroll, out = unrolled
    paper = cli.open_scroll(str(scroll.folder / "paper.json"))
    old = layers.Chunks(reading.view.scan(paper)).box([0, 0, 0], paper.shape)
    new = np.zeros_like(old)  # begins seven slices later, and lies three voxels further to one side
    new[:-7, :, 3:] = old[7:, :, :-3]
    write_zarr(tmp_path / "new.zarr", new, 64)
    matrix = [[1, 0, 0, -7], [0, 1, 0, 0], [0, 0, 1, 3]]
    paper.facts["newest"] = dict(ct=(tmp_path / "new.zarr").as_posix(), matrix_zyx=matrix)
    monkeypatch.setattr(reading.view, "Shards", volumes.Zarr)
    detectors, drawn = dict(last=lambda stack: stack[-1] / 255), []
    for newest in (False, True):
        pictures = reading.pictures(paper, out, (30, 220), (6, 6), detectors, newest=newest)
        drawn.append(next(pictures)[1])
    for name, picture in drawn[0].items():
        assert np.ptp(picture) > 0.3 * (200 if name == "papyrus" else 1)
        assert np.abs(picture - drawn[1][name]).max() < 0.02 * np.ptp(picture)


def test_a_picture_is_blank_where_there_is_no_surface(unrolled, tmp_path):
    scroll, out = unrolled
    paper = cli.open_scroll(str(scroll.folder / "paper.json"))
    copy = shutil.copytree(out, tmp_path / "torn", ignore=lambda *_: ["read"])
    file = copy / "windings" / "w006" / "z.tif"
    height = tifffile.imread(file)
    height[:, height.shape[1] // 3 :] = -1  # as if all but a third were torn off
    tifffile.imwrite(file, height)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reading, "SIDE", 100)
        patch.setattr(reading, "OVER", 30)
        drawn = next(reading.pictures(paper, copy, windings=(6, 6), detectors=dict(ink=lambda stack: stack[0] * 0)))[1]
    ink, papyrus = (
        reading.upright(drawn[name], scroll.sense)[:, drawn[name].shape[1] // 3 + 110 :] for name in ("ink", "papyrus")
    )
    assert (ink == 1).all() and (papyrus == 0).all()


def plane(value, size=80, h=8.0):
    """A field that is the same in two slices: value(y, x) with the axis at 0, 0."""
    at = (np.arange(size) - size // 2) * h
    y, x = np.meshgrid(at, at, indexing="ij")
    values = np.repeat(value(y, x)[None], 2, 0).astype(np.float32)
    return field.Field([0, at[0], at[0]], h, values.shape, values)


def test_a_contour_follows_a_sharp_fold_and_skips_rings():
    # a valley that the windings are folded into, and a hill with closed rings around it
    fold = lambda y, x: 6 * np.exp(-((y / 14) ** 2)) * np.clip((x - 40) / 60, 0, 1)
    hill = lambda y, x: 9 * np.exp(-((y - 60) ** 2 + (x + 60) ** 2) / 300)
    f = plane(lambda y, x: np.hypot(y, x) / 16 - fold(y, x) - hill(y, x))
    axis = lambda z: np.zeros((len(z), 2))
    for winding in (3, 5, 8, 10):
        points, known, around = contour.trace(f, axis, "CW", winding, [2.0])
        y, x = points[0, known[0], 1], points[0, known[0], 2]
        assert around.all()
        turns = np.unwrap(np.arctan2(y, x)) / (2 * np.pi)
        assert turns[0] == pytest.approx(0, abs=0.01) and turns[-1] == pytest.approx(1.03, abs=0.05)
        value = np.hypot(y, x) / 16 - fold(y, x) - hill(y, x)
        assert np.percentile(np.abs(value - winding - turns), 95) < 0.35  # straight lines between coarse nodes


def test_a_way_through_the_air_counts_as_the_way_around():
    # papyrus is missing on one side, and there the field bulges, more in one slice than in the other
    at, center, pitch, number = np.arange(129) * 8.0, 512, 16, 24
    y, x = np.meshgrid(at - center, at - center, indexing="ij")
    bulge = np.exp(-(((np.arctan2(y, x) / (2 * np.pi) % 1 - 0.45) / 0.04) ** 2))
    values = np.stack([np.hypot(y, x) / pitch - size * bulge for size in (1, 5)]).astype(np.float32)
    f, axis = field.Field([0, 0, 0], 8.0, values.shape, values), lambda z: np.full((len(z), 2), float(center))
    y, x = np.meshgrid(np.arange(1024) - center, np.arange(1024) - center, indexing="ij")
    turns = np.arctan2(y, x) / (2 * np.pi) % 1
    sheet = (np.abs(np.hypot(y, x) - pitch * (number + turns)) < 2) & (np.abs(turns - 0.45) > 0.25)
    mask = Mask(pack_bricks(np.repeat(sheet[None], 64, 0))[0], np.arange(256).reshape(1, 16, 16), 0, 64)
    points, known, around = contour.trace(f, axis, "CW", number, [1.0, 7.0], mask)
    assert around.all()
    turns = np.arctan2(points[..., 1] - center, points[..., 2] - center) / (2 * np.pi) % 1
    along = np.arange(points.shape[1]) * contour.SPACING
    before, beyond = along < 400, (turns > 0.75) & (turns < 0.97) & (along > 1000)
    assert known[:, before].all() and known[beyond].all() and not known[np.abs(turns - 0.45) < 0.1].any()
    way = 2 * np.pi * pitch * (number * turns + turns**2 / 2)
    assert np.abs(way - along)[beyond].max() < 10  # voxels


def test_a_sheet_belongs_to_the_nearest_winding_only():
    volume = np.zeros((64, 128, 128), bool)
    volume[:, 60:64] = True  # one sheet, its middle at y = 61.5
    mask = Mask(pack_bricks(volume)[0], np.arange(4).reshape(1, 2, 2), 0, 64)
    rows, columns = np.meshgrid(np.arange(10, 55, 6.0), np.arange(10, 115, 6.0), indexing="ij")
    windings = plane(lambda y, x: y / 9)  # nine voxels from one winding to the next
    known = np.ones(rows.shape, bool)
    for y, end, there in (58, 61.5, True), (67, 67, False):
        points = np.stack([rows, np.full(rows.shape, float(y)), columns], -1)
        own = unroll.room(points, windings, "ACW")
        assert own == pytest.approx(4.5, abs=0.01)
        settled, _, on = unroll.settle(points, known, mask, "ACW", own)
        assert settled[..., 1] == pytest.approx(end, abs=0.3) and (on == there).all()
        assert unroll.settle(points, known, mask, "ACW")[2].all()  # both would reach it


def test_rows_out_of_step_are_laid_side_by_side():
    rng = np.random.default_rng(1)
    rows, columns, radius = 60, 300, 400.0
    late = np.cumsum(rng.normal(0, 12, rows))  # voxels by which each row begins too late
    along = np.arange(columns) * contour.SPACING + late[:, None]
    points = np.stack(
        [np.broadcast_to(np.arange(rows)[:, None] * contour.SPACING, along.shape)]
        + [radius * f(along / radius) for f in (np.sin, np.cos)],
        -1,
    )
    known = np.ones(along.shape, bool)
    known[20:23, 100:140] = False
    points[~known] = np.nan
    place = flatten.places(points, known)
    off = (place - along)[known]
    assert np.abs(off - np.median(off)).max() < 1
    flat, there, first, _ = flatten.lay_flat(points, known)
    turn = np.unwrap(np.arctan2(flat[..., 1], flat[..., 2]), axis=0) * radius
    turn[~there] = np.nan
    assert np.nanmax(np.nanstd(turn[:, there.all(0)], axis=0)) < 1


def test_places_go_on_from_the_part_before():
    rows, columns = 60, 300
    along = np.arange(columns) * contour.SPACING + np.linspace(0, 90, rows)[:, None]
    points = np.stack([np.broadcast_to(np.arange(rows)[:, None] * 6.0, along.shape), 0 * along, along], -1)
    known = np.ones(along.shape, bool)
    *_, first, place = flatten.lay_flat(points, known, along[:10] + 600)
    assert first == 100 and np.abs(place - along - 600).max() < 1
    # in the part before, everything beyond the middle came to lie 50 voxels too far away
    torn = along[:10] + 600 + 50 * (along[:10] > 900)
    *_, place = flatten.lay_flat(points, known, torn)
    beside = np.abs(along - 900) < 250
    assert np.abs(place[:10] - torn)[~beside[:10]].max() < 1
    off = (place - along)[10 + flatten.FADE :]
    assert np.ptp(off) < 1 and 0 <= off.mean() - 600 <= 50
    assert np.diff(place, axis=1).min() > 0.7 * contour.SPACING  # nothing lies on top of the rest


def test_a_surface_is_smooth_between_its_points_and_keeps_its_holes():
    radius, step = 200.0, 9.0
    surface = lambda z, u: np.stack([z, radius * np.sin(u / radius), radius * np.cos(u / radius)], -1)
    points = surface(*np.meshgrid(np.arange(20) * step, np.arange(40) * step, indexing="ij")).astype(np.float32)
    points[8:10, 10:12] = np.nan
    rows = np.arange(30, 130)
    fine = layers.finer(points, step, rows)
    true = surface(*np.meshgrid(rows.astype(float), np.arange(fine.shape[1]), indexing="ij"))
    known = np.isfinite(fine).all(-1)
    assert np.linalg.norm(fine - true, axis=-1)[known].max() < 0.1
    assert not known[8 * 9 - 30 : 9 * 9 - 30 + 1, 10 * 9 : 11 * 9 + 1].any()
    assert (~known).sum() <= (3 * 9) ** 2


def test_layers_run_inward(paper):
    scroll = volumes.Scroll(**json.loads((paper.folder / "paper.json").read_text()))
    turn, z = np.meshgrid(np.linspace(0.3, 0.6, 50), np.arange(100, 140.0), indexing="xy")
    r = (6 + turn) * paper.spacing
    points = np.stack(
        [z, paper.centre[0] + r * np.sin(2 * np.pi * turn), paper.centre[1] + r * np.cos(2 * np.pi * turn)], -1
    )
    normal = unroll.normals(points, "CW")
    away = points[..., 1:] - paper.centre
    assert ((normal[..., 1:] * away).sum(-1) > 0.95 * np.linalg.norm(away, axis=-1)).all()
    stack = layers.sample(points, normal, layers.Chunks(reading.view.scan(scroll)), np.arange(8, -9, -8))
    assert stack.shape == (3, 40, 50)
    assert (stack[1] == 100).all() and (stack[[0, 2]] == 0).all()  # papyrus in the middle, gaps on both sides


def test_only_the_chunks_that_the_layers_touch_are_fetched():
    rng = np.random.default_rng(0)
    volume = rng.integers(1, 255, (96, 128, 128), np.uint8)

    class Array:
        chunks, shape, dtype, asked = (32, 32, 32), volume.shape, volume.dtype, []

        def grid(self):
            return 3, 4, 4

        def chunk(self, *index):
            self.asked.append(index)
            return volume[tuple(slice(32 * i, 32 * i + 32) for i in index)]

    # a slanted surface with a hole, that leaves the volume on one side
    rows, columns = np.meshgrid(np.arange(110.0), np.arange(130.0), indexing="ij")
    points = np.stack([0.7 * rows + 5, columns - 6, 0.8 * columns + 0.1 * rows + 3], -1) + rng.uniform(0, 0.3, 3)
    points[40:50, 60:70] = np.nan
    normal = np.broadcast_to(np.array([0.1, -0.7, 0.7]) / np.linalg.norm([0.1, -0.7, 0.7]), points.shape).copy()
    offsets, array = np.arange(4.0, -5, -1), Array()
    stack = layers.sample(points, normal, layers.Chunks(array), offsets)

    whole, around = np.zeros_like(stack), np.pad(volume, 40)  # nothing lies outside
    layers._sample(around, np.full(3, -40.0), points, normal, offsets, whole)
    assert stack.any() and (stack == whole).all()
    at = (points[..., None, :] + offsets[:, None] * normal[..., None, :]).reshape(-1, 3)
    low = np.floor(at[np.isfinite(at).all(1)]).astype(int)
    read = np.concatenate([(low + corner) // 32 for corner in product((0, 1), repeat=3)])
    read = read[((read >= 0) & (read < array.grid())).all(1)]
    assert sorted(array.asked) == sorted(set(map(tuple, read.tolist())))


def test_a_table_of_a_shard_is_waited_for_only_by_those_who_need_it():
    shards = volumes.Shards.__new__(volumes.Shards)
    shards.side, shards.chunks, shards.dtype = (2, 1, 1), (1, 1, 1), np.dtype(np.uint8)
    shards.tables, shards.locks, shards.lock = {}, {}, threading.Lock()
    both, asked = threading.Barrier(2, timeout=5), []

    def part(shard, span):
        asked.append(shard)
        both.wait()  # passed only if the tables of two shards are asked for at the same time
        return None

    shards._part = part
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda z: shards.chunk(z, 0, 0), range(4))) == [None] * 4
    assert sorted(asked) == [(0, 0, 0), (1, 0, 0)]


def test_ink_is_put_together_from_patches():
    torch = pytest.importorskip("torch")
    from sheetwalk import ink

    stack = np.random.default_rng(0).integers(50, 200, (17, 600, 840), np.uint8)
    stack[:, :, 400:] = 0  # no papyrus

    class Flat:
        layers, patch, holes = 17, 256, False

        def __call__(self, blocks):
            return torch.full(blocks.shape[:1] + blocks.shape[-2:], 0.2)

    out = ink.read(Flat(), stack)
    level = (1 / (1 + np.exp(-0.2)) - ink.BLANK) / (ink.FULL - ink.BLANK)
    assert out.shape == (600, 840)
    assert np.abs(out[:, :400] - level).max() < 1e-2 and (out[:, 660:] == 0).all()
    larger = Flat()
    larger.patch = 640
    stack[:, :, 100:] = 0  # that is little for such a patch, but enough for an ordinary one
    assert np.abs(ink.read(larger, stack)[:, :100] - level).max() < 1e-2
    network = ink.Network((1, 1, 1, 1, 1, 1)).eval()
    assert network(torch.zeros(2, 1, 17, 128, 128)).shape == (2, 128, 128)


def test_threads_are_shared_among_the_blocks_that_are_read_at_the_same_time():
    torch = pytest.importorskip("torch")
    from sheetwalk import ink

    before = torch.get_num_threads()
    try:
        for threads, streams, each in ((1, 1, 1), (3, 3, 1), (8, ink.STREAMS, 8 // ink.STREAMS)):
            torch.set_num_threads(threads)
            assert ink.streams() == streams
            with ThreadPoolExecutor(1) as pool:
                assert pool.submit(torch.get_num_threads).result() == each
    finally:
        torch.set_num_threads(before)


def test_a_detector_may_leave_out_the_rim_of_a_patch():
    torch = pytest.importorskip("torch")
    from sheetwalk import ink

    stack = np.random.default_rng(0).integers(50, 200, (17, 200, 330), np.uint8)

    class Middle:
        layers, patch, rim = 16, 128, 16

        def grey(self, block):
            return block.astype(np.float32) / 255

        def __call__(self, blocks):
            return torch.logit(blocks[:, 0, 0, 16:-16, 16:-16])

    level = np.clip((stack[0] / 255 - ink.BLANK) / (ink.FULL - ink.BLANK), 0, 1)
    assert np.abs(ink.read(Middle(), stack) - level).max() < 1e-5  # every place where it belongs, up to the edge
    assert np.abs(ink.read(Middle(), stack[:, :70, :50]) - level[:70, :50]).max() < 1e-5


def test_studio_is_read_from_its_file_of_weights(tmp_path):
    pytest.importorskip("torch")
    from sheetwalk import ink

    rng, weights, wide = np.random.default_rng(0), {"depth_logits": np.zeros(16)}, (3, 4, 5, 6, 7)

    def step(name, a, b, size=3, norm=0, conv=2):
        weights.update({f"{name}.{norm}.weight": np.ones(a), f"{name}.{norm}.bias": np.zeros(a)})
        weights[f"{name}.{conv}.weight"] = rng.normal(size=(b, a, size, size, size))

    weights["stem.weight"] = rng.normal(size=(3, 1, 3, 3, 3))
    for part, widths in (("enc", wide), ("dec", wide[-2::-1])):
        for i, n in enumerate(widths):
            step(f"{part}.{i}.0.branch", n, n)
            step(f"{part}.{i}.0.branch", n, n, 3, 3, 6)
    for i in range(4):
        step(f"down.{i}", wide[i], wide[i + 1])
        step(f"fuse.{3 - i}", 2 * wide[i], wide[i], 1)
        weights[f"up.{3 - i}.weight"] = rng.normal(size=(wide[i], wide[i + 1], 1, 1, 1))
    step("head", 3, 1, 1)
    weights["head.2.bias"] = np.zeros(1)

    head, data = {"__metadata__": {"by": "a test"}}, b""
    for name, value in weights.items():
        data += value.astype("<f4").tobytes()
        head[name] = dict(dtype="F32", shape=value.shape, data_offsets=[len(data) - 4 * value.size, len(data)])
    head = json.dumps(head).encode()
    (tmp_path / "small.safetensors").write_bytes(len(head).to_bytes(8, "little") + head + data)
    network = ink.load(tmp_path / "small.safetensors")
    stack = rng.integers(50, 250, (17, 130, 200), np.uint8)
    out = ink.read(network, stack)
    assert out.shape == (130, 200) and np.isfinite(out).all() and out.std() > 0
    assert np.abs(out - ink.read(network, stack[::-1])).max() > 0.01  # the order of the layers matters
    stack[stack > 200] = 255  # brighter than all it was trained on
    assert np.abs(out - ink.read(network, stack)).max() == 0


def test_holes_have_no_say_in_the_contrast():
    pytest.importorskip("torch")
    from sheetwalk import ink

    block = np.random.default_rng(0).integers(90, 110, (17, 64, 64), np.uint8)
    half = block.copy()
    half[:, :, 32:] = 0
    out = ink.contrast(half, holes=True)
    assert (out[:, :, 32:] == 0).all()
    assert np.abs(out[:, :, :32] - ink.contrast(block[:, :, :32])).max() < 1e-6
    assert ink.contrast(half * 0, holes=True).max() == 0
