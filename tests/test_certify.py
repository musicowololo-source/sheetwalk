"""The certificate on a made-up scroll whose sheets are known: one of them is missing from the windings, one is split in two."""

import json
import shutil

import numpy as np
import pytest
import tifffile
from conftest import write_zarr

from sheetwalk import certify, cli
from sheetwalk.inputs import write_surface
from sheetwalk.kernels import Mask, pack_bricks

STEP = 18.0
# our winding, the sheet it lies on, and how far off its middle: no winding has sheet 6, and sheet 9 has two
MADE = {3: (3, 0), 4: (4, 0), 5: (5, 0), 6: (7, 0), 7: (8, 0), 8: (9, -2), 9: (9, 2), 10: (10, 0), 11: (11, 0)}
GOOD, BAD, LAST = (3, 4, 6, 7, 9, 10), (5, 8), 11


def make(paper, folder, sense):
    """A scroll of round sheets 16 voxels apart, sheet 9 twice as thick, and windings on them as in MADE."""
    centre, spacing = np.array(paper.centre), paper.spacing
    grid = np.stack(np.meshgrid(np.arange(512), np.arange(512), indexing="ij"), -1) - centre
    turn = np.arctan2(grid[..., 0], grid[..., 1] if sense == "CW" else -grid[..., 1]) % (2 * np.pi) / (2 * np.pi)
    wound = np.hypot(grid[..., 0], grid[..., 1]) / spacing - turn
    sheet = np.round(wound)
    on = (np.abs(wound - sheet) * spacing < np.where(sheet == 9, 3.2, 1.6)) & (sheet >= 3) & (sheet <= 12)
    write_zarr(folder / "surface.zarr", np.repeat(on[None], 256, 0).astype(np.uint8) * 255, 128)
    entry = json.loads((paper.folder / "paper.json").read_text())
    (folder / "made.json").write_text(json.dumps(entry | {"surface": (folder / "surface.zarr").as_posix()}))
    out = folder / "out"
    out.mkdir()
    shutil.copy(paper.folder / "umbilicus.json", out / "umbilicus.json")
    (out / "spiral-inputs.json").write_text(json.dumps({"scroll": {"spiral_outward_sense": sense}}))
    for number, (on_sheet, off) in MADE.items():
        turn = np.arange(0, 1.03, STEP / (2 * np.pi * (on_sheet + 0.5) * spacing))
        radius, angle = (on_sheet + turn) * spacing + off, 2 * np.pi * turn
        y, x = centre[0] + radius * np.sin(angle), centre[1] + radius * np.cos(angle) * (1 if sense == "CW" else -1)
        z = np.arange(9.0, 250, STEP)
        points = np.stack([np.repeat(z[:, None], len(turn), 1), *(np.repeat(c[None], len(z), 0) for c in (y, x))], -1)
        write_surface(out / "windings" / f"w{number:03d}", points, f"made_w{number:03d}", STEP, 9.4)
    return folder / "made.json", out


@pytest.fixture(scope="module", params=["CW", "ACW"])
def certified(request, paper, tmp_path_factory):
    described, out = make(paper, tmp_path_factory.mktemp("made"), request.param)
    cli.main(["certify", str(described), str(out)])
    return described, out


def values(out, number):
    """The certificate of a winding, one value for each of its blocks."""
    return tifffile.imread(out / "windings" / f"w{number:03d}" / "certificate.tif")[:: certify.BLOCK, :: certify.BLOCK]


def test_every_point_of_a_winding_has_the_value_of_its_block(certified):
    """VC3D refuses a surface with an image that is coarser than its grid."""
    _, out = certified
    for number in MADE:
        place = out / "windings" / f"w{number:03d}"
        z, value = (tifffile.imread(place / f"{name}.tif") for name in ("z", "certificate"))
        assert value.shape == z.shape and value.dtype == np.uint8
        row, column = (np.arange(n) // certify.BLOCK for n in z.shape)
        assert (value == values(out, number)[row][:, column]).all()


def test_a_step_to_the_next_sheet_is_certified(certified):
    _, out = certified
    for number in GOOD:
        value = values(out, number)
        assert (value != certify.UNKNOWN).mean() > 0.95
        # also where a winding ends on the next
        assert (value[value != certify.UNKNOWN] >= certify.CERTIFIED).mean() > 0.97


def test_a_missing_sheet_and_a_sheet_split_in_two_are_not_certified(certified):
    _, out = certified
    for number in BAD:
        value = values(out, number)
        assert (value != certify.UNKNOWN).mean() > 0.95
        assert (value[value != certify.UNKNOWN] < certify.CERTIFIED).all()
    assert (values(out, LAST) == certify.UNKNOWN).all()  # nothing lies beyond the last winding


def test_the_table_tells_how_much_of_every_winding_is_certified(certified):
    _, out = certified
    head, *lines = (out / "certified.csv").read_text().split("\n")[:-1]
    assert head == "winding,papyrus_cm2,can_be_said_percent,certified_percent"
    table = {int(n): (float(area), float(shown), float(sure)) for n, area, shown, sure in (x.split(",") for x in lines)}
    assert set(table) == set(MADE)
    for number, (area, shown, sure) in table.items():
        points = np.isfinite(tifffile.imread(out / f"windings/w{number:03d}/z.tif")).sum()
        assert area == pytest.approx(points * (STEP * 9.4e-4) ** 2, abs=0.06)
        assert (shown > 95) == (number != LAST)
        assert (sure > 93) == (number in GOOD) and (sure < 1) == (number not in GOOD)


def test_rows_hold_certified_steps_only(certified):
    _, out = certified
    rows = json.loads((out / "certified_windings.json").read_text())["collections"].values()
    assert len(rows) > 50 and len({row["name"] for row in rows}) == len(rows)
    seen = set()
    for row in rows:
        points = [(p["wind_a"], *p["p"][::-1]) for _, p in sorted(row["points"].items(), key=lambda p: int(p[0]))]
        number, where = np.array(points)[:, 0], np.array(points)[:, 1:]
        assert len(number) >= certify.SHORTEST_ROW and (np.diff(number) == 1).all()
        assert tuple(number) in ((3, 4, 5), (6, 7, 8), (9, 10, 11))  # never 5 and 6 or 8 and 9 in one row
        assert np.ptp(where[:, 0]) < 2 * certify.ABOVE
        seen |= set(number)
    assert seen >= set(MADE)


def test_a_slice_is_certified_like_the_whole(certified, paper, tmp_path):
    (described, out), sense = certified, json.loads((certified[1] / "spiral-inputs.json").read_text())
    _, part = make(paper, tmp_path, sense["scroll"]["spiral_outward_sense"])
    cli.main(["certify", str(described), str(part), "--z", "70", "220"])
    for number in MADE:  # the rows of their grids lie at z = 9, 27, ...: the second and third block of four are inside
        whole, here = values(out, number), values(part, number)
        assert (here[1:3] == whole[1:3]).all() and (here[[0, 3]] == certify.UNKNOWN).all()


def test_a_stopped_run_goes_on_and_gives_the_same(certified, paper, tmp_path):
    (described, out), sense = certified, json.loads((certified[1] / "spiral-inputs.json").read_text())
    _, again = make(paper, tmp_path, sense["scroll"]["spiral_outward_sense"])
    scroll, seen = cli.open_scroll(str(described)), []

    def stop(text):
        seen.append(text)
        if len(seen) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        certify.certify(scroll, again, log=stop)
    assert len(list((again / certify.WORK).glob("0_0*.npz"))) == 2 and not (again / "certified.csv").exists()
    certify.certify(scroll, again, log=seen.append)
    assert len(seen) == 2 + 1 + 2  # the parts are 96 voxels high: three of them, then two lines about the whole
    assert not (again / certify.WORK).exists()
    for number in MADE:
        assert (values(again, number) == values(out, number)).all()
    assert (again / "certified.csv").read_text() == (out / "certified.csv").read_text()


def test_a_wide_scroll_is_worked_on_in_bands_and_gives_the_same(certified, paper, tmp_path, monkeypatch):
    (described, out), sense = certified, json.loads((certified[1] / "spiral-inputs.json").read_text())
    _, wide = make(paper, tmp_path, sense["scroll"]["spiral_outward_sense"])
    monkeypatch.setattr(certify, "PLANE", 5e4)  # the windings cover 370 voxels in both directions: three bands
    seen = []
    certify.certify(cli.open_scroll(str(described)), wide, log=seen.append)
    assert len(seen) == 3 * 3 + 2 and "band 3 of 3" in seen[-3]
    for number in MADE:
        assert (values(wide, number) == values(out, number)).all()
    assert (wide / "certified.csv").read_text() == (out / "certified.csv").read_text()


def line(mask, length):
    """What a line along x says that begins at x = 10 in a volume with this profile along x."""
    volume = np.zeros((64, 64, 64), np.uint8)
    volume[:, :, : len(mask)] = np.array(mask, np.uint8)
    packed, used = pack_bricks(volume)
    start, way = np.array([[32.0, 32.0, 10.0]]), np.array([[0.0, 0.0, 1.0]])
    brick = Mask(packed, np.full((1, 1, 1), 0 if used[0] else -1, np.int32), 0, 64)
    return certify.read_lines(brick, start, way, np.array([float(length)]))[0]


def test_what_a_line_says():
    sheet, gap = [1, 1, 1], [0] * 13
    two = [0] * 9 + sheet + gap + sheet  # sheets at x = 9 to 11 and 25 to 27
    assert line(two, 16) == certify.ONE | certify.OPEN
    assert line(two[:17] + sheet + two[20:], 16) == 0  # a sheet in between
    assert line(two[:17] + [1] + two[18:], 16) == 0  # however thin it is, if two readings meet it
    assert line(two[:13] + [1] + two[14:], 16) == certify.ONE | certify.OPEN  # near one end it belongs to that sheet
    assert line([0] * 9 + [1] * 19, 16) == 0  # one thick run: its middle lies in between
    # two windings on one sheet: nothing between them, but no gap either
    assert line([0] * 9 + [1] * 8, 5) == certify.OPEN
    assert line([0] * 9 + [1, 1, 0, 1, 1, 1, 1], 5) == certify.OPEN  # a gap of one voxel is no gap
    assert line([0] * 9 + [1, 1, 0, 0, 1, 1, 1, 1], 5) == certify.ONE | certify.OPEN
    assert line([0] * 9 + [1, 1, 0, 0, 1, 1], 2) == certify.OPEN  # too short to say anything
    assert line([0] * 40, 16) == certify.ONE | certify.OPEN  # no prediction at all: nothing speaks against it


def test_the_other_end_of_a_winding_is_not_taken_for_the_next_one():
    """Where a winding has come around it lies on the beginning of the next one. Its line goes to the sheet beyond."""
    turn = np.linspace(0, 1.03, 400)

    def spiral(number):
        radius, angle = (number + turn) * 16, 2 * np.pi * turn
        return np.stack([0 * turn, radius * np.sin(angle), radius * np.cos(angle)], -1)

    def outward(points):
        return points * [0, 1, 1] / np.linalg.norm(points[:, 1:], axis=1, keepdims=True)

    next_one = np.concatenate([spiral(5) + [z, 0, 0] for z in (-6, 0, 6)])
    end = spiral(4)[[-4]]  # a point of winding 4 where it has come around: it lies on winding 5
    others = next_one, outward(next_one), np.tile(turn, 3)
    way, length = certify.opposite(end, outward(end), turn[[-4]], *others)
    assert length[0] == pytest.approx(16, abs=0.5) and (way * outward(end)).sum() == pytest.approx(1)
    assert np.isnan(certify.opposite(end + [200, 0, 0], outward(end), turn[[-4]], *others)[1][0])
