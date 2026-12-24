import json

import numpy as np
import pytest


def write_zarr(root, array, chunk):
    """An uncompressed zarr v2 array; chunks without content are left out, as in the bucket."""
    root.mkdir(parents=True)
    header = dict(shape=array.shape, chunks=[chunk] * 3, dtype="|u1", compressor=None, filters=None)
    (root / ".zarray").write_text(
        json.dumps(dict(header, zarr_format=2, order="C", fill_value=0, dimension_separator="/"))
    )
    for index in np.ndindex(*(-(-n // chunk) for n in array.shape)):
        part = array[tuple(slice(i * chunk, (i + 1) * chunk) for i in index)]
        if part.any():
            file = root.joinpath(*map(str, index))
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(part.tobytes())


def wound(points, centre, spacing, sense):
    """Continuous winding of points z, y, x: whole numbers lie on the papyrus."""
    y, x = points[..., 1] - centre[0], points[..., 2] - centre[1]
    turn = np.arctan2(y, x if sense == "CW" else -x) % (2 * np.pi) / (2 * np.pi)
    return np.hypot(y, x) / spacing - turn


class Paper:
    """A round scroll of known windings on disk, in the layout of the public volumes."""

    centre, spacing, first = (250.0, 262.0), 16.0, 2
    mark = dict(winding=6, turn=(0.1, 0.2), z=(40, 90))  # a bright place on the papyrus

    def __init__(self, folder, sense="CW", windings=14, holes=0.0, seed=0):
        self.folder, self.sense, self.windings = folder, sense, windings
        shape = np.array([256, 512, 512])
        grid = np.stack(np.meshgrid(0, np.arange(512), np.arange(512), indexing="ij"), -1)[0]
        w = wound(grid, self.centre, self.spacing, sense)
        sheet = (np.abs(w - np.round(w)) * self.spacing < 1.6) & (np.round(w) >= self.first) & (np.round(w) <= windings)
        mask = np.repeat(sheet[None], shape[0], 0)
        # holes in the prediction: small boxes in which no sheet is seen
        rng = np.random.default_rng(seed)
        for corner in rng.integers(0, shape - 12, (int(holes * mask.size / 12**3), 3)):
            mask[tuple(slice(c, c + 12) for c in corner)] = False
        write_zarr(folder / "surface.zarr", mask.astype(np.uint8) * 255, 128)
        scan = np.repeat((np.abs(w - np.round(w)) < 0.3).astype(np.uint8)[None] * 100, shape[0], 0)
        marked = (np.round(w) == self.mark["winding"]) & (self.turn(grid) > self.mark["turn"][0])
        marked &= self.turn(grid) < self.mark["turn"][1]
        scan[slice(*self.mark["z"])] += 100 * marked.astype(np.uint8)
        write_zarr(folder / "scan.zarr" / "0", scan, 128)
        coarse = np.stack(np.meshgrid(0, np.arange(128), np.arange(128), indexing="ij"), -1)[0] * 4 + [0, 1.5, 1.5]
        w = wound(coarse, self.centre, self.spacing, sense)
        inside = (w > self.first - 0.5) & (w < windings + 0.5)
        out = coarse[..., 1:] - self.centre
        out /= np.linalg.norm(out, axis=-1, keepdims=True)
        fields = dict(
            grad_mag=np.full(w.shape, 1000 / self.spacing), nx=out[..., 1] * 127 + 128, ny=out[..., 0] * 127 + 128
        )
        for key, values in fields.items():
            layer = np.where(inside, np.round(values), 0).astype(np.uint8)
            write_zarr(folder / f"{key}.zarr", np.repeat(layer[None], 64, 0), 32)
        groups = {key: dict(zarr=f"{key}.zarr", scaledown=2) for key in fields}
        (folder / "paper.lasagna.json").write_text(json.dumps(dict(base_shape_zyx=shape.tolist(), groups=groups)))
        points = [dict(z=z, y=self.centre[0], x=self.centre[1]) for z in (0, 255)]
        (folder / "umbilicus.json").write_text(json.dumps(dict(control_points=points)))
        paths = dict(surface="surface.zarr", lasagna="paper.lasagna.json", umbilicus="umbilicus.json")
        paths["ct"] = "scan.zarr/0"
        paths = {k: (folder / v).as_posix() for k, v in paths.items()}
        entry = dict(paths, name="paper", volume="1", voxel_size_um=9.4)
        (folder / "paper.json").write_text(json.dumps(entry))

    def winding(self, points):
        return wound(points, self.centre, self.spacing, self.sense)

    def turn(self, points):
        """Share of the turn made since the winding began."""
        return np.hypot(points[..., 1] - self.centre[0], points[..., 2] - self.centre[1]) / self.spacing - (
            self.winding(points)
        )


@pytest.fixture(scope="session")
def paper(tmp_path_factory):
    return Paper(tmp_path_factory.mktemp("paper"), holes=0.15)


@pytest.fixture(scope="session")
def mirrored(tmp_path_factory):
    return Paper(tmp_path_factory.mktemp("mirrored"), sense="ACW", holes=0.05, windings=12)
