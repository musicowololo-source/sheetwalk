"""Where the points of a published volume lie in the team's new reconstruction of the same scan.

    python bench/newscan.py move SCROLL SURFACE OUT          a tifxyz surface, taken into the new volume
    python bench/newscan.py measure SCROLL VOLUME [FILE]     how docs/new_scans.json was made

The frame of a new volume (`vctomo` in its name) is not the one of the old volume, in which the predictions, the
segments and the windings are: it begins some slices earlier or later, and its slices are a little closer together.
To measure it, blocks of 96 voxels from everywhere in the scroll are laid over each other, and one affine map is put
through their shifts. VOLUME is the name of the new volume on the data server; reading it needs `pip install vc-delta3d`.
"""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from sheetwalk import volumes
from sheetwalk.inputs import read_surface, write_surface
from sheetwalk.layers import Chunks

KNOWN = Path(__file__).parent.parent / "docs/new_scans.json"

BLOCK = 96  # voxels
BLOCKS = 90
COARSE = 5  # levels: where there is papyrus is looked up in the smallest picture of the scroll
NOWHERE = 2**64 - 1  # in the table of a shard: this chunk is empty


class Shards:
    """Chunks of one zarr v3 array in shards with the codec vc-delta3d, like `volumes.Zarr`."""

    def __init__(self, root):
        from vc_delta3d import Delta3D

        self.root, self.codec = root.rstrip("/"), Delta3D()
        header = json.loads(volumes.read_file(f"{self.root}/zarr.json"))
        shards = header["codecs"][0]["configuration"]
        self.shape, self.chunks = tuple(header["shape"]), tuple(shards["chunk_shape"])
        self.dtype = np.dtype(header["data_type"])
        self.side = tuple(a // b for a, b in zip(header["chunk_grid"]["configuration"]["chunk_shape"], self.chunks))
        self.tables, self.lock = {}, threading.Lock()

    def grid(self):
        return tuple(-(-n // c) for n, c in zip(self.shape, self.chunks))

    def _part(self, shard, span):
        address = f"{self.root}/c/{'/'.join(map(str, shard))}"
        answer = volumes._pool.request("GET", address, headers={"Range": f"bytes={span}"})
        if answer.status == 404:
            return None
        if answer.status != 206:
            raise OSError(f"HTTP {answer.status} for {address}")
        return answer.data

    def chunk(self, *index):
        shard = tuple(i // n for i, n in zip(index, self.side))
        with self.lock:
            if shard not in self.tables:
                end = self._part(shard, f"-{16 * int(np.prod(self.side)) + 4}")
                self.tables[shard] = None if end is None else np.frombuffer(end[:-4], "<u8").reshape(*self.side, 2)
        if self.tables[shard] is None:
            return None
        first, size = map(int, self.tables[shard][tuple(i % n for i, n in zip(index, self.side))])
        if first == NOWHERE:
            return None
        data = self.codec.decode(self._part(shard, f"{first}-{first + size - 1}"))
        return np.frombuffer(data, self.dtype).reshape(self.chunks)


def inside(root, level, count, rng):
    """Places all along the scroll that have papyrus around them."""
    array = volumes.Zarr(f"{root}/{level + COARSE}")
    small = Chunks(array).box([0, 0, 0], array.shape)
    places = np.argwhere(uniform_filter((small > 0).astype(np.float32), 5) > 0.99)
    parts = np.array_split(places, count)  # by height
    return np.array([rng.choice(p) for p in parts]) * 2**COARSE + 2 ** (COARSE - 1)


def shift(old, new, place, guess):
    """How far the block of the old volume at a place has moved in the new one, or None at the rim of the scan."""
    corner = place - BLOCK // 2
    a, b = (
        v.box(c.tolist(), (c + BLOCK).tolist()).astype(np.float32) for v, c in ((old, corner), (new, corner + guess))
    )
    if min((a > 0).mean(), (b > 0).mean()) < 0.7:
        return None
    hann = np.hanning(BLOCK)
    window = hann[:, None, None] * hann[:, None] * hann
    a, b = (np.fft.rfftn((v - v.mean()) * window) for v in (a, b))
    alike = np.fft.irfftn(np.conj(a) * b, s=window.shape)
    best = np.unravel_index(alike.argmax(), alike.shape)
    found = []
    for axis, i in enumerate(best):
        x, y, z = (alike[best[:axis] + ((i + k) % BLOCK,) + best[axis + 1 :]] for k in (-1, 0, 1))
        found.append((i + BLOCK // 2) % BLOCK - BLOCK // 2 + (x - z) / (2 * (x - 2 * y + z)))
    return np.array(found) + guess


def affine(places, moved):
    """The affine map through the shifts, without the blocks that disagree, and what is left over in voxels."""
    middle = places.mean(0)
    x = np.c_[places - middle, np.ones(len(places))]
    good = np.linalg.norm(moved - np.median(moved, 0), axis=1) < 15
    for _ in range(8):
        fit = np.linalg.lstsq(x[good], moved[good], rcond=None)[0]
        left = np.linalg.norm(x @ fit - moved, axis=1)
        good = left < max(0.7, 3 * np.median(left[good]))
    matrix = np.c_[np.eye(3) + fit[:3].T, fit[3] - middle @ fit[:3]]
    return matrix, left[good], good


def measure(name, volume, file=None):
    """The map from the old volume of a scroll to a new one, printed and written to a file."""
    root, level = f"{volumes.BUCKET}/{volumes.catalog()[name]['ct']}".rsplit("/", 1)
    old = Chunks(volumes.Zarr(f"{root}/{level}"))
    new = Chunks(Shards(f"{volumes.BUCKET}/{name}/volumes/{volume}/{level}"))
    places = inside(root, int(level), BLOCKS, np.random.default_rng(0))
    guess = np.zeros(3, int)
    with ThreadPoolExecutor(4) as pool:
        for some in (places[:: BLOCKS // 24], places):
            found = list(pool.map(lambda p: shift(old, new, p, guess), some))
            some = np.array([p for p, s in zip(some, found) if s is not None])
            found = np.array([s for s in found if s is not None])
            guess = np.median(found, 0).round().astype(int)
    matrix, left, good = affine(some, found)
    entry = {
        "from": volumes.catalog()[name]["volume"],
        "to": volume,
        "matrix_zyx": matrix.round(7).tolist(),
        "blocks": f"{good.sum()} of {len(some)}",
        "left_over_voxels": {
            "half below": round(float(np.median(left)), 2),
            "90 % below": round(float(np.percentile(left, 90)), 2),
        },
    }
    print(name, json.dumps(entry))
    if file:
        known = json.loads(Path(file).read_text()) if Path(file).exists() else {}
        Path(file).write_text(json.dumps(dict(sorted({**known, name: entry}.items())), indent=1) + "\n")


def move(name, surface, out, file=KNOWN):
    """Take a tifxyz surface that lies in the old volume of a scroll into its new one."""
    entry = json.loads(Path(file).read_text())[name]
    points, step = read_surface(Path(surface))
    matrix = np.array(entry["matrix_zyx"], np.float32)
    write_surface(Path(out), points @ matrix[:, :3].T + matrix[:, 3], f"{name}_{Path(out).name}", step)
    print(f"{out} lies in {entry['to']}")


if __name__ == "__main__":
    {"measure": measure, "move": move}[sys.argv[1]](*sys.argv[2:])
