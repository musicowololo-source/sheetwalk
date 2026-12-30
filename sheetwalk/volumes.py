"""Read the published volumes of a scroll, and keep a sliding z window of them in memory."""

import ctypes
import json
import mmap
import os
import platform
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numcodecs
import numpy as np
import urllib3

from .kernels import BRICK, BRICK_BYTES, Fields, Mask, pack_bricks

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
WORKERS = 64
NOWHERE = 2**64 - 1  # in the table of a shard: this chunk is empty


def _http():
    ca = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    options = dict(
        maxsize=WORKERS,
        ca_certs=ca,
        timeout=urllib3.Timeout(connect=20, read=60),
        retries=urllib3.Retry(8, backoff_factor=0.5, status_forcelist=(500, 502, 503, 504)),
    )
    return urllib3.ProxyManager(proxy, **options) if proxy else urllib3.PoolManager(**options)


_pool = None
_pool_lock = threading.Lock()


def read_file(path):
    """The bytes of a URL or local file, or None if it does not exist."""
    global _pool
    if not str(path).startswith(("http://", "https://")):
        try:
            return Path(path).read_bytes()
        except FileNotFoundError:
            return None
    with _pool_lock:
        _pool = _pool or _http()
    answer = _pool.request("GET", path)
    if answer.status == 404:
        return None
    if answer.status != 200:
        # never take a refused request for an empty chunk
        raise OSError(f"HTTP {answer.status} for {path}")
    return answer.data


class Zarr:
    """Chunks of one zarr v2 array, from a URL or a local folder."""

    def __init__(self, root):
        self.root = str(root).rstrip("/")
        header = read_file(f"{self.root}/.zarray")
        if header is None:
            raise FileNotFoundError(f"no zarr v2 array at {self.root}")
        header = json.loads(header)
        self.shape = tuple(header["shape"])
        self.chunks = tuple(header["chunks"])
        self.dtype = np.dtype(header["dtype"])
        self.separator = header.get("dimension_separator", ".")
        self.codec = header["compressor"] and numcodecs.get_codec(header["compressor"])
        if header.get("filters") or header.get("order", "C") != "C":
            raise ValueError(f"unsupported zarr layout at {self.root}")
        self.bytes = 0

    def chunk(self, *index):
        """One full-size chunk, or None where the volume is empty."""
        raw = read_file(f"{self.root}/{self.separator.join(map(str, index))}")
        if raw is None:
            return None
        self.bytes += len(raw)
        data = self.codec.decode(raw) if self.codec else raw
        return np.frombuffer(data, self.dtype).reshape(self.chunks)

    def grid(self):
        return tuple(-(-n // c) for n, c in zip(self.shape, self.chunks))


class Shards:
    """The same for a zarr v3 array in shards with the codec vc-delta3d, from a URL (needs version 0.3 of it or later)."""

    def __init__(self, root):
        from vc_delta3d import Delta3D

        self.root, self.codec = root.rstrip("/"), Delta3D()
        header = json.loads(read_file(f"{self.root}/zarr.json"))
        shards = header["codecs"][0]["configuration"]
        self.shape, self.chunks = tuple(header["shape"]), tuple(shards["chunk_shape"])
        self.dtype = np.dtype(header["data_type"])
        self.side = tuple(a // b for a, b in zip(header["chunk_grid"]["configuration"]["chunk_shape"], self.chunks))
        self.tables, self.locks, self.lock = {}, {}, threading.Lock()

    def grid(self):
        return tuple(-(-n // c) for n, c in zip(self.shape, self.chunks))

    def _part(self, shard, span):
        address = f"{self.root}/c/{'/'.join(map(str, shard))}"
        answer = _pool.request("GET", address, headers={"Range": f"bytes={span}"})
        if answer.status == 404:
            return None
        if answer.status != 206:
            raise OSError(f"HTTP {answer.status} for {address}")
        return answer.data

    def chunk(self, *index):
        shard = tuple(i // n for i, n in zip(index, self.side))
        with self.lock:
            own = self.locks.setdefault(shard, threading.Lock())
        with own:  # only who needs the same table waits for it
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


def catalog():
    """The scrolls whose public volumes sheetwalk knows by name."""
    return json.loads((Path(__file__).parent / "scrolls.json").read_text())


class Axis:
    """The umbilicus: y, x of the scroll's axis at any height, straight between its points."""

    def __init__(self, points):
        self.points = np.asarray(points, float)  # rows of z, y, x, sorted by z

    @classmethod
    def read(cls, path, scale=1):
        """From a file of control points, with `scale` of its voxels per voxel here."""
        points = json.loads(read_file(path))["control_points"]
        return cls(np.array(sorted((p["z"], p["y"], p["x"]) for p in points), float) / scale)

    def __call__(self, z):
        return np.stack([np.interp(z, self.points[:, 0], self.points[:, i]) for i in (1, 2)], -1)


class Scroll:
    """The volumes of one scroll that sheetwalk reads. Paths may be URLs or local folders.

    surface:   binary surface prediction, a zarr array (its voxels are the output's frame)
    lasagna:   the *.lasagna.json manifest beside the grad_mag, nx and ny arrays
    umbilicus: control points of the scroll's axis, optional, with `umbilicus_scale` of its
               voxels per voxel of the surface prediction
    """

    def __init__(self, name, surface, lasagna, umbilicus=None, umbilicus_scale=1, **facts):
        self.name, self.facts = name, facts
        self.sources = dict(surface=surface, lasagna=lasagna, umbilicus=umbilicus)
        self.surface = Zarr(surface)
        self.shape = self.surface.shape
        text = read_file(lasagna)
        if text is None:
            raise FileNotFoundError(lasagna)
        manifest = json.loads(text)
        # the Lasagna levels count from the finest scan, the mask may be a coarser level of it
        base = manifest.get("base_shape_zyx") or self.shape
        ratio = round(base[0] / self.shape[0])
        self.fields = {}
        for key in ("grad_mag", "nx", "ny"):
            group = manifest["groups"][key]
            self.fields[key] = Zarr(f"{lasagna.rsplit('/', 1)[0]}/{group['zarr']}")
            self.scale = 2 ** group["scaledown"] / ratio
        self.axis = Axis.read(umbilicus, umbilicus_scale) if umbilicus else None

    @classmethod
    def named(cls, name):
        entry = dict(catalog()[name])
        paths = {k: entry.pop(k) for k in ("surface", "lasagna", "umbilicus")}
        return cls(name, **{k: v and f"{BUCKET}/{v}" for k, v in paths.items()}, **entry)


if os.name == "nt":
    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.VirtualAlloc.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong)
    _kernel.VirtualAlloc.restype = ctypes.c_void_p
    _kernel.VirtualFree.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong)
COMMIT, RESERVE, RELEASE, READ_WRITE = 0x1000, 0x2000, 0x8000, 0x04  # what Windows calls them
# Python has a name for it only since 3.13
LAZY = getattr(mmap, "MAP_NORESERVE", 0x4000 if platform.system() == "Linux" else None)


def _windows_memory(address, size, how):
    found = _kernel.VirtualAlloc(address, size, how, READ_WRITE)
    if not found:
        raise MemoryError(f"Windows has no {size / 1e9:.1f} GB left: {ctypes.WinError(ctypes.get_last_error())}")
    return found


def _use(array, first, last):
    """Before rows of an `_untouched` array are written: Windows wants to be told, others see it by themselves."""
    if os.name == "nt" and first < last:
        _windows_memory(array.ctypes.data + first * array.strides[0], (last - first) * array.strides[0], COMMIT)


def _untouched(shape):
    """A uint8 array that takes memory only where it is written, however large it is. See `_use`."""
    size = int(np.prod(shape, dtype=np.int64))
    if os.name == "nt" and size:
        address = _windows_memory(None, size, RESERVE)
        room = (ctypes.c_uint8 * size).from_address(address)
        weakref.finalize(room, _kernel.VirtualFree, address, 0, RELEASE).atexit = False
        return np.frombuffer(room, np.uint8).reshape(shape)
    if LAZY is None or not size:
        return np.empty(shape, np.uint8)
    flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | LAZY
    return np.frombuffer(mmap.mmap(-1, size, flags=flags), np.uint8).reshape(shape)


class Ring:
    """Sparse chunks of one or more volumes for a z range that only moves up.

    `index` is a ring along z that tells in which row of the `data` arrays a chunk lies,
    -1 where the volume is empty. Rows of dropped layers are used again.
    """

    def __init__(self, layers, plane, shapes):
        self.index = np.full((layers, *plane), -1, np.int32)
        # sized for a full volume, which papyrus never fills
        self.data = [_untouched((self.index.size, *shape)) for shape in shapes]
        self.free, self.next = [], 0
        self.held = set()
        self.lock = threading.Lock()

    def drop_below(self, layer):
        for old in [i for i in self.held if i < layer]:
            rows = self.index[old % len(self.index)]
            self.free += rows[rows >= 0].tolist()
            rows[:] = -1
            self.held.remove(old)

    def rows(self, count):
        """Row numbers for `count` new chunks."""
        with self.lock:
            out = [self.free.pop() for _ in range(min(count, len(self.free)))]
            more = count - len(out)
            out += range(self.next, self.next + more)
            for data in self.data:
                _use(data, self.next, self.next + more)
            self.next += more
        return out


def load_bricks(surface, ring, job):
    """Put one chunk i, j, k of a surface prediction into a ring, cut in bricks of one bit per voxel."""
    chunk = surface.chunk(*job)
    if chunk is None or not chunk.any():
        return
    packed, used = pack_bricks(chunk)
    rows = ring.rows(int(used.sum()))
    ring.data[0][rows] = packed[used]
    place = np.full(len(used), -1, np.int32)
    place[used] = rows
    n = [c // BRICK for c in chunk.shape]
    for a, layer in enumerate(place.reshape(n)):
        z, y, x = job[0] * n[0] + a, job[1] * n[1], job[2] * n[2]
        room = ring.index[z % len(ring.index)][y : y + n[1], x : x + n[2]]
        room[:] = layer[: room.shape[0], : room.shape[1]]


class Window:
    """A sliding z window of one scroll, or of one tile of its plane, for the kernels.

    The surface mask is cut in 64-voxel bricks of one bit per voxel, the Lasagna fields stay
    in their own chunks. The next layers can be fetched while the current ones are in use.
    """

    def __init__(self, scroll, height, box=None, only=None):
        """height: voxels along z held at the same time; box: y0, y1, x0, x1 to hold;
        only: "surface" or "fields" to do without the other."""
        self.scroll, (mask, field), self.only = scroll, (scroll.surface, scroll.fields["nx"]), only
        self.box = box or (0, mask.shape[1], 0, mask.shape[2])
        if any(c % BRICK for c in mask.chunks) or len(set(field.chunks)) > 1:
            raise ValueError(f"unsupported chunks: surface {mask.chunks}, fields {field.chunks}")
        self.field_layer = int(field.chunks[0] * scroll.scale)  # voxels in z per field chunk
        # the mask has to reach one brick beyond the field chunks, see _occupied
        span = height + 2 * (self.field_layer + BRICK)
        layers = (-(-span // mask.chunks[0]) + 1) * mask.chunks[0] // BRICK
        plane = [-(-n // BRICK) for n in mask.shape[1:]]
        self.bricks = Ring(layers, plane, [(BRICK_BYTES,)])
        self.fields = Ring(-(-height // self.field_layer) + 2, field.grid()[1:], [field.chunks] * 3)

    def load(self, lo, hi, keep=None):
        """Make [lo, hi) readable; what lies below `keep` (default lo) is given up."""
        s, c, top = self.scroll, self.scroll.surface.chunks[0], self.scroll.shape[0]
        lo, hi = max(0, int(lo)), min(top, int(hi))
        keep = lo if keep is None else max(0, int(keep))
        self.bricks.drop_below(keep // c * c // BRICK)
        self.fields.drop_below(keep // self.field_layer)
        layers = range(lo // self.field_layer, -(-hi // self.field_layer))
        new = [i for i in layers if i not in self.fields.held]
        if not new:
            return
        z0 = max(0, new[0] * self.field_layer - BRICK)
        z1 = min(top, (new[-1] + 1) * self.field_layer + BRICK)
        with ThreadPoolExecutor(WORKERS) as pool:
            jobs = []
            for i in range(z0 // c, -(-z1 // c)) if self.only != "fields" else ():
                if i * c // BRICK not in self.bricks.held:
                    self.bricks.held |= set(range(i * c // BRICK, (i + 1) * c // BRICK))
                    jobs += [(i, j, k) for j, k in self._in_box(s.surface, 1)]
            list(pool.map(partial(load_bricks, s.surface, self.bricks), jobs))
            jobs = [(i, j, k) for i in new for j, k in self._occupied(i)] if self.only != "surface" else []
            self.fields.held |= set(new)
            for ring in (self.bricks, self.fields):
                assert not ring.held or max(ring.held) - min(ring.held) < len(ring.index), "window too small"
            list(pool.map(self._load_field, zip(jobs, self.fields.rows(len(jobs)))))

    def _in_box(self, array, scale):
        """Chunk columns of an array that meet the box."""
        ranges = [
            range(int(a / scale // c), min(-int(-b / scale // c), n))
            for a, b, c, n in zip(self.box[::2], self.box[1::2], array.chunks[1:], array.grid()[1:])
        ]
        return [(j, k) for j in ranges[0] for k in ranges[1]]

    def _occupied(self, layer):
        """Field chunks of one layer with papyrus in them or right beside them."""
        if self.only == "fields":
            return self._in_box(self.scroll.fields["nx"], self.scroll.scale)
        index, size = self.bricks.index, self.field_layer
        z0, z1 = layer * size // BRICK - 1, -(-(layer + 1) * size // BRICK) + 1
        z1 = min(z1, -(-self.scroll.shape[0] // BRICK))
        used = (index[[z % len(index) for z in range(max(0, z0), z1)]] >= 0).any(0)
        return [
            (j, k)
            for j, k in self._in_box(self.scroll.fields["nx"], self.scroll.scale)
            if used[
                max(0, j * size // BRICK - 1) : -(-(j + 1) * size // BRICK) + 1,
                max(0, k * size // BRICK - 1) : -(-(k + 1) * size // BRICK) + 1,
            ].any()
        ]

    def _load_field(self, job):
        (i, j, k), row = job
        for key, data in zip(("grad_mag", "nx", "ny"), self.fields.data):
            chunk = self.scroll.fields[key].chunk(i, j, k)
            data[row] = 0 if chunk is None else chunk
        self.fields.index[i % len(self.fields.index), j, k] = row

    def view(self, lo, hi):
        """What the kernels may read once [lo, hi) is loaded."""
        lo, hi = max(0, int(lo)), min(self.scroll.shape[0], int(hi))
        return (
            Mask(self.bricks.data[0], self.bricks.index, lo, hi),
            Fields(*self.fields.data, self.fields.index, lo, hi, self.scroll.scale),
        )


def walk(window, parts, reach):
    """Every part in turn with the window loaded around it; the next is fetched while one is worked on.

    reach: gives the z range that a part needs
    """
    with ThreadPoolExecutor(1) as loader:
        ready = None
        for part, following in zip(parts, parts[1:] + [None]):
            lo, hi = reach(part)
            (ready or loader.submit(window.load, lo, hi)).result()
            near = following is not None and reach(following)[0] <= hi
            ready = loader.submit(window.load, *reach(following), keep=lo) if near else None
            yield part, window.view(lo, hi)
