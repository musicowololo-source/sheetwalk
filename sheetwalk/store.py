"""The `winding_inference_crossings` store (format version 1) read by villa's spiral fit."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np

from .volumes import read_file

ARTIFACT, VERSION = "winding_inference_crossings", 1
ARRAYS = {
    "ray_origin_zyx": "<f4",
    "ray_step_zyx": "<f4",
    "seed_winding": "<i2",
    "crossing_t": "<f4",
    "crossing_level": "<i2",
    "crossing_offsets": "<i8",
}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(manifest):
    """Same digest as the official exporter: canonical JSON without the timing fields."""
    view = {
        k: v
        for k, v in manifest.items()
        if k not in ("fingerprint", "elapsed_seconds", "export_workers", "rays_per_task")
    }
    view["shards"] = [{k: v for k, v in s.items() if k != "elapsed_seconds"} for s in view["shards"]]
    text = json.dumps(view, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def write_shard(root, name, rays):
    """One folder of arrays: origin, step, offsets, t, level, seed_winding.

    And up to three that the official format does not have: the winding number of every crossing, how
    firm it is in percent, and how many windings further out each recount puts it. Two crossings that
    all recounts move by the same differ by the same number of windings in all of them.
    """
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {
        "ray_origin_zyx": rays["origin"],
        "ray_step_zyx": rays["step"],
        "seed_winding": rays["seed_winding"],
        "crossing_t": rays["t"],
        "crossing_level": rays["level"],
        "crossing_offsets": rays["offsets"],
    }
    for key, dtype in ARRAYS.items():
        np.save(folder / f"{key}.npy", np.ascontiguousarray(arrays[key], dtype))
    np.save(folder / "crossing_winding.npy", rays["winding"].astype("<i2"))
    if "firmness" in rays:
        np.save(folder / "crossing_firmness.npy", rays["firmness"].astype("|u1"))
        np.save(folder / "crossing_recounts.npy", rays["recounts"].astype("|i1"))


def write_manifest(root, shards, extra):
    """Describe the finished shards; without it the store does not exist for the fitter."""
    root, entries, totals = Path(root), [], [0, 0]
    for name in shards:
        described = {}
        for key, dtype in ARRAYS.items():
            path = root / name / f"{key}.npy"
            a = np.load(path, mmap_mode="r")
            described[key] = dict(
                file=path.name, shape=list(a.shape), dtype=dtype, bytes=path.stat().st_size, sha256=_sha256(path)
            )
        rays, crossings = described["ray_origin_zyx"]["shape"][0], described["crossing_t"]["shape"][0]
        totals[0] += rays
        totals[1] += crossings
        entries.append(dict(name=name, num_rays=rays, num_crossings=crossings, arrays=described))
    manifest = dict(
        artifact_type=ARTIFACT,
        format_version=VERSION,
        coordinate_order="zyx",
        num_rays=totals[0],
        num_crossings=totals[1],
        shards=entries,
        **extra,
    )
    manifest["fingerprint"] = fingerprint(manifest)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def _array(path):
    """An array of a store, or None if it has none of this name. Local ones are read when used."""
    if str(path).startswith(("http://", "https://")):
        data = read_file(path)
        return None if data is None else np.load(BytesIO(data))
    return np.load(path, mmap_mode="r") if Path(path).exists() else None


def read(root, z_range=None):
    """All rays of a store, ours or the official one, as flat arrays. The root is a folder or a URL."""
    root = str(root).rstrip("/")
    text = read_file(f"{root}/manifest.json")
    if text is None:
        raise FileNotFoundError(f"{root}/manifest.json")
    manifest = json.loads(text)
    if manifest["artifact_type"] != ARTIFACT or manifest["format_version"] != VERSION:
        raise ValueError(f"not a {ARTIFACT} store: {root}")
    parts = {k: [] for k in ("origin", "step", "t", "level", "length", "winding", "firmness", "recounts")}
    for shard in manifest["shards"]:
        load = lambda k: _array(f"{root}/{shard['name']}/{shard['arrays'][k]['file']}")
        origin, offsets = load("ray_origin_zyx"), load("crossing_offsets")
        rays = np.arange(len(origin))
        if z_range:
            rays = np.flatnonzero((origin[:, 0] >= z_range[0]) & (origin[:, 0] < z_range[1]))
        length = np.diff(offsets)[rays]
        flat = np.repeat(offsets[:-1][rays] - np.append(0, np.cumsum(length))[:-1], length) + np.arange(length.sum())
        parts["origin"].append(origin[rays])
        parts["step"].append(load("ray_step_zyx")[rays])
        parts["t"].append(load("crossing_t")[flat])
        parts["level"].append(load("crossing_level")[flat])
        parts["length"].append(length)
        for key in ("winding", "firmness", "recounts"):  # only ours have them
            more = _array(f"{root}/{shard['name']}/crossing_{key}.npy")
            if more is not None:
                parts[key].append(more[flat])
    out = {k: np.concatenate(v) for k, v in parts.items() if v}
    out["offsets"] = np.append(0, np.cumsum(out.pop("length"))).astype(np.int64)
    out["manifest"] = manifest
    return out


def extent(root):
    """Lowest and highest z y x of the seeds in a local store, and how it was numbered."""
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    seeds = [np.load(Path(root) / shard["name"] / "ray_origin_zyx.npy", mmap_mode="r") for shard in manifest["shards"]]
    ends = np.array([(s.min(0), s.max(0)) for s in seeds if len(s)])
    return ends[:, 0].min(0), ends[:, 1].max(0), manifest["numbering"]


def outermost(root, few=100):
    """The highest number that more than a `few` crossings of a local store have.

    It lies beyond the winding count where the last windings are there on some sides only.
    """
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    found = np.zeros(1, np.int64)
    for shard in manifest["shards"]:
        winding = np.load(Path(root) / shard["name"] / "crossing_winding.npy")
        more = np.bincount(winding[winding > 0], minlength=len(found))
        more[: len(found)] += found
        found = more
    return int(np.flatnonzero(found > few)[-1]) if (found > few).any() else 0
