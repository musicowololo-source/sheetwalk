"""Go through a scroll slab by slab, then number everything: a store of winding-numbered rays."""

import dataclasses
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import __version__, decide, kernels, links, numbering, orient, store
from .volumes import Window


@dataclasses.dataclass(frozen=True)
class Settings:
    """Distances are in voxels of the surface prediction (about 9 micrometres)."""

    # rays
    rays: int = 7  # parallel rays per seed: the middle one and a ring
    radius: float = 10.0  # of that ring
    reach: float = 192.0  # how far a ray goes on each side of its seed
    min_votes: int = 5  # rays that must meet a sheet for it to count
    tolerance: float = 2.5  # half width of the window in which they must meet it
    # sideways walk
    directions: int = 8
    steps: int = 24
    stride: float = 12.0
    snap: float = 3.5  # largest jump back onto a mask sheet after a step
    patience: int = 4  # steps in a row a sheet may be missing from the mask
    # links along a ray
    doubt: float = 4.0  # weight of the walk's disagreement against the density
    max_score: float = 1.5  # a link is one winding below this score
    min_density: float = 0.6  # and above this share of one winding's density
    min_walked: int = 40  # steps on which both sheets must have been seen
    unit: float = 1.11  # density over one winding, used where a slab cannot be calibrated
    # links along a sheet, from ray to ray
    link_reach: float = 70.0  # largest distance of two linked crossings
    link_nearest: int = 30  # crossings looked at around the first, middle and last of a piece
    link_stride: float = 8.0
    link_snap: float = 3.0
    link_patience: int = 3
    link_steps: int = 60
    link_tolerance: float = 3.0  # how close to a crossing the walk must arrive
    # work
    slab: int = 192  # z step
    salt: int = 0  # changes which voxel of a brick becomes the seed

    def probe(self):
        return kernels.Probe(**{k: getattr(self, k) for k in kernels.Probe._fields})

    @property
    def margin(self):
        """Voxels around a slab that rays and walks may reach."""
        return int(self.steps * self.stride) + 32

    @property
    def side_margin(self):
        return int(self.steps * self.stride + self.reach) + 32


def trace_slab(scroll, view, z0, z1, settings, unit, box=None):
    """Pieces of rays for the seeds in [z0, z1). `unit` is the fallback density of one winding."""
    mask, fields = view
    seeds = kernels.pick_seeds(mask, z0, z1, settings.salt)
    seeds = seeds[seeds[:, 0] >= 0]
    if box:
        y0, y1, x0, x1 = box
        inside = (seeds[:, 1] >= y0) & (seeds[:, 1] < y1) & (seeds[:, 2] >= x0) & (seeds[:, 2] < x1)
        seeds = seeds[inside]
    normals = kernels.normals_at(fields, seeds.astype(float))
    length = np.linalg.norm(normals, axis=1)
    seeds, normals = seeds[length > 0.9], (normals[length > 0.9].T / length[length > 0.9]).T
    normals *= orient.outward(seeds, normals, scroll.axis)[:, None]
    back = orient.reach_back(seeds, normals, scroll.axis, settings.reach)
    sheets, turns, votes, count = kernels.trace(mask, fields, seeds, normals, back, settings.probe())
    m = decide.measure(turns, votes, count)
    middle = np.nan_to_num(sheets[:, :-1] + sheets[:, 1:]) / 2
    points = seeds[:, None, 1:] + middle[..., None] * normals[:, None, 1:]
    local, unit, sure = decide.winding_unit(m, points, unit)
    steps, score = decide.link_steps(m, local, settings)
    rays = decide.chains(sheets, count, steps, score, m["density"] / local)
    rays.update(origin=seeds[rays["seed"]].astype(np.float32), step=normals[rays["seed"]].astype(np.float32))
    found = int(m["link"].sum())
    report = dict(
        z=[int(z0), int(z1)],
        seeds=len(seeds),
        pieces=len(rays["origin"]),
        crossings=len(rays["t"]),
        accepted=round(float((steps > 0).sum() / max(found, 1)), 4),
        unit=round(unit, 4),
        units=np.quantile(local[m["link"]], (0.05, 0.95)).round(3).tolist() if found else [],
        calibration_links=sure,
    )
    return rays, report


def link_slab(view, rays, others, settings):
    """Links along sheets among the pieces of one slab, and from them to earlier shards.

    others: name of an earlier shard -> its pieces. Returns arrays for the work file.
    """
    i, j, votes = links.sheet_links(view, rays, settings)
    out = dict(i=i, j=j, votes=votes, others=np.array(list(others), dtype=str))
    points = links.positions(rays)[0]
    lo, hi = (points.min(0), points.max(0)) if len(points) else (np.zeros(3), np.zeros(3))
    for number, pieces in enumerate(others.values()):
        p, ray = links.positions(pieces)
        near = ((p > lo - settings.link_reach) & (p < hi + settings.link_reach)).all(1)
        keep = np.bincount(ray[near], minlength=len(pieces["origin"])) > 0
        close, crossing = links.select(pieces, keep)
        both = links.join([close, rays])
        i, j, votes = links.sheet_links(view, both, settings, first_new=len(close["origin"]))
        # one end in the earlier shard, the other one here
        a, b = np.minimum(i, j), np.maximum(i, j)
        across = (a < len(crossing)) & (b >= len(crossing))
        out[f"i{number}"] = crossing[a[across]]
        out[f"j{number}"] = b[across] - len(crossing)
        out[f"votes{number}"] = votes[across]
    return out


def tiles(shape, count):
    """Cut the plane in count x count boxes whose edges fall on bricks."""
    cuts = [[round(n * i / count / 64) * 64 for i in range(count)] + [n] for n in shape[1:]]
    return [(y0, y1, x0, x1) for y0, y1 in zip(cuts[0], cuts[0][1:]) for x0, x1 in zip(cuts[1], cuts[1][1:])]


def generate(
    scroll, out, z_range=None, settings=Settings(), split=None, keep=False, recounts=numbering.RECOUNTS, log=print
):
    """Write a store for `scroll` in folder `out`. A stopped run goes on where it was."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s, top = settings, scroll.shape[0]
    z0, z1 = z_range or (0, top)
    # slabs start at multiples of the step, so that a part of a scroll gives the same rays
    starts = range(int(z0) // s.slab * s.slab, min(int(z1), top), s.slab)
    split = split or (1 if max(scroll.shape[1:]) <= 8500 else 2)
    boxes = tiles(scroll.shape, split) if split > 1 else [None]
    started = time.time()
    names = {
        (tile, z): f"shard_{z:05d}" + (f"_{tile}" if split > 1 else "") for tile in range(len(boxes)) for z in starts
    }
    for tile, box in enumerate(boxes):
        wide = box and tuple(
            min(max(q + e * s.side_margin, 0), n)
            for q, e, n in zip(box, (-1, 1, -1, 1), np.repeat(scroll.shape[1:], 2).tolist())
        )
        _trace_tile(scroll, out, starts, s, tile, box, wide, names, log)
    facts = numbering.number(scroll, out, sorted(names.values()), recounts, log)
    extra = dict(
        generator=dict(name="sheetwalk", version=__version__, settings=dataclasses.asdict(s)),
        scroll=dict(name=scroll.name, shape_zyx=list(scroll.shape), sources=scroll.sources, **scroll.facts),
        numbering=facts,
        slabs=[json.loads((out / name / "report.json").read_text()) for name in names.values()],
        elapsed_seconds=round(time.time() - started, 1),
    )
    filled = [n for n in names.values() if (out / n / "crossing_t.npy").exists()]
    manifest = store.write_manifest(out, filled, extra)
    log(f"{manifest['num_rays']} rays, {manifest['num_crossings']} crossings in {out}")
    if not keep:
        for name in names.values():
            for work in WORK:
                for file in (out / name).glob(work):
                    file.unlink()
            if name not in filled:
                (out / name).rmdir()
    return manifest


def _trace_tile(scroll, out, starts, s, tile, box, wide, names, log):
    todo = [z for z in starts if not (out / names[tile, z] / "report.json").exists()]
    if not todo:
        return
    window = Window(scroll, 2 * s.margin + 2 * s.slab, wide)
    unit = s.unit
    with ThreadPoolExecutor(1) as loader:
        reach = lambda z: (z - s.margin, z + s.slab + s.margin)
        ready = loader.submit(window.load, *reach(todo[0]))
        for z, following in zip(todo, todo[1:] + [None]):
            t0 = time.time()
            ready.result()
            waited = time.time() - t0
            # fetch the next slab while this one is computed, if both fit in the window
            near = following is not None and following - z <= s.slab
            if near:
                ready = loader.submit(window.load, *reach(following), keep=z - s.margin)
            view = window.view(*reach(z))
            rays, report = trace_slab(scroll, view, z, min(z + s.slab, scroll.shape[0]), s, unit, box)
            unit = report["unit"]
            earlier = [(tile, z - s.slab)] + [(t, z + k * s.slab) for t in range(tile) for k in (-1, 0, 1)]
            others = {names[k]: read_pieces(out / names[k]) for k in earlier if k in names}
            linked = link_slab(view, rays, others, s)
            if following is not None and not near:
                ready = loader.submit(window.load, *reach(following))
            folder = out / names[tile, z]
            folder.mkdir(exist_ok=True)
            np.savez(folder / "work.npz", **rays, **linked)
            report.update(sheet_links=len(linked["i"]), waited=round(waited, 1), seconds=round(time.time() - t0, 1))
            (folder / "report.json").write_text(json.dumps(report))
            log(json.dumps(report))


WORK = ("work.npz", "report.json", numbering.COUNT.format("*"))
PIECES = ("origin", "step", "seed", "offsets", "t", "level", "score")


def read_pieces(folder):
    with np.load(folder / "work.npz") as work:
        return {k: work[k] for k in PIECES}
