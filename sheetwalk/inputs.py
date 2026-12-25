"""Everything villa's spiral fit asks for, written in one folder:

winding_inference/       the counted rays
relative_windings.json   rows of numbered points from the axis outward
same_windings.json       strips of points along the sheets
outer_shell/             a closed surface where the outermost counted winding runs (tifxyz)
umbilicus.json           the axis of the scroll
spiral-inputs.json       the input manifest, with the sense of the spiral and the winding count

The Lasagna arrays are the only thing to download beside it, see `fetch_lasagna`.
"""

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

from . import rows, shell, umbilicus
from .volumes import WORKERS, read_file

STEP = 20.0  # voxels between the points of the shell
RAYS = "winding_inference"
HOME = "https://github.com/musicowololo-source/sheetwalk/"  # the UUID of a surface is made from this and its name


def write(scroll, out, z_range=None, log=print):
    """Add rows, shell, axis and manifest to the store in `out`. Returns the winding count."""
    out = Path(out)
    where = out / RAYS, scroll.axis, z_range or (0, scroll.shape[0])
    log("{} rows with {} numbered points".format(*rows.write(rows.rows(*where), out / "relative_windings.json")))
    log("{} strips with {} points".format(*rows.write(rows.strips(*where), out / "same_windings.json")))
    count, z, radius, top = shell.shell(out / RAYS, scroll.axis, z_range)
    facts = json.loads((out / RAYS / "manifest.json").read_text())["numbering"]
    sense = facts["spiral_outward_sense"]
    write_surface(
        out / "outer_shell",
        surface(z, radius, scroll.axis, sense),
        f"{scroll.name}_outer_shell",
        voxel=scroll.facts.get("voxel_size_um"),
    )
    umbilicus.write_axis(scroll.axis, out / "umbilicus.json")
    lasagna = scroll.sources["lasagna"]
    manifest = dict(
        schema_version=1,
        volume_uuid=str(scroll.facts.get("volume", scroll.name)),
        scroll=dict(
            name=scroll.name,
            voxel_size_um=scroll.facts.get("voxel_size_um"),
            base_shape_zyx=list(scroll.shape),
            spiral_outward_sense=sense,
            num_windings=count,
        ),
        umbilicus=dict(path="umbilicus.json", coordinate_scale=1),
        lasagna=dict(manifest=f"lasagna/{lasagna.rsplit('/', 1)[1]}", original_url=lasagna),
        winding_inference=RAYS,
    )
    (out / "spiral-inputs.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return count


def facts(out):
    """What was found out about the scroll: spiral_outward_sense, num_windings and the like."""
    return json.loads((Path(out) / "spiral-inputs.json").read_text())["scroll"]


def surface(z, radius, axis, sense):
    """Points z, y, x of the shell on a grid with rows along z and columns around the axis."""
    rows = np.arange(z[0], z[-1] + 1, STEP)
    columns = int(np.ceil(2 * np.pi * np.nanmedian(radius) / STEP))
    turn = np.linspace(0, 1, columns + 1)
    middle = (np.arange(radius.shape[1]) + 0.5) / radius.shape[1]
    around = np.array([np.interp(turn, middle, r, period=1) for r in radius])
    r = np.stack([np.interp(rows, z, c) for c in around.T], 1)
    centre = axis(rows)
    angle = 2 * np.pi * turn
    y = centre[:, :1] + r * np.sin(angle)
    x = centre[:, 1:] + r * np.cos(angle) * (1 if sense == "CW" else -1)
    return np.stack([np.repeat(rows[:, None], columns + 1, 1), y, x], -1)


def area(points):
    """The area of a surface in square voxels: of all squares of its grid whose four corners are known."""
    one, other = points[1:, 1:] - points[:-1, :-1], points[1:, :-1] - points[:-1, 1:]
    return float(np.nansum(np.linalg.norm(np.cross(one, other), axis=-1))) / 2


def scan(facts):
    """Which scan a surface lies in, for its description in the words of VC3D and villa's object store.

    facts: what is known of the scroll, as in the catalog
    volume_uuid is the number of the scan on the data server. scale_factor is what a coordinate of the scan has to be
    multiplied by to give one of ours: 1, or 0.25 where the predictions were made on level 2 of a finer scan. Both
    let VC3D refuse a surface when another scan is open. Patches and shell go without: the spiral fit takes its
    volume from the manifest, and that counts in our voxels.
    """
    level = facts.get("ct", "").rsplit("/", 1)[-1]
    known = {"volume_uuid": str(facts["volume"])} if "volume" in facts else {}
    return known | ({"scale_factor": 1 / 2 ** int(level)} if level.isdecimal() else {})


def write_surface(folder, points, name, step=STEP, voxel=None, about=None, **more):
    """A tifxyz folder: one image per coordinate, and its description. Returns the area in cm2, 0 if not known.

    name: a name that no other surface has, with the scroll in it. Its UUID is made from this, so it stays the same
    step: voxels between neighbouring points
    voxel: size of a voxel in um
    about: more facts for the description
    more: other images with one value per point, by their names
    """
    size = dict(area_vx2=area(points))
    if voxel:
        size["area_cm2"] = size["area_vx2"] * (voxel / 1e4) ** 2
    folder.mkdir(parents=True, exist_ok=True)
    points = np.where(np.isfinite(points).all(-1, keepdims=True), points, -1).astype(np.float32)
    found = points[(points > 0).all(-1)]
    for k, axis in enumerate("zyx"):
        tifffile.imwrite(folder / f"{axis}.tif", points[..., k], compression=None)
    for key, image in more.items():
        tifffile.imwrite(folder / f"{key}.tif", image, compression=None)
    meta = dict(
        format="tifxyz",
        type="seg",
        uuid=str(uuid.uuid5(uuid.NAMESPACE_URL, HOME + name)),
        name=name,
        scale=[1 / step, 1 / step],
        bbox=[found.min(0)[::-1].tolist(), found.max(0)[::-1].tolist()],
        **size,
        **(about or {}),
    )
    (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return size.get("area_cm2", 0)


def read_surface(folder):
    """Points z, y, x of a tifxyz folder, NaN where it has none, and the voxels between neighbouring points."""
    points = np.stack([tifffile.imread(folder / f"{axis}.tif") for axis in "zyx"], -1)
    points[(points <= 0).any(-1)] = np.nan
    return points, 1 / json.loads((folder / "meta.json").read_text())["scale"][0]


def fetch_lasagna(scroll, out, z_range=None, margin=220, log=print):
    """Copy the Lasagna arrays, or the part of them a fit of z_range reads, to out/lasagna."""
    source = scroll.sources["lasagna"]
    base, name = source.rsplit("/", 1)
    folder = Path(out) / "lasagna"
    folder.mkdir(parents=True, exist_ok=True)
    text = read_file(source)
    (folder / name).write_bytes(text)
    jobs = []
    for key, array in scroll.fields.items():
        root = folder / json.loads(text)["groups"][key]["zarr"]
        root.mkdir(parents=True, exist_ok=True)
        (root / ".zarray").write_bytes(read_file(f"{array.root}/.zarray"))
        grid, height = array.grid(), array.chunks[0] * scroll.scale
        lo, hi = 0, grid[0]
        if z_range:
            lo = max(0, int((z_range[0] - margin) // height))
            hi = min(grid[0], int((z_range[1] + margin) // height) + 1)
        jobs += [(array, root, (i, j, k)) for i in range(lo, hi) for j in range(grid[1]) for k in range(grid[2])]

    def copy(job):
        array, root, index = job
        part = array.separator.join(map(str, index))
        if (root / part).exists():
            return (root / part).stat().st_size
        data = read_file(f"{array.root}/{part}")
        if data is None:
            return 0
        (root / part).parent.mkdir(parents=True, exist_ok=True)
        (root / part).write_bytes(data)
        return len(data)

    with ThreadPoolExecutor(WORKERS) as pool:
        size = sum(pool.map(copy, jobs))
    log(f"{len(jobs)} chunks, {size / 1e9:.1f} GB in {folder}")
