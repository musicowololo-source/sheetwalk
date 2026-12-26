"""Command line: sheetwalk scrolls | make | unroll | certify | read | patches | lasagna | view"""

import argparse
import json
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows has no such count of the memory
    resource = None

from . import __version__, generate, inputs, numbering, patches, reading, umbilicus, volumes
from . import certify as certificates
from . import unroll as surfaces
from . import view as pictures

LONGEST = 65500  # pixels: no JPEG can be longer


def open_scroll(name):
    """A scroll of the catalog, or one described by a JSON file with the same fields."""
    if name in volumes.catalog():
        return volumes.Scroll.named(name)
    if not name.endswith(".json"):
        sys.exit(f"unknown scroll {name}; known are {', '.join(volumes.catalog())}, or give a JSON file")
    return volumes.Scroll(**json.loads(Path(name).read_text()))


def logger():
    start = time.time()

    def log(text):
        memory = ""
        if resource:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            memory = f" {peak / (1e9 if sys.platform == 'darwin' else 1e6):5.1f} GB"
        print(f"{time.time() - start:7.0f} s{memory}  {text}", flush=True)

    return log


def scrolls(args):
    for name, entry in volumes.catalog().items():
        axis = "published" if entry["umbilicus"] else "to be found"
        print(f"{name:14s} volume {entry['volume']}, {entry['voxel_size_um']} um, umbilicus {axis}")


def make(args):
    log, out, scroll = logger(), Path(args.out), open_scroll(args.scroll)
    out.mkdir(parents=True, exist_ok=True)
    place = Path(args.umbilicus) if args.umbilicus else out / "umbilicus.json"
    if args.umbilicus or (scroll.axis is None and place.exists()):
        scroll.axis = volumes.Axis.read(place)
    elif scroll.axis is None:
        log("no published umbilicus, looking for the axis")
        scroll.axis = umbilicus.find_axis(scroll, args.z, log)[0]
        umbilicus.write_axis(scroll.axis, place)
    generate.generate(scroll, out / inputs.RAYS, args.z, keep=args.keep, recounts=args.recounts, log=log)
    count = inputs.write(scroll, out, args.z, log)
    log(f"{count} windings; inputs of the spiral fit in {out / 'spiral-inputs.json'}")


def counted(scroll, out):
    """Make sure that `make` was here, and take the axis it used."""
    if not (out / "spiral-inputs.json").exists():
        sys.exit(f"nothing counted in {out} yet, run `sheetwalk make` first")
    scroll.axis = volumes.Axis.read(out / "umbilicus.json")


def unroll(args):
    log, out, scroll = logger(), Path(args.out), open_scroll(args.scroll)
    counted(scroll, out)
    count = surfaces.unroll(scroll, out, args.z, args.windings, args.every, log)
    log(f"{count} unrolled windings in {out / surfaces.FOLDER}")


def certify(args):
    log, out, scroll = logger(), Path(args.out), open_scroll(args.scroll)
    counted(scroll, out)
    if not any((out / surfaces.FOLDER).glob("w*/z.tif")):
        sys.exit(f"no windings in {out} yet, run `sheetwalk unroll` first")
    certificates.certify(scroll, out, args.z, log)


def read(args):
    log, out, scroll = logger(), Path(args.out), open_scroll(args.scroll)
    if "ct" not in scroll.facts:
        sys.exit("the description of this scroll names no scan (key `ct`)")
    counted(scroll, out)
    pixel, looking = args.pixel or reading.PIXEL, args.ink or args.control
    ink_map = None if args.map is None else args.map or scroll.facts.get("ink_map")
    if args.map is not None and not ink_map:
        sys.exit("no 3D ink map of this scroll is known, so give the address of one: --map ZARR")
    if looking and (ink_map or (args.pixel and not args.overview)):
        sys.exit(f"--ink and --control read the scan with pixels of {reading.PIXEL} um, without --map and --pixel")
    if args.newest and not (looking and "newest" in scroll.facts):
        sys.exit("--newest goes with --ink or --control, for the scrolls that have been reconstructed anew")
    (out / "read").mkdir(exist_ok=True)
    if args.overview:
        files = {"ink": lambda number: out / "read" / f"w{number:03d}_ink.png"} if args.ink else {}
        sheets, pixel = reading.overview(scroll, out, args.windings, args.join, files, ink_map, args.pixel)
        save(sheets, "all windings", out / "read" / "overview", log, pixel, by=1)
        return
    detectors, streams = {}, 1
    if looking:
        from . import ink  # needs PyTorch, nothing else does

        networks, streams = [ink.load(name) for name in args.detector], ink.streams()
        for network in networks if args.patch else ():
            if not isinstance(network, ink.Network) or args.patch % 32:
                sys.exit("--patch takes a multiple of 32; reader-v5 and studio read only patches of their own size")
            network.patch = args.patch
        detectors["ink"] = lambda layers: 1 - sum(ink.read(n, layers, args.stride) for n in networks) / len(networks)
        if args.control:
            detectors["control"] = lambda layers: detectors["ink"](layers[::-1])
    kept, by = {}, reading.smaller(scroll, out, args.z, args.windings, pixel) if args.join else 1
    for number, drawn in reading.pictures(
        scroll, out, args.z, args.windings, detectors, ink_map, pixel, args.newest, streams
    ):
        if args.join:
            kept[number] = {name: reading.shrunk(picture, by) for name, picture in drawn.items()}
        save(drawn, f"winding {number}", out / "read" / f"w{number:03d}", log, pixel)
    if len(kept) > 1:
        file = out / "read" / f"w{min(kept):03d}-w{max(kept):03d}"
        save(reading.joined(scroll, out, kept, args.z, pixel * by), "all as one strip", file, log, pixel * by)


def save(drawn, title, file, log, pixel, by=2):
    for name, picture in drawn.items():
        reading.save(picture, f"{file}_{name}.png", pixel, name == "papyrus")
    if "ink" in drawn:
        page = reading.page(drawn["papyrus"], drawn["ink"], by)
        reading.save(page, f"{file}_page.{'jpg' if max(page.shape) < LONGEST else 'png'}", by * pixel)
    height, width = drawn["papyrus"].shape
    log(f"{title}: {width} x {height} pixels of {pixel:.1f} um")


def cut(args):
    log, out, scroll = logger(), Path(args.out), open_scroll(args.scroll)
    counted(scroll, out)
    if not any((out / surfaces.FOLDER).glob("w*/confidence.tif")):
        sys.exit(f"no windings with a confidence in {out} yet, run `sheetwalk unroll` first")
    patches.write(scroll, out, args.z, args.sure, log)


def lasagna(args):
    inputs.fetch_lasagna(open_scroll(args.scroll), args.out, args.z, log=logger())


def view(args):
    scroll, out = open_scroll(args.scroll), Path(args.out)
    if "ct" not in scroll.facts:
        sys.exit("the description of this scroll names no scan (key `ct`)")
    scroll.axis = volumes.Axis.read(out / "umbilicus.json")
    (out / "view").mkdir(exist_ok=True)
    for z in args.z:
        files = {f"z{z:05d}": pictures.section(scroll, out / inputs.RAYS, z)}
        if (out / surfaces.FOLDER).exists():
            files[f"z{z:05d}_windings"] = pictures.windings(scroll, out / surfaces.FOLDER, z)
        for angle in args.angle:
            files[f"z{z:05d}_{angle:03d}"] = pictures.strip(scroll, out / inputs.RAYS, z, angle)
        for name, picture in files.items():
            picture.save(out / "view" / f"{name}.png")
            print(out / "view" / f"{name}.png")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="sheetwalk", description="Unroll a whole Herculaneum scroll and read its ink."
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("scrolls", help="list the scrolls known by name").set_defaults(run=scrolls)

    make_ = commands.add_parser("make", help="count the windings and write all inputs of villa's spiral fit")
    make_.add_argument("--umbilicus", help="control points of the axis (default: published, else found here)")
    make_.add_argument("--keep", action="store_true", help="keep the work files (links between crossings)")
    make_.add_argument(
        "--recounts",
        type=int,
        default=numbering.RECOUNTS,
        help="times all is counted again to learn how sure it is (default %(default)s; 0 is faster, and gives no confidence)",
    )
    make_.set_defaults(run=make)

    unroll_ = commands.add_parser("unroll", help="write every counted winding as an unrolled surface (tifxyz)")
    unroll_.add_argument("--windings", nargs=2, type=int, metavar=("FROM", "TO"), help="only these (default: all)")
    unroll_.add_argument(
        "--every", type=int, default=surfaces.EVERY, help="write every n-th point, they are 6 voxels apart"
    )
    unroll_.set_defaults(run=unroll)

    certify_ = commands.add_parser(
        "certify", help="mark where the surface prediction itself says that the next winding is the next sheet"
    )
    certify_.set_defaults(run=certify)

    read_ = commands.add_parser("read", help="draw unrolled windings the way one reads them: the papyrus, and its ink")
    read_.add_argument("--windings", nargs=2, type=int, metavar=("FROM", "TO"), help="only these (default: all)")
    read_.add_argument(
        "--overview",
        action="store_true",
        help="draw only one small picture: all windings side by side, with --join as one sheet; "
        "with --map or --ink another one of the ink, for --ink from the pictures that `read --ink` made before",
    )
    read_.add_argument(
        "--join", action="store_true", help="draw them as one strip too: a line of text runs on from one to the next"
    )
    read_.add_argument("--ink", action="store_true", help="look for ink too (needs PyTorch, see the README)")
    read_.add_argument(
        "--map",
        nargs="?",
        const="",
        metavar="ZARR",
        help="show the ink of a 3D ink map of the whole scroll (default: the one published for this scroll)",
    )
    read_.add_argument(
        "--pixel",
        type=float,
        metavar="UM",
        help="size of a pixel (default: 9.4, what the detectors are made for; in the overview one for every point)",
    )
    read_.add_argument(
        "--control", action="store_true", help="and again with the layers in reverse order: what shows then is no ink"
    )
    read_.add_argument(
        "--newest",
        action="store_true",
        help="look for it in the team's newest reconstruction of the same scan (needs vc-delta3d 0.3 or later)",
    )
    read_.add_argument(
        "--detector",
        nargs="+",
        default=["argus-v3"],
        help="argus-v3 (default), reader-v4, rectina-m6, reader-v5, studio, or the file or address of other weights for them; "
        "of several the mean of what they see is drawn",
    )
    read_.add_argument(
        "--patch",
        type=int,
        metavar="PIXELS",
        help="edge of the patches that argus-v3, reader-v4 and rectina-m6 read (default: 256; 640 is much faster)",
    )
    read_.add_argument("--stride", type=int, help="pixels between the patches it reads (default: half a patch)")
    read_.set_defaults(run=read)

    cut_ = commands.add_parser("patches", help="cut the sure parts of all windings into patches for the spiral fit")
    cut_.add_argument(
        "--sure", type=int, default=patches.SURE, metavar="PERCENT", help="least confidence (default %(default)s)"
    )
    cut_.set_defaults(run=cut)

    fetch = commands.add_parser("lasagna", help="download the Lasagna arrays a fit reads")
    fetch.set_defaults(run=lasagna)

    view_ = commands.add_parser(
        "view", help="draw the counted sheets and the unrolled windings on the scan, to check them by eye"
    )
    view_.add_argument("--z", nargs="+", type=int, required=True, help="heights of the cross-sections, in voxels")
    view_.add_argument("--angle", nargs="*", type=int, default=[0, 90, 180, 270], help="directions of the strips")
    view_.set_defaults(run=view)

    made = "folder made by `make`"
    folders = (make_, "folder to write"), (unroll_, made), (certify_, made), (read_, made), (cut_, made)
    for command, folder in (*folders, (fetch, "folder to write"), (view_, made)):
        command.add_argument("scroll", help="name, see `sheetwalk scrolls`, or a JSON file with the same fields")
        command.add_argument("out", help=folder)
    for command in (make_, unroll_, certify_, read_, cut_, fetch):
        command.add_argument("--z", nargs=2, type=int, metavar=("FROM", "TO"), help="only this range of voxels")
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
