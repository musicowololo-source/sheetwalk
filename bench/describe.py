"""Give the windings of an earlier version the description that `sheetwalk unroll` writes today.

    python bench/describe.py OUT

OUT is the folder made by `sheetwalk unroll`. In the meta.json of every winding the UUID becomes a canonical one, made
from the name, which stands behind it, and the scan that the winding lies in is named with its scale. Newer versions of
VC3D and villa's object store ask for this. What is there already stays as it is, and so do the surfaces.
"""

import argparse
import json
import uuid
from pathlib import Path

from sheetwalk import inputs, reading, volumes


def described(meta, name, about):
    """The description with the UUID, the name behind it, and the scan."""
    new = {}
    for key, value in meta.items():
        if key == "uuid":
            new |= dict(uuid=str(uuid.uuid5(uuid.NAMESPACE_URL, inputs.HOME + name)), name=name)
        elif key != "name":
            new[key] = value
    return new | about


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="folder made by `sheetwalk unroll`")
    out = parser.parse_args().out
    scroll = inputs.facts(out)["name"]
    about, count, changed = inputs.scan(volumes.catalog().get(scroll, {})), 0, 0
    for _, place in reading.places(out):
        file = place / "meta.json"
        old = json.loads(file.read_text())
        new = described(old, f"{scroll}_{place.name}", about)
        if new != old:
            file.write_text(json.dumps(new, indent=1) + "\n")
        count, changed = count + 1, changed + (new != old)
    print(f"{changed} of {count} descriptions are new")


if __name__ == "__main__":
    main()
