"""Move the numbers of a finished count, so that its innermost winding is number 1 at least.

    python bench/renumber.py OUT

`sheetwalk make` sees to this itself. Counts that were made before it did so have windings with
the numbers 0, -1 and so on where the core of a scroll is crushed, and `sheetwalk unroll` leaves
those out. All other numbers of such a count grow by the same.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from sheetwalk import store
from sheetwalk.inputs import RAYS
from sheetwalk.numbering import NONE, innermost


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="folder made by `sheetwalk make`")
    out = parser.parse_args().out
    manifest = json.loads((out / RAYS / "manifest.json").read_text())
    shards = [shard["name"] for shard in manifest["shards"]]
    number = np.concatenate([np.load(out / RAYS / name / "crossing_winding.npy") for name in shards])
    by = max(1 - innermost(number[number != NONE]), 0)
    print(f"all numbers grow by {by}")
    if not by:
        return
    for name in shards:
        for key in ("crossing_winding", "seed_winding"):
            file = out / RAYS / name / f"{key}.npy"
            number = np.load(file)
            np.save(file, np.where(number == NONE, NONE, number + by).astype(number.dtype))
    about = (
        "artifact_type",
        "format_version",
        "coordinate_order",
        "num_rays",
        "num_crossings",
        "shards",
        "fingerprint",
    )
    store.write_manifest(out / RAYS, shards, {k: v for k, v in manifest.items() if k not in about})
    inputs = json.loads((out / "spiral-inputs.json").read_text())
    inputs["scroll"]["num_windings"] += by
    (out / "spiral-inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")


if __name__ == "__main__":
    main()
