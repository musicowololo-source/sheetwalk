"""Work out FORMULA of sheetwalk/confidence.py from what people traced.

Every point of a patch or fibre that lies on an unrolled winding is there on the right one or on a
wrong one, see surfaces.py. This looks at the two signs of sheetwalk/confidence.py around it, and
fits the chance of being right to them (logistic regression, patches and fibres count the same).

    python bench/confidence.py OUT

OUT holds unrolled windings of PHerc. Paris 4. Only the slices on which the weights of the count
were chosen, too, are looked at.
"""

import sys
from pathlib import Path

import numpy as np
from rows import TUNED
from scipy.optimize import minimize
from surfaces import Unrolled, judged, some, vertices
from traced import fibres, patches

from sheetwalk import confidence, store
from sheetwalk.inputs import RAYS, facts
from sheetwalk.unroll import BEYOND, FOLDER
from sheetwalk.volumes import Axis


def signs(ours, evidence, z_range):
    """Firmness and share at the vertices of all windings, in the order of `ours`."""
    parts = []
    for number, points, _ in ours.parts(*z_range):
        step = np.nanmedian(np.linalg.norm(np.diff(points, axis=1), axis=-1))
        _, across, turns, good = vertices(points, ours.axis, ours.sense)
        if not good.any():
            continue
        seen, running = np.zeros(points.shape), number + turns - np.round(np.median(turns) - 0.5)
        winding = np.round(running - evidence.turns(points[good]))
        seen[good] = evidence(points[good], across, winding, step)
        parts.append(np.stack(confidence.signs(seen, step), -1)[good])
    return np.concatenate(parts)


def main():
    out = Path(sys.argv[1])
    axis, sense = Axis.read(out / "umbilicus.json"), facts(out)["spiral_outward_sense"]
    ours = Unrolled(out / FOLDER, axis, sense)
    z_range = low, high = max(ours.z_range[0], TUNED[0]), min(ours.z_range[1], TUNED[1])
    evidence = confidence.Evidence(store.read(out / RAYS, (low - BEYOND, high + BEYOND)), axis, sense)
    surfaces, about = ours(*z_range), signs(ours, evidence, z_range)
    found = [vertices(m, axis, sense)[:3:2] for m in patches(z_range) if min(m.shape[:2]) > 1]
    group = np.repeat(np.arange(len(found)), [len(p) for p, _ in found])
    points, turns = (np.concatenate(part) for part in zip(*found))
    k = np.flatnonzero((points[:, 0] >= z_range[0]) & (points[:, 0] < z_range[1]))
    k = k[some(len(k))]
    x, answers, weights = [], [], []
    for name, (group, points, turns) in dict(
        patches=(group[k], points[k], turns[k]), fibres=fibres(axis, z_range)
    ).items():
        across, running, i = surfaces.nearest(points)
        right, asked = judged(across, np.round(running - turns), group)
        firmness, share = about[i[asked]].T
        print(f"{name}: {asked.sum()} points, {right[asked].mean():.1%} right")
        x.append(np.stack([np.ones(asked.sum()), firmness**2, share], 1))
        answers.append(right[asked])
        weights.append(np.full(asked.sum(), 0.5 / asked.sum()))
    x, answers, weights = (np.concatenate(v) for v in (x, answers, weights))

    def surprise(formula):
        level = x @ formula * np.where(answers, 1, -1)
        slope = -np.where(answers, 1, -1) * weights / (1 + np.exp(level))
        return (weights * np.logaddexp(0, -level)).sum(), x.T @ slope

    formula = minimize(surprise, np.zeros(3), jac=True).x
    print("FORMULA = (" + ", ".join(f"{v:.2f}" for v in formula) + ")")


if __name__ == "__main__":
    main()
