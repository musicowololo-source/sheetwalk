"""How sure the winding number of each point of an unrolled winding is.

A wrong number hardly ever comes alone: a whole stretch of a sheet was counted wrong at once.
Two things give such a stretch away. Both are seen in the crossings that lie on the surface
around a point:

- how many of them have the number of the winding
- how firm their numbers are. `numbering` counts every scroll several times with the evidence
  weighed differently by chance, and keeps for each crossing how often it moved together with
  the crossings around it

FORMULA makes a percentage of them, the chance that the winding is the right one there. It comes
from points that people traced in one zone of one scroll, see `bench/confidence.py`.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from . import links
from .numbering import NONE, angles

THICK, MOST = 4.0, 8  # voxels across a surface within which a crossing lies on it, crossings looked at per point
WIDTH = 54.0  # voxels along the surface: width of the bell in which the crossings around a point count
FORMULA = (-1.33, 2.82, 0.90)  # constant, for the firmness squared, for the share with the same number


class Evidence:
    """The crossings of a zone and their numbers, to be asked about points on surfaces."""

    def __init__(self, rays, axis, sense):
        points, _ = links.positions(rays)
        there = rays["winding"] != NONE
        self.axis, self.sense, self.points = axis, sense, points[there]
        self.tree = cKDTree(self.points, balanced_tree=False)
        self.running = rays["winding"][there] + self.turns(self.points)
        self.firmness = rays["firmness"][there] / 100

    def turns(self, points):
        """Turns since the winding on which each point lies began."""
        return angles(points, self.axis, self.sense) / (2 * np.pi)

    def __call__(self, points, normals, number, step):
        """What there is to see at each point of a surface: how many crossings lie on it there, how many of
        them have the number of the sheet at this point, and the sum of their firmness.

        step: voxels between neighbouring points of the surface
        """
        away, i = self.tree.query(points, k=MOST, distance_upper_bound=np.hypot(step / np.sqrt(2), THICK))
        none = ~np.isfinite(away)
        i[none] = 0
        across = np.abs(((self.points[i] - points[:, None]) * normals[:, None]).sum(-1))
        on = ~none & (across < THICK)
        same = np.abs(self.running[i] - (number + self.turns(points))[:, None]) < 0.5
        return np.stack([on.sum(1), (on & same).sum(1), (on * self.firmness[i]).sum(1)], -1)

    def of_winding(self, winding, field, points, normals, step):
        """The same for a grid of points on one winding, zero where it has none."""
        there = np.isfinite(points).all(-1) & np.isfinite(normals).all(-1)
        out, p = np.zeros((*there.shape, 3), np.float32), points[there].astype(float)
        # a winding goes on for a little after it has come around, there it is on the next sheet
        turns, other = self.turns(p), np.round(field.windings(p, self.axis, self.sense)) - winding
        beyond = ((other == 1) & (turns < 0.25)).astype(int) - ((other == -1) & (turns > 0.75))
        out[there] = self(p, normals[there].astype(float), winding + beyond, step)
        return out


def signs(seen, step):
    """Mean firmness of the crossings around each point of a grid, and the share with the same number.

    seen: what `Evidence` saw at each point. Both are about a half where there is next to nothing
    """
    width = WIDTH / step
    on, same, firmness = (gaussian_filter(seen[..., k], width, mode="constant") for k in range(3))
    little = 1 / (2 * np.pi * width**2)  # as much as one crossing at this very point
    return (firmness + little / 2) / (on + little), (same + little / 2) / (on + little)


def percent(seen, step):
    """The confidence at each point of a grid, 1 to 100."""
    firmness, share = signs(seen, step)
    level = FORMULA[0] + FORMULA[1] * firmness**2 + FORMULA[2] * share
    return np.clip(np.round(100 / (1 + np.exp(-level))), 1, 100).astype(np.uint8)
