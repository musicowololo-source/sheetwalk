"""The parts whose right answer is known: cuts, solver, axis, orientation, store."""

import json
import os

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.sparse import coo_array
from scipy.sparse.csgraph import maximum_flow
from scipy.spatial import cKDTree

from sheetwalk import links, mincut, numbering, orient, solver, store, umbilicus, volumes


@pytest.mark.parametrize("seed", range(80))
def test_the_smallest_cut_is_as_light_as_the_strongest_flow(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 40))
    u, v = rng.integers(0, n, (2, int(rng.integers(1, 160))))
    u, v = u[u != v], v[u != v]
    hold, pull = rng.integers(1, 20, len(u)), rng.integers(-40, 40, n) * (rng.random(n) < 0.4)
    side = mincut.source_side(*mincut.arcs(u, v, hold, n), pull.copy())
    weight = hold[side[u] != side[v]].sum() + pull[(pull > 0) & ~side].sum() - pull[(pull < 0) & side].sum()
    # the same graph with its source n and sink n + 1 for scipy
    up, down = np.flatnonzero(pull > 0), np.flatnonzero(pull < 0)
    a = np.concatenate([u, v, np.full(len(up), n), down])
    b = np.concatenate([v, u, up, np.full(len(down), n + 1)])
    room = np.concatenate([hold, hold, pull[up], -pull[down]]).astype(np.int32)
    flow = maximum_flow(coo_array((room, (a, b)), (n + 2, n + 2)).tocsr(), n, n + 1)
    assert weight == flow.flow_value


@pytest.mark.parametrize("seed", range(40))
def test_moving_regions_ends_at_the_least_sum_there_is(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 40))
    u, v = rng.integers(0, n, (2, int(rng.integers(1, 120))))
    d, w = rng.integers(-30, 31, len(u)), rng.integers(1, 9, len(u)).astype(float)
    u, v, d, w = solver.bundle(u, v, d, w, n)
    if not len(u):
        return
    # least sum of w |x[v] - x[u] - d| as a linear program: x free, one part above and one below
    m, k = len(u), np.arange(len(u))
    along = coo_array((np.repeat([1, -1, 1, -1], m), (np.tile(k, 4), np.r_[v, u, n + k, n + m + k])), (m, n + 2 * m))
    bounds = [(None, None)] * n + [(0, None)] * (2 * m)
    least = linprog(np.r_[np.zeros(n), w, w], A_eq=along.tocsr(), b_eq=d, bounds=bounds).fun
    x = rng.integers(-5, 6, n)
    solver.improve(x, u, v, d, w)
    assert (w * np.abs(x[v] - x[u] - d)).sum() == pytest.approx(least)
    # and when only the first half may move
    half = (n + 1) // 2
    y = solver.improve_part(u, v, d, w, 0, half)
    y = np.append(y, np.zeros(n - half, int))
    bounds = [(None, None)] * half + [(0, 0)] * (n - half) + [(0, None)] * (2 * m)
    least = linprog(np.r_[np.zeros(n), w, w], A_eq=along.tocsr(), b_eq=d, bounds=bounds).fun
    assert (w * np.abs(y[v] - y[u] - d)).sum() == pytest.approx(least)


@pytest.mark.parametrize("seed", range(60))
def test_links_stay_bundled_when_clusters_are_joined(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 60))
    u, v = rng.integers(0, n, (2, int(rng.integers(0, 600))))
    u, v, d, w = solver.bundle(u, v, rng.integers(-2, 3, len(u)), rng.exponential(1.0, len(u)), n)
    # some clusters join another one, which may come before or after them
    root = rng.random(n) < rng.random()
    root[rng.integers(n)] = True
    parent = np.where(root, np.arange(n), rng.choice(np.flatnonzero(root), n))
    new, shift = (np.cumsum(root) - 1)[parent], np.where(root, 0, rng.integers(-2, 3, n))
    args = new[u], new[v], d - (shift[v] - shift[u]), w, int(root.sum())
    for one, other in zip(solver.bundle(*args), solver.rebundle(u, v, d, w, new, shift, args[-1])):
        assert one.dtype == other.dtype and one.tobytes() == other.tobytes()
    # and the links of every cluster in the order of a stable sort
    order = np.argsort(np.concatenate([v, u]), kind="stable")
    start, *ends = solver._ends(u, v, d, w, n)
    assert (start == np.searchsorted(np.sort(np.concatenate([v, u])), np.arange(n + 1))).all()
    for one, other in zip((np.r_[u, v], np.r_[d, -d], np.tile(w, 2)), ends):
        assert one[order].tobytes() == other.tobytes()


@pytest.mark.parametrize("asked", (None, "3"))
def test_processes_that_count_take_one_thread_for_matrices(monkeypatch, asked):
    key = "OPENBLAS_NUM_THREADS"
    monkeypatch.setenv(key, asked) if asked else monkeypatch.delenv(key, raising=False)
    with numbering._workers() as pool:
        assert pool.submit(os.getenv, key).result() == (asked or "1")
    assert os.environ.get(key) == asked


def test_only_pairs_with_an_earlier_ray_are_looked_for():
    rng = np.random.default_rng(3)
    length = rng.integers(1, 6, 400)
    offsets, ray = np.append(0, np.cumsum(length)), np.repeat(np.arange(400), length)
    points = rng.uniform(0, 300, (len(ray), 3))
    tree, first_new, right = cKDTree(points), 150, set()
    for b in range(first_new, 400):
        ends = offsets[b], offsets[b + 1] - 1
        for at in (ends[0], sum(ends) // 2, ends[1]):
            near = tree.query(points[at], k=30)[1]
            near = near[np.linalg.norm(points[near] - points[at], axis=1) < 40]
            right |= {(int(a), b) for a in ray[near] if a < first_new}
    found = links._candidates(points, ray, offsets, first_new, 40, 30)
    assert len(right) > 300 and list(zip(*(k.tolist() for k in found))) == sorted(right)


def test_numbers_are_found_although_a_tenth_of_the_links_is_wrong():
    rng = np.random.default_rng(1)
    points = rng.uniform(0, 1000, (5000, 3))
    true = np.floor(points[:, 1] / 100).astype(int)
    a, b = cKDTree(points).query_pairs(120, output_type="ndarray").T
    step = true[b] - true[a]
    wrong = rng.random(len(a)) < 0.1
    step[wrong] += rng.choice([-2, -1, 1, 2], wrong.sum())
    weight = np.ones(len(a))
    x, component = solver.solve(points, a, b, step, weight, np.ones(len(a), bool))
    assert (component == 0).all()
    # a point in a corner may have more wrong links than right ones
    assert solver.complaint(x, a, b, step, weight) <= solver.complaint(true, a, b, step, weight)
    off = x - true
    assert (off == np.median(off)).mean() > 0.999


def test_a_ray_goes_on_while_its_numbers_grow():
    number = np.array([3, 4, 4, 5, 7, 8, 9, 9, 10, 9, 20, 21])
    seed = np.array([0] * 10 + [1] * 2)
    same, passed = np.zeros(12, np.int64), np.zeros(12, np.int64)
    passed[11] = 1
    ray, level = numbering._order(seed, same, number, passed)
    # the double sheets are left out, from 5 to 7 one was not seen, 10 is followed by a lower
    # number, then comes another seed, and at last the cut is passed without a new sheet
    assert ray.tolist() == [0, 0, -1, 0, 0, 0, 0, -1, 0, 1, 2, -1]
    assert level.tolist() == [0, 1, 0, 2, 4, 5, 6, 0, 7, 0, 0, 0]


def test_rays_point_outward_and_a_doubtful_one_goes_along_with_its_neighbours():
    axis = lambda z: np.zeros((len(z), 2))
    seeds = np.array([[32, 32 + 64 * i, 800 + 64 * k] for i in range(4) for k in range(4)])
    outward = np.tile([0.0, 0.8, 0.6], (16, 1))  # sheets that lean by half a right angle
    outward[5] = 0.0, 0.995, -0.1  # and one a little more: by its radius it points inward
    flipped = np.where(np.arange(16) % 3, 1, -1)
    assert (orient.outward(seeds, outward * flipped[:, None], axis) == flipped).all()


def test_rays_stop_at_the_axis():
    axis = lambda z: np.zeros((len(z), 2))
    seeds = np.array([[0, 100, 0], [0, 100, 0], [0, 1000, 0]])
    directions = np.array([[0, 1.0, 0], [0.6, 0.8, 0], [0, 1.0, 0]])
    assert np.allclose(orient.reach_back(seeds, directions, axis, 192.0), [100, 125, 192])


def test_the_axis_is_found_from_the_normals(paper):
    scroll = volumes.Scroll(**json.loads((paper.folder / "paper.json").read_text()))
    axis, around = umbilicus.find_axis(scroll, log=lambda text: None)
    assert np.abs(axis(np.array([128.0])) - paper.centre).max() < 32
    assert np.abs(around - paper.windings + paper.first - 1).max() < 2


def test_a_store_is_read_as_it_was_written(tmp_path):
    rng = np.random.default_rng(0)
    length = rng.integers(2, 9, 50)
    rays = dict(
        origin=rng.uniform(0, 900, (50, 3)).astype(np.float32),
        step=rng.normal(size=(50, 3)).astype(np.float32),
        offsets=np.append(0, np.cumsum(length)),
        t=rng.normal(size=length.sum()).astype(np.float32),
        level=rng.integers(-9, 9, length.sum()).astype(np.int16),
        winding=rng.integers(0, 99, length.sum()).astype(np.int16),
        seed_winding=rng.integers(0, 99, 50).astype(np.int16),
    )
    store.write_shard(tmp_path, "shard_00000", rays)
    manifest = store.write_manifest(tmp_path, ["shard_00000"], dict(generator="test"))
    assert manifest["fingerprint"] == store.fingerprint(json.loads((tmp_path / "manifest.json").read_text()))
    back = store.read(tmp_path)
    assert all((back[k] == rays[k]).all() for k in ("origin", "step", "offsets", "t", "level", "winding"))
    low = store.read(tmp_path, (0, 450))
    keep = rays["origin"][:, 0] < 450
    assert (low["origin"] == rays["origin"][keep]).all()
    assert (low["t"] == rays["t"][np.repeat(keep, length)]).all()


def test_a_store_is_read_over_the_network_too(tmp_path, monkeypatch):
    rays = dict(
        origin=np.ones((2, 3), np.float32),
        step=np.eye(2, 3, dtype=np.float32),
        offsets=np.array([0, 2, 5]),
        t=np.arange(5, dtype=np.float32),
        level=np.array([0, 1, -1, 0, 1], np.int16),
        winding=np.array([4, 5, 7, 8, 9], np.int16),
        seed_winding=np.array([4, 8], np.int16),
    )
    store.write_shard(tmp_path, "shard_00000", rays)
    store.write_manifest(tmp_path, ["shard_00000"], {})
    monkeypatch.setattr(store, "read_file", lambda url: volumes.read_file(url.replace("https://bucket", str(tmp_path))))
    back = store.read("https://bucket/")
    assert all((back[k] == rays[k]).all() for k in ("origin", "step", "offsets", "t", "level", "winding"))


def test_a_ring_takes_memory_only_for_the_rows_in_use():
    # 4 TB could never be had at once
    ring = volumes.Ring(64, (1000, 1000), [(256, 256)])
    rows = ring.rows(3)
    ring.data[0][rows] = 7
    ring.index[0, 0, :3] = rows
    ring.held.add(0)
    ring.drop_below(1)
    again = ring.rows(5)
    ring.data[0][again[3:]] = 9
    assert set(rows) <= set(again) and (ring.data[0][rows] == 7).all() and (ring.data[0][again[3:]] == 9).all()
