"""Minimum cut of a sparse graph, after Boykov and Kolmogorov (IEEE PAMI 26(9), 2004).

Two search trees grow from the source and from the sink. Where they meet, flow is sent along
the path; what this disconnects is adopted by another branch or set free. On graphs like ours,
where most paths are short, this is much faster than algorithms with a better worst case.
"""

import numba as nb
import numpy as np

FREE, ROOT, ORPHAN = -1, -2, -3  # values of `parent` that are not arcs


@nb.njit(cache=True)
def arcs(u, v, w, count):
    """Both directions of every edge, sorted by where they start.

    Returns the first arc of each node, and per arc its end, the opposite arc and its capacity.
    """
    start = np.zeros(count + 1, np.int64)
    for e in range(len(u)):
        start[u[e] + 1] += 1
        start[v[e] + 1] += 1
    for i in range(count):
        start[i + 1] += start[i]
    place = start[:-1].copy()
    head = np.empty(2 * len(u), np.int32)
    back = np.empty(2 * len(u), np.int32)
    room = np.empty(2 * len(u), np.int64)
    for e in range(len(u)):
        a, b = place[u[e]], place[v[e]]
        place[u[e]] += 1
        place[v[e]] += 1
        head[a], head[b], back[a], back[b] = v[e], u[e], b, a
        room[a] = room[b] = w[e]
    return start, head, back, room


@nb.njit(cache=True)
def _origin(j, parent, head, seen, depth, now):
    """Distance of j from the root of its tree, or -1 if the way there is broken. Marks the way."""
    d, k = 0, j
    while True:
        if seen[k] == now:
            d += depth[k]
            break
        a = parent[k]
        d += 1
        if a == ROOT:
            seen[k], depth[k] = now, 1
            break
        if a == ORPHAN:
            return -1
        k = head[a]
    length, k = d, j
    while seen[k] != now:
        seen[k], depth[k] = now, d
        d -= 1
        k = head[parent[k]]
    return length


@nb.njit(cache=True)
def source_side(start, head, back, room, pull):
    """True for the nodes that stay with the source in the smallest minimum cut.

    room: capacity of each arc, pull: capacity from the source (> 0) or to the sink (< 0) per
    node. Both are used up.
    """
    n = len(pull)
    parent = np.full(n, FREE, np.int64)
    in_sink = np.zeros(n, np.bool_)
    seen, depth = np.zeros(n, np.int64), np.zeros(n, np.int64)
    queue, queued = np.empty(n + 1, np.int64), np.zeros(n, np.bool_)
    first, last = 0, 0
    orphans = np.empty(n + 1, np.int64)
    for i in range(n):
        if pull[i]:
            parent[i], in_sink[i], depth[i] = ROOT, pull[i] < 0, 1
            queue[last], queued[i] = i, True
            last += 1
    now, current = 0, -1
    while True:
        i = current
        current = -1
        if i >= 0 and parent[i] == FREE:
            i = -1
        while i < 0 and first != last:
            i = queue[first]
            first = first + 1 if first < n else 0
            queued[i] = False
            if parent[i] == FREE:
                i = -1
        if i < 0:
            break
        # let the tree of i grow until it touches the other one
        meet = -1
        for a in range(start[i], start[i + 1]):
            if (room[back[a]] if in_sink[i] else room[a]) <= 0:
                continue
            j = head[a]
            if parent[j] == FREE:
                in_sink[j], parent[j], seen[j], depth[j] = in_sink[i], back[a], seen[i], depth[i] + 1
                if not queued[j]:
                    queue[last], queued[j] = j, True
                    last = last + 1 if last < n else 0
            elif in_sink[j] != in_sink[i]:
                meet = back[a] if in_sink[i] else a
                break
            elif seen[j] <= seen[i] and depth[j] > depth[i]:
                parent[j], seen[j], depth[j] = back[a], seen[i], depth[i] + 1
        now += 1
        if meet < 0:
            continue
        current = i
        # how much can flow from the source through the arc `meet` to the sink?
        flow = room[meet]
        k = head[back[meet]]
        while parent[k] != ROOT:
            flow = min(flow, room[back[parent[k]]])
            k = head[parent[k]]
        flow = min(flow, pull[k])
        k = head[meet]
        while parent[k] != ROOT:
            flow = min(flow, room[parent[k]])
            k = head[parent[k]]
        flow = min(flow, -pull[k])
        # send it; nodes whose way to the root is used up become orphans
        lost = 0
        room[meet] -= flow
        room[back[meet]] += flow
        k = head[back[meet]]
        while True:
            a = parent[k]
            if a == ROOT:
                pull[k] -= flow
                if pull[k] == 0:
                    parent[k], orphans[lost] = ORPHAN, k
                    lost += 1
                break
            room[a] += flow
            room[back[a]] -= flow
            if room[back[a]] == 0:
                parent[k], orphans[lost] = ORPHAN, k
                lost += 1
            k = head[a]
        k = head[meet]
        while True:
            a = parent[k]
            if a == ROOT:
                pull[k] += flow
                if pull[k] == 0:
                    parent[k], orphans[lost] = ORPHAN, k
                    lost += 1
                break
            room[back[a]] += flow
            room[a] -= flow
            if room[a] == 0:
                parent[k], orphans[lost] = ORPHAN, k
                lost += 1
            k = head[a]
        # find new parents for the orphans, or set them free
        while lost:
            lost -= 1
            i = orphans[lost]
            best, near = FREE, np.int64(1) << 60
            for a in range(start[i], start[i + 1]):
                j = head[a]
                if (room[a] if in_sink[i] else room[back[a]]) <= 0 or parent[j] == FREE or in_sink[j] != in_sink[i]:
                    continue
                d = _origin(j, parent, head, seen, depth, now)
                if 0 <= d < near:
                    best, near = a, d
            parent[i] = best
            if best != FREE:
                seen[i], depth[i] = now, near + 1
                continue
            for a in range(start[i], start[i + 1]):
                j = head[a]
                if parent[j] == FREE or in_sink[j] != in_sink[i]:
                    continue
                if (room[a] if in_sink[i] else room[back[a]]) > 0 and not queued[j]:
                    queue[last], queued[j] = j, True
                    last = last + 1 if last < n else 0
                if parent[j] >= 0 and head[parent[j]] == i:
                    parent[j], orphans[lost] = ORPHAN, j
                    lost += 1
    return (parent != FREE) & ~in_sink
