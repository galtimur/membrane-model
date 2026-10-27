"""Self-intersection transversality test over independent terminal triangles."""

from __future__ import annotations

from collections import defaultdict
import heapq

import numpy as np
from numba import njit

from .formats import ValidationError


@njit(cache=True)
def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def _excluded(source, target, offsets, indices):
    low, high = offsets[source], offsets[source + 1]
    while low < high:
        mid = (low + high) // 2
        if indices[mid] < target:
            low = mid + 1
        else:
            high = mid
    return low < offsets[source + 1] and indices[low] == target


@njit(cache=True)
def _segment_triangle(p, q, tri):
    a, b, c = tri[0], tri[1], tri[2]
    direction = q - p
    e1, e2 = b - a, c - a
    h = np.cross(direction, e2)
    det = _dot3(e1, h)
    if abs(det) < 1e-11:
        return False
    inv = 1.0 / det
    s = p - a
    u = inv * _dot3(s, h)
    if u <= 1e-9 or u >= 1 - 1e-9:
        return False
    v = inv * _dot3(direction, np.cross(s, e1))
    if v <= 1e-9 or u + v >= 1 - 1e-9:
        return False
    t = inv * _dot3(e2, np.cross(s, e1))
    return 1e-9 < t < 1 - 1e-9


@njit(cache=True)
def _proper_intersection(first, second):
    for k in range(3):
        if _segment_triangle(first[k], first[(k + 1) % 3], second):
            return True
        if _segment_triangle(second[k], second[(k + 1) % 3], first):
            return True
    return False


@njit(cache=True)
def _projected_crossing_depth(first, second):
    """Transverse crossing depth inside the common projected triangle patch."""
    origin = second[0]
    e1 = second[1] - origin
    e1 /= np.sqrt(_dot3(e1, e1))
    normal = np.cross(second[1] - origin, second[2] - origin)
    normal /= np.sqrt(_dot3(normal, normal))
    e2 = np.cross(normal, e1)
    polygon = np.empty((8, 3))
    boundary = np.empty((3, 3))
    for k in range(3):
        v = first[k] - origin
        polygon[k, 0], polygon[k, 1], polygon[k, 2] = _dot3(v, e1), _dot3(v, e2), _dot3(v, normal)
        v = second[k] - origin
        boundary[k, 0], boundary[k, 1], boundary[k, 2] = _dot3(v, e1), _dot3(v, e2), _dot3(v, normal)
    size = 3
    for k in range(3):
        a, b = boundary[k], boundary[(k + 1) % 3]
        edge_x, edge_y = b[0] - a[0], b[1] - a[1]
        clipped = np.empty((8, 3))
        new_size = 0
        for q in range(size):
            p, r = polygon[q], polygon[(q + 1) % size]
            dp = edge_x * (p[1] - a[1]) - edge_y * (p[0] - a[0])
            dr = edge_x * (r[1] - a[1]) - edge_y * (r[0] - a[0])
            if dp >= -1e-12:
                clipped[new_size] = p
                new_size += 1
            if (dp < 0 < dr) or (dr < 0 < dp):
                clipped[new_size] = p + (dp / (dp - dr)) * (r - p)
                new_size += 1
        if new_size == 0:
            return 0.0
        polygon, size = clipped, new_size
    lo, hi = np.min(polygon[:size, 2]), np.max(polygon[:size, 2])
    if lo < 0:
        return min(hi, -lo) if hi > 0 else -lo
    return 0.0


@njit(cache=True)
def _intersection_depth(tri, tri_lo, tri_hi, lo, hi, left, right, start, count,
                        leaf_tri, excluded_offsets, excluded_indices):
    """Count transverse intersections and their maximal local depth.

    `tri` holds the independent per-face terminal triangles (nF, 3, 3) built
    by `geometry.terminal_face_triangles`; unlike the old shared-vertex tail
    surface, these never share vertices across faces, so adjacency exclusion
    is done entirely through the geodesic `excluded_offsets/indices` sets
    rather than a vertex-equality check.
    """
    pairs, max_depth = 0, 0.0
    for i in range(len(tri)):
        stack = np.empty(64, np.int64)
        stack[0] = 0
        top = 1
        while top:
            top -= 1
            node = stack[top]
            overlap = True
            for k in range(3):
                if tri_hi[i, k] < lo[node, k] or hi[node, k] < tri_lo[i, k]:
                    overlap = False
            if not overlap:
                continue
            if left[node] >= 0:
                stack[top], stack[top + 1] = left[node], right[node]
                top += 2
                continue
            for pos in range(start[node], start[node] + count[node]):
                j = leaf_tri[pos]
                if j <= i:
                    continue
                if _excluded(i, j, excluded_offsets, excluded_indices):
                    continue
                overlap = True
                for k in range(3):
                    if tri_hi[i, k] < tri_lo[j, k] or tri_hi[j, k] < tri_lo[i, k]:
                        overlap = False
                if not overlap:
                    continue
                if _proper_intersection(tri[i], tri[j]):
                    pairs += 1
                # Always check the projected overlap, not just on a proper
                # edge crossing: two (near-)parallel terminal triangles that
                # slide past each other along their shared normal overlap
                # with no edge ever crossing a face, so gating this on
                # `_proper_intersection` misses that "parallel
                # interpenetration" case entirely. A genuine straddling
                # crossing is detected from both viewpoints (take the
                # smaller, more conservative one); a one-sided "fully past
                # the other's plane" overlap is only detected from the
                # viewpoint of the triangle it has passed through, so the
                # other viewpoint reports 0 and must not suppress it.
                d1 = _projected_crossing_depth(tri[i], tri[j])
                d2 = _projected_crossing_depth(tri[j], tri[i])
                depth = min(d1, d2) if d1 > 0 and d2 > 0 else max(d1, d2)
                max_depth = max(max_depth, depth)
    return pairs, max_depth


@njit(cache=True)
def _refit_bounds(triangle_lo, triangle_hi, left, right, start, count, leaf_tri):
    """Bottom-up bounds for the fixed flattened tree."""
    size = len(left)
    lo = np.empty((size, 3))
    hi = np.empty((size, 3))
    for index in range(size - 1, -1, -1):
        if left[index] < 0:
            for axis in range(3):
                minimum, maximum = np.inf, -np.inf
                for offset in range(start[index], start[index] + count[index]):
                    triangle = leaf_tri[offset]
                    minimum = min(minimum, triangle_lo[triangle, axis])
                    maximum = max(maximum, triangle_hi[triangle, axis])
                lo[index, axis], hi[index, axis] = minimum, maximum
        else:
            a, b = left[index], right[index]
            for axis in range(3):
                lo[index, axis] = min(lo[a, axis], lo[b, axis])
                hi[index, axis] = max(hi[a, axis], hi[b, axis])
    return lo, hi


class _Node:
    __slots__ = ("left", "right", "indices", "lo", "hi")

    def __init__(self, indices, centers):
        self.left = self.right = None
        self.indices = indices
        self.lo = self.hi = None
        if len(indices) > 8:
            axis = np.argmax(np.ptp(centers[indices], axis=0))
            ordered = indices[np.argsort(centers[indices, axis])]
            mid = len(ordered) // 2
            self.left = _Node(ordered[:mid], centers)
            self.right = _Node(ordered[mid:], centers)
            self.indices = None


class Closure:
    """Geodesic candidate exclusion plus an exact BVH self-intersection test."""

    def __init__(self, faces, X0, ell_excl):
        self.faces = np.asarray(faces, dtype=int)
        self.ell_excl = ell_excl
        centers = X0[self.faces].mean(axis=1)
        self.root = _Node(np.arange(len(faces)), centers)
        nodes, leaf_tri = [], []
        def flatten(node):
            index = len(nodes)
            nodes.append([node, -1, -1, -1, 0])
            if node.indices is None:
                nodes[index][1] = flatten(node.left)
                nodes[index][2] = flatten(node.right)
            else:
                nodes[index][3] = len(leaf_tri)
                nodes[index][4] = len(node.indices)
                leaf_tri.extend(int(v) for v in node.indices)
            return index
        flatten(self.root)
        self.nodes = [item[0] for item in nodes]
        self.left = np.asarray([item[1] for item in nodes], dtype=np.int64)
        self.right = np.asarray([item[2] for item in nodes], dtype=np.int64)
        self.start = np.asarray([item[3] for item in nodes], dtype=np.int64)
        self.count = np.asarray([item[4] for item in nodes], dtype=np.int64)
        self.leaf_tri = np.asarray(leaf_tri, dtype=np.int64)
        edge_to_faces = defaultdict(list)
        for t, face in enumerate(self.faces):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                edge_to_faces[tuple(sorted((int(face[a]), int(face[b]))))].append(t)
        adjacency = [[] for _ in faces]
        for attached in edge_to_faces.values():
            if len(attached) == 2:
                a, b = attached
                length = float(np.linalg.norm(centers[a] - centers[b]))
                adjacency[a].append((b, length))
                adjacency[b].append((a, length))
        self.excluded = []
        for source in range(len(faces)):
            distance = {source: 0.0}
            queue = [(0.0, source)]
            while queue:
                dist, index = heapq.heappop(queue)
                if dist != distance[index]:
                    continue
                for neighbor, cost in adjacency[index]:
                    candidate = dist + cost
                    if candidate <= ell_excl and candidate < distance.get(neighbor, float("inf")):
                        distance[neighbor] = candidate
                        heapq.heappush(queue, (candidate, neighbor))
            self.excluded.append(set(distance))
            if len(distance) == len(faces):
                raise ValidationError(f"No distant terminal triangle for source face {source}")
        self.excluded_offsets = np.zeros(len(faces) + 1, dtype=np.int64)
        indices = []
        for i, excluded in enumerate(self.excluded):
            indices.extend(sorted(excluded))
            self.excluded_offsets[i + 1] = len(indices)
        self.excluded_indices = np.asarray(indices, dtype=np.int64)

    def intersection_depth(self, tri):
        """Proper nonadjacent intersections and maximal transverse depth in nm.

        `tri` is the independent per-face terminal-triangle array (nF, 3, 3),
        see `geometry.terminal_face_triangles`.
        """
        tri_lo, tri_hi = np.min(tri, axis=1), np.max(tri, axis=1)
        lo, hi = _refit_bounds(tri_lo, tri_hi, self.left, self.right,
                               self.start, self.count, self.leaf_tri)
        pairs, depth = _intersection_depth(tri, tri_lo, tri_hi, lo, hi,
                                           self.left, self.right, self.start,
                                           self.count, self.leaf_tri,
                                           self.excluded_offsets, self.excluded_indices)
        return int(pairs), float(depth)
