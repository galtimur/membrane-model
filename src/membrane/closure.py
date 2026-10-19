"""Exact point-to-triangle closure with a refitted AABB hierarchy."""

from __future__ import annotations

from collections import defaultdict
import heapq

import numpy as np
from numba import njit

from .formats import ValidationError


def point_triangle(point, triangle):
    """Return squared distance and closest-point barycentric coordinates."""
    a, b, c = triangle
    e0, e1, v = b - a, c - a, point - a
    aa, ab, bb = np.dot(e0, e0), np.dot(e0, e1), np.dot(e1, e1)
    av, bv = np.dot(e0, v), np.dot(e1, v)
    det = aa * bb - ab * ab
    if det <= 1e-24:
        raise ValidationError("Degenerate terminal triangle")
    u, w = (bb * av - ab * bv) / det, (aa * bv - ab * av) / det
    if u >= 0 and w >= 0 and u + w <= 1:
        bary = np.array([1 - u - w, u, w])
        residual = point - bary @ triangle
        return float(residual @ residual), bary
    best = (float("inf"), None)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        edge = triangle[j] - triangle[i]
        t = float(np.clip(np.dot(point - triangle[i], edge) / np.dot(edge, edge), 0, 1))
        bary = np.zeros(3)
        bary[i], bary[j] = 1 - t, t
        residual = point - bary @ triangle
        distance = float(residual @ residual)
        if distance < best[0]:
            best = distance, bary
    return best


def _box_distance2(point, lo, hi):
    v = np.maximum(0, np.maximum(lo - point, point - hi))
    return float(v @ v)


@njit(cache=True)
def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def _point_triangle_fast(point, tri):
    a, b, c = tri[0], tri[1], tri[2]
    e0, e1, v = b - a, c - a, point - a
    aa, ab, bb = _dot3(e0, e0), _dot3(e0, e1), _dot3(e1, e1)
    av, bv = _dot3(e0, v), _dot3(e1, v)
    det = aa * bb - ab * ab
    if det <= 1e-24:
        return np.inf, np.zeros(3)
    u, w = (bb * av - ab * bv) / det, (aa * bv - ab * av) / det
    if u >= 0 and w >= 0 and u + w <= 1:
        bary = np.array((1 - u - w, u, w))
        residual = point - (bary[0] * a + bary[1] * b + bary[2] * c)
        return _dot3(residual, residual), bary
    best, best_bary = np.inf, np.zeros(3)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        edge = tri[j] - tri[i]
        t = min(1., max(0., _dot3(point - tri[i], edge) / _dot3(edge, edge)))
        bary = np.zeros(3)
        bary[i], bary[j] = 1 - t, t
        residual = point - (bary[0] * a + bary[1] * b + bary[2] * c)
        d2 = _dot3(residual, residual)
        if d2 < best:
            best, best_bary = d2, bary
    return best, best_bary


@njit(cache=True)
def _box_fast(point, lo, hi):
    result = 0.
    for k in range(3):
        d = max(0., lo[k] - point[k], point[k] - hi[k])
        result += d * d
    return result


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
def _query_batch(points, sources, Y, faces, lo, hi, left, right, start, count,
                 leaf_tri, excluded_offsets, excluded_indices, pool, delta, skip):
    n = len(points)
    distance2 = np.empty(n)
    targets = np.empty(n, np.int64)
    barycentric = np.empty((n, 3))
    for q in range(n):
        point, source = points[q], sources[q]
        best, target, bary = np.inf, -1, np.zeros(3)
        cached = pool[source]
        if cached >= 0 and cached != skip[source] and not _excluded(source, cached, excluded_offsets, excluded_indices):
            best, bary = _point_triangle_fast(point, Y[faces[cached]])
            target = cached
        if best > delta * delta:
            stack = np.empty(64, np.int64)
            top = 1
            stack[0] = 0
            while top:
                top -= 1
                node = stack[top]
                if _box_fast(point, lo[node], hi[node]) > best + 1e-14:
                    continue
                if left[node] < 0:
                    for k in range(start[node], start[node] + count[node]):
                        index = leaf_tri[k]
                        if index == skip[source] or _excluded(source, index, excluded_offsets, excluded_indices):
                            continue
                        d2, candidate = _point_triangle_fast(point, Y[faces[index]])
                        if d2 < best:
                            best, target, bary = d2, index, candidate
                else:
                    a, b = left[node], right[node]
                    da, db = _box_fast(point, lo[a], hi[a]), _box_fast(point, lo[b], hi[b])
                    if da < db:
                        if db <= best + 1e-14:
                            stack[top] = b
                            top += 1
                        if da <= best + 1e-14:
                            stack[top] = a
                            top += 1
                    else:
                        if da <= best + 1e-14:
                            stack[top] = a
                            top += 1
                        if db <= best + 1e-14:
                            stack[top] = b
                            top += 1
        distance2[q], targets[q], barycentric[q] = best, target, bary
    return distance2, targets, barycentric


@njit(cache=True)
def _cached_batch(points, sources, Y, faces, pool):
    d2 = np.empty(len(points))
    bary = np.empty((len(points), 3))
    for q in range(len(points)):
        d2[q], bary[q] = _point_triangle_fast(points[q], Y[faces[pool[sources[q]]]])
    return d2, bary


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
    if lo < 0 < hi:
        return min(hi, -lo)
    return 0.0


@njit(cache=True)
def _intersection_depth(Y, faces, tri_lo, tri_hi, lo, hi, left, right, start, count, leaf_tri):
    """Count transverse intersections and their maximal local depth."""
    triangles = Y[faces]
    pairs, max_depth = 0, 0.0
    for i in range(len(faces)):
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
                shared = False
                for a in range(3):
                    for b in range(3):
                        if faces[i, a] == faces[j, b]:
                            shared = True
                if shared:
                    continue
                overlap = True
                for k in range(3):
                    if tri_hi[i, k] < tri_lo[j, k] or tri_hi[j, k] < tri_lo[i, k]:
                        overlap = False
                if overlap and _proper_intersection(triangles[i], triangles[j]):
                    pairs += 1
                    depth = min(_projected_crossing_depth(triangles[i], triangles[j]),
                                _projected_crossing_depth(triangles[j], triangles[i]))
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

    def refit(self, lo, hi):
        if self.indices is None:
            self.left.refit(lo, hi)
            self.right.refit(lo, hi)
            self.lo = np.minimum(self.left.lo, self.right.lo)
            self.hi = np.maximum(self.left.hi, self.right.hi)
        else:
            self.lo = np.min(lo[self.indices], axis=0)
            self.hi = np.max(hi[self.indices], axis=0)


class Closure:
    """Fixed geodesic exclusion, exact BVH queries, and area-weighted closure."""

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
        self.pool = np.full(len(faces), -1, dtype=np.int64)
        self.anchor_Y = None
        self.Y = None

    def refit(self, Y):
        self.Y = Y
        tri = Y[self.faces]
        self.lo, self.hi = _refit_bounds(np.min(tri, axis=1),
                                         np.max(tri, axis=1), self.left,
                                         self.right, self.start, self.count,
                                         self.leaf_tri)
        for index, node in enumerate(self.nodes):
            node.lo, node.hi = self.lo[index], self.hi[index]

    def nearest_brute_force(self, point, source):
        best = (float("inf"), None, None)
        for index in range(len(self.faces)):
            if index in self.excluded[source]:
                continue
            d2, bary = point_triangle(point, self.Y[self.faces[index]])
            if d2 < best[0]:
                best = d2, index, bary
        return best

    def nearest(self, point, source, upper=None):
        """AABB lower bounds ensure the same minimum as full enumeration."""
        best = (float("inf"), None, None) if upper is None else upper
        serial = 0
        queue = [(_box_distance2(point, self.root.lo, self.root.hi), serial, self.root)]
        while queue:
            lower, _, node = heapq.heappop(queue)
            if lower > best[0] + 1e-14:
                break
            if node.indices is None:
                for child in (node.left, node.right):
                    distance = _box_distance2(point, child.lo, child.hi)
                    if distance <= best[0] + 1e-14:
                        serial += 1
                        heapq.heappush(queue, (distance, serial, child))
            else:
                for index in node.indices:
                    if int(index) in self.excluded[source]:
                        continue
                    d2, bary = point_triangle(point, self.Y[self.faces[index]])
                    if d2 < best[0]:
                        best = d2, int(index), bary
        return best

    def evaluate(self, Y, area, delta):
        self.refit(Y)
        grad = np.zeros_like(Y)
        points = Y[self.faces].mean(axis=1)
        sources = np.arange(len(self.faces), dtype=np.int64)
        skip = np.full(len(self.faces), -1, dtype=np.int64)
        if self.anchor_Y is None:
            d2, target, bary = _query_batch(points, sources, Y, self.faces,
                                             self.lo, self.hi, self.left, self.right,
                                             self.start, self.count, self.leaf_tri,
                                             self.excluded_offsets, self.excluded_indices,
                                             self.pool, delta, skip)
            if np.any(target < 0):
                raise ValidationError("No admissible distant terminal triangle")
            outside, _, _ = _query_batch(points, sources, Y, self.faces,
                                           self.lo, self.hi, self.left, self.right,
                                           self.start, self.count, self.leaf_tri,
                                           self.excluded_offsets, self.excluded_indices,
                                           skip, 0.0, target)
            self.anchor_Y = Y.copy()
            self.anchor_points = points.copy()
            self.anchor_pool = target.copy()
            self.lower_out = np.sqrt(outside)
        else:
            d2, bary = _cached_batch(points, sources, Y, self.faces, self.anchor_pool)
            target = self.anchor_pool.copy()
            point_motion = np.linalg.norm(points - self.anchor_points, axis=1)
            triangle_motion = float(np.max(np.linalg.norm(Y - self.anchor_Y, axis=1)))
            certified = (d2 <= delta * delta) | (np.sqrt(d2) < self.lower_out - point_motion - triangle_motion)
            missing = np.flatnonzero(~certified)
            if len(missing):
                exact_d2, exact_target, exact_bary = _query_batch(
                    points[missing], sources[missing], Y, self.faces,
                    self.lo, self.hi, self.left, self.right,
                    self.start, self.count, self.leaf_tri,
                    self.excluded_offsets, self.excluded_indices,
                    self.pool, delta, skip)
                d2[missing], target[missing], bary[missing] = exact_d2, exact_target, exact_bary
        if np.any(target < 0):
            raise ValidationError("No admissible distant terminal triangle")
        self.pool[:] = target
        distance = np.sqrt(d2)
        excess = np.maximum(0, distance - delta)
        penalty = excess * excess / 2
        grad_area = penalty
        energy = float(np.dot(area, penalty))
        active = np.flatnonzero(excess > 0)
        if len(active):
            closest = np.einsum("ij,ijk->ik", bary[active], Y[self.faces[target[active]]])
            force = (area[active] * excess[active] / distance[active])[:, None] * (points[active] - closest)
            for k in range(3):
                np.add.at(grad, self.faces[active, k], force / 3)
                np.add.at(grad, self.faces[target[active], k], -bary[active, k, None] * force)
        return energy, grad, grad_area, distance

    def gap_diagnostics(self, Y, area, delta):
        """Independent exact distances at three interior points per face.

        Only meaningful (and only worth its nearest-triangle BVH cost) while
        the attraction mechanism is driving closure; skip this entirely in
        pressure mode (see `intersection_depth` for the mechanism-independent
        safety check).
        """
        self.refit(Y)
        quadrature = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6],
                               [1 / 6, 1 / 6, 2 / 3]])
        points = np.einsum("qi,tij->tqj", quadrature, Y[self.faces]).reshape((-1, 3))
        sources = np.repeat(np.arange(len(self.faces), dtype=np.int64), 3)
        empty_pool = np.full(len(self.faces), -1, dtype=np.int64)
        d2, _, _ = _query_batch(points, sources, Y, self.faces,
                                  self.lo, self.hi, self.left, self.right,
                                  self.start, self.count, self.leaf_tri,
                                  self.excluded_offsets, self.excluded_indices,
                                  empty_pool, 0.0, empty_pool)
        gaps, weights = np.sqrt(d2), np.repeat(area / 3, 3)
        return {"gap_max": float(np.max(gaps)),
                "gap_quantiles": {str(q): float(np.quantile(gaps, q)) for q in (0.5, 0.9, 0.99)},
                "far_fraction": float(np.dot(weights, gaps > 2 * delta) / np.sum(weights))}

    def intersection_depth(self, Y):
        """Proper nonadjacent intersections and maximal transverse depth in nm."""
        self.refit(Y)
        tri = Y[self.faces]
        pairs, depth = _intersection_depth(Y, self.faces, np.min(tri, axis=1),
                                           np.max(tri, axis=1), self.lo, self.hi,
                                           self.left, self.right, self.start,
                                           self.count, self.leaf_tri)
        return int(pairs), float(depth)


def closure_energy_and_gradient(faces, X0, Y, area, ell_excl, delta):
    """Convenience full evaluation for small independent test meshes."""
    return Closure(faces, X0, ell_excl).evaluate(Y, area, delta)
