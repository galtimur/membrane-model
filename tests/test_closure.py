import unittest

import numpy as np

from membrane.closure import Closure


class ClosureTests(unittest.TestCase):
    def test_intersection_depth_distinguishes_shallow_crossings(self):
        faces = np.arange(6).reshape(2, 3)
        flat = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
        closure = Closure(faces, np.vstack((flat, flat + [0, 0, 1])), 0.1)
        for depth in (0.08, 0.12):
            tilted = np.array([[0.25, 0.25, -depth],
                               [0.75, 0.25, depth],
                               [0.25, 0.75, depth]])
            tri = np.stack((flat, tilted))
            count, measured = closure.intersection_depth(tri)
            self.assertEqual(count, 1)
            self.assertAlmostEqual(measured, depth, places=7)

    def test_nonadjacent_coplanar_triangles_do_not_intersect(self):
        faces = np.arange(6).reshape(2, 3)
        flat = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
        far = flat + [10., 0., 0.]
        closure = Closure(faces, np.vstack((flat, far)), 0.1)
        tri = np.stack((flat, far))
        count, depth = closure.intersection_depth(tri)
        self.assertEqual(count, 0)
        self.assertEqual(depth, 0.0)

    def test_nested_non_crossing_overlap_is_still_detected(self):
        # A sits entirely on the wrong side of B's (tilted) plane, nested
        # inside B's projected footprint: no edge of either triangle ever
        # pierces the other's face, so `_proper_intersection` is False and
        # the old depth test (which required a straddling sign change)
        # reported 0.0 even though the two patches genuinely overlap. This
        # is the "parallel/tangential interpenetration" case that D_cap
        # missed for tail sheets sliding past each other without crossing.
        B = np.array([[0., 0., 0.2], [2., 0., -0.2], [0., 2., -0.2]])
        A = np.array([[0.3, 0.3, -0.05], [0.5, 0.3, -0.08], [0.3, 0.5, -0.08]])
        faces = np.arange(6).reshape(2, 3)
        closure = Closure(faces, np.vstack((B, A)), 0.1)
        tri = np.stack((B, A))
        count, depth = closure.intersection_depth(tri)
        self.assertEqual(count, 0)
        self.assertGreater(depth, 0.0)

    def test_adjacent_faces_are_geodesically_excluded(self):
        # Two faces sharing an edge, folded onto each other: a proper
        # transversal piercing test would flag this, but geodesic exclusion
        # (within ell_excl) must suppress it since they are mesh neighbours.
        # A third, distant, unconnected face keeps the mesh admissible (every
        # source face needs at least one geodesically distant counterpart).
        X0 = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.],
                       [10., 0., 0.], [11., 0., 0.], [10., 1., 0.]])
        faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]])
        closure = Closure(faces, X0, ell_excl=2.0)
        folded = X0.copy()
        folded[3] = [0., 0., 0.5]
        tri = folded[faces]
        count, depth = closure.intersection_depth(tri)
        self.assertEqual(count, 0)
        self.assertEqual(depth, 0.0)
