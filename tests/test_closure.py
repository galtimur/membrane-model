import unittest

import numpy as np

from membrane.closure import Closure, point_triangle


class ClosureTests(unittest.TestCase):
    def test_intersection_depth_distinguishes_shallow_crossings(self):
        faces = np.arange(6).reshape(2, 3)
        flat = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
        closure = Closure(faces, np.vstack((flat, flat + [0, 0, 1])), 0.1)
        for depth in (0.08, 0.12):
            tilted = np.array([[0.25, 0.25, -depth],
                               [0.75, 0.25, depth],
                               [0.25, 0.75, depth]])
            count, measured = closure.intersection_depth(np.vstack((flat, tilted)))
            self.assertEqual(count, 1)
            self.assertAlmostEqual(measured, depth, places=7)

    def test_point_triangle_regions(self):
        tri = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        for point, expected in (([0.2, 0.3, 2], 4.), ([2, 0, 0], 1.),
                                ([0.5, -1, 0], 1.)):
            d2, bary = point_triangle(np.asarray(point), tri)
            self.assertAlmostEqual(d2, expected)
            self.assertAlmostEqual(sum(bary), 1)

    def test_bvh_matches_brute_force_and_gradient(self):
        faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        X0 = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0],
                       [0.1, 0.1, 2], [1.1, 0.1, 2], [0.1, 1.1, 2],
                       [4, 0, 0], [5, 0, 0], [4, 1, 0]])
        Y = X0.copy()
        Y[3:6, 2] += 0.4
        area = np.array([0.5, 0.5, 0.5])
        closure = Closure(faces, X0, 0.5)
        closure.refit(Y)
        for source, face in enumerate(faces):
            point = Y[face].mean(axis=0)
            self.assertAlmostEqual(closure.nearest(point, source)[0],
                                   closure.nearest_brute_force(point, source)[0])
        energy, grad, dA, _ = closure.evaluate(Y, area, 0.1)
        dY = np.zeros_like(Y)
        dY[3:6, 2] = [0.2, 0.4, 0.1]
        eps = 1e-6
        plus = closure.evaluate(Y + eps * dY, area, 0.1)[0]
        minus = closure.evaluate(Y - eps * dY, area, 0.1)[0]
        self.assertAlmostEqual((plus - minus) / (2 * eps), np.sum(grad * dY), places=6)
        self.assertAlmostEqual(sum(dA * area), energy)

    def test_refitted_tree_and_pool_match_full_search(self):
        rng = np.random.default_rng(17)
        faces = np.arange(36).reshape((-1, 3))
        centers = rng.uniform(-3, 3, size=(12, 3))
        shape = np.array([[0., 0., 0.], [0.3, 0, 0.], [0., 0.4, 0.]])
        X0 = (centers[:, None, :] + shape[None, :, :]).reshape((-1, 3))
        closure = Closure(faces, X0, 0.1)
        area = np.full(12, 0.06)
        for amplitude in (0., 0.03, 0.2):
            Y = X0 + amplitude * rng.normal(size=X0.shape)
            closure.evaluate(Y, area, 0.15)
            for source, face in enumerate(faces):
                point = Y[face].mean(axis=0)
                brute = closure.nearest_brute_force(point, source)
                fast = closure.nearest(point, source)
                self.assertAlmostEqual(brute[0], fast[0], places=10)
            expected = 0.
            for source, face in enumerate(faces):
                distance = np.sqrt(closure.nearest_brute_force(Y[face].mean(axis=0), source)[0])
                expected += area[source] * max(0, distance - 0.15)**2 / 2
            self.assertAlmostEqual(closure.evaluate(Y, area, 0.15)[0], expected, places=10)
