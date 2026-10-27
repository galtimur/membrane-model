"""Checks for the P.V pressure-closure volume term and its wiring."""

from collections import Counter
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from membrane.cli import init
from membrane.geometry import compute_fields, generate_pore, generate_pressure_closure
from membrane.optimizer import STAGES, ReducedProblem, solve
from membrane.pressure import enclosed_volume_and_gradient

ROOT = Path(__file__).resolve().parents[1]


def _tetrahedron():
    """A tetrahedron split into a variable base (Y) and a fixed apex
    (extra_X), with outward-oriented winding throughout. Exact volume 1/6."""
    Y = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    apex = np.array([[0.0, 0.0, 1.0]])
    faces = np.array([[0, 2, 1]])
    cap_faces = np.array([[0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return Y, apex, faces, cap_faces


class EnclosedVolumeTests(unittest.TestCase):
    def test_tetrahedron_volume_is_exact(self):
        Y, apex, faces, cap_faces = _tetrahedron()
        volume, gradient = enclosed_volume_and_gradient(Y, faces, apex, cap_faces)
        self.assertAlmostEqual(volume, 1.0 / 6.0, places=12)
        self.assertEqual(gradient.shape, Y.shape)

    def test_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        Y, apex, faces, cap_faces = _tetrahedron()
        Y = Y + 0.05 * rng.normal(size=Y.shape)
        _, gradient = enclosed_volume_and_gradient(Y, faces, apex, cap_faces)
        eps = 1e-6
        numeric = np.zeros_like(Y)
        for i in range(Y.shape[0]):
            for j in range(Y.shape[1]):
                bump = np.zeros_like(Y)
                bump[i, j] = eps
                v_plus, _ = enclosed_volume_and_gradient(Y + bump, faces, apex, cap_faces)
                v_minus, _ = enclosed_volume_and_gradient(Y - bump, faces, apex, cap_faces)
                numeric[i, j] = (v_plus - v_minus) / (2 * eps)
        np.testing.assert_allclose(gradient, numeric, atol=1e-7)

    def test_reversed_winding_flips_sign(self):
        Y, apex, faces, cap_faces = _tetrahedron()
        volume, _ = enclosed_volume_and_gradient(Y, faces, apex, cap_faces)
        flipped_faces = faces[:, ::-1]
        flipped_caps = cap_faces[:, ::-1]
        reversed_volume, _ = enclosed_volume_and_gradient(Y, flipped_faces, apex, flipped_caps)
        self.assertAlmostEqual(reversed_volume, -volume, places=12)

    def test_extra_vertices_carry_no_gradient_rows(self):
        Y, apex, faces, cap_faces = _tetrahedron()
        _, gradient = enclosed_volume_and_gradient(Y, faces, apex, cap_faces)
        self.assertEqual(gradient.shape[0], len(Y))


def _small_pressure_problem():
    config = json.loads((ROOT / "examples" / "reference_pore_pressure.json").read_text())
    config["mesh_resolution"] = {"flat_meridional_intervals": 2,
                                 "rim_meridional_intervals": 4,
                                 "azimuthal_intervals": 8}
    mesh, state = generate_pore(config)
    closure = generate_pressure_closure(mesh, config)
    state, arrays = compute_fields(mesh, state, config["material"]["h0"], config["material"])
    return config, mesh, state, arrays, closure


class HydrophobicVolumeTests(unittest.TestCase):
    def setUp(self):
        self.config, self.mesh, self.state, self.arrays, self.closure = _small_pressure_problem()
        ids = {name: i for i, name in enumerate(self.mesh["vertices"])}
        self.cap_faces = np.asarray([[ids[v] for v in t["vertex_ids"]]
                                     for t in self.closure["triangles"]], dtype=int)

    def test_closed_surface_is_oriented_manifold(self):
        faces = np.vstack((self.arrays["faces"][:, ::-1], self.cap_faces))
        directed = Counter((t[k], t[(k + 1) % 3]) for t in faces for k in range(3))
        for (a, b), count in directed.items():
            self.assertEqual(count, 1)
            self.assertEqual(directed.get((b, a)), 1)

    def test_closure_bounds_the_slab_between_monolayers(self):
        X, faces = self.arrays["X"], self.arrays["faces"]
        volume, gradient = enclosed_volume_and_gradient(X, faces[:, ::-1], np.zeros((0, 3)),
                                                        self.cap_faces)
        g = self.config["geometry"]
        slab = np.pi * (g["outer_radius"]**2 - g["pore_radius"]**2) * 2 * g["far_field_half_spacing"]
        self.assertAlmostEqual(volume / slab, 1.0, delta=0.15)
        # Lifting a top-sheet vertex away from the midplane must enlarge the gap,
        # so P > 0 pulls the monolayers together rather than apart.
        r = np.hypot(X[:, 0], X[:, 1])
        top = np.flatnonzero((X[:, 2] > 0) & (r > 0.5 * g["outer_radius"]) & (r < 0.9 * g["outer_radius"]))
        self.assertTrue(top.size)
        self.assertTrue(np.all(gradient[top, 2] > 0))


class PressureGradientTests(unittest.TestCase):
    def test_reduced_gradient_matches_finite_differences_under_pressure(self):
        config, mesh, state, arrays, closure = _small_pressure_problem()
        reference = {"A_flat": 2 * np.pi * config["geometry"]["outer_radius"]**2}
        problem = ReducedProblem(config, mesh, reference, state, closure)
        variables = problem.pack(arrays["X"], arrays["n"])
        mesh_weight = next(w for name, w in STAGES if name == "closure")
        stage = ("closure", mesh_weight, 1.0, 0.5)
        _, gradient, _, _, _ = problem.evaluate(variables, stage)
        direction = np.random.default_rng(3).normal(size=variables.shape)
        direction /= np.linalg.norm(direction)
        eps = 1e-6
        plus = problem.evaluate(variables + eps * direction, stage)[0]["total"]
        minus = problem.evaluate(variables - eps * direction, stage)[0]["total"]
        fd = (plus - minus) / (2 * eps)
        self.assertAlmostEqual(fd, np.dot(gradient, direction), delta=1e-5 * max(1.0, abs(fd)))


class PressureClosureSolveTests(unittest.TestCase):
    def test_pure_pressure_mode_runs_end_to_end(self):
        config = json.loads((ROOT / "examples" / "reference_pore_pressure.json").read_text())
        config["mesh_resolution"] = {"flat_meridional_intervals": 4,
                                     "rim_meridional_intervals": 8,
                                     "azimuthal_intervals": 16}
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "config.json"
            source.write_text(json.dumps(config))
            directory = init(source)
            result = solve(directory, max_iterations_per_stage=5)

        self.assertIn(result["status"], ("converged", "failed"))
        states = result["states"]
        self.assertGreater(len(states), 1)
        closure_states = [s for s in states if s["stage"] in ("closure", "mesh_relax")]
        self.assertTrue(closure_states)
        volumes = [s["diagnostics"]["closure_volume"] for s in closure_states]
        self.assertTrue(any(v is not None for v in volumes))
        if result["status"] == "converged":
            final_volume = states[-1]["diagnostics"]["closure_volume"]
            self.assertLessEqual(abs(final_volume), config["tolerances"]["closure_volume"])
        checkpoints = [s for s in states if s["diagnostics"]["self_intersections"] is not None]
        self.assertTrue(checkpoints)


if __name__ == "__main__":
    unittest.main()
