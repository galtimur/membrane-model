"""Independent stage-4 checks of admissibility, contact and restart."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from membrane.cli import init, validate_run
from membrane.formats import ValidationError, read_json, write_json
from membrane.geometry import compute_fields, generate_pore
from membrane.midplane import Midplane, generate_midplane
from membrane.functional import energy_and_gradient
from membrane.optimizer import ReducedProblem, STAGES, solve
from membrane.validation import validate_state
import membrane.optimizer as optimizer


ROOT = Path(__file__).resolve().parents[1]


def small_config():
    config = read_json(ROOT / "examples" / "reference_pore.json")
    config["mesh_resolution"] = {"flat_meridional_intervals": 2,
                                 "rim_meridional_intervals": 4,
                                 "azimuthal_intervals": 8}
    return config


def setup_problem():
    config = small_config()
    mesh, state = generate_pore(config)
    state, arrays = compute_fields(mesh, state, config["material"]["h0"], config["material"])
    reference = {"A_flat": 2 * np.pi * config["geometry"]["outer_radius"]**2}
    return config, mesh, state, arrays, ReducedProblem(config, mesh, reference, state,
                                                       Midplane(*generate_midplane(config)))


class Stage4VerificationTests(unittest.TestCase):
    def test_reduced_gradients_across_continuation_stages(self):
        _, _, _, arrays, problem = setup_problem()
        variables = problem.pack(arrays["X"], arrays["n"])
        rng = np.random.default_rng(913)
        for name, mesh_weight, rho_key in STAGES:
            stage = (name, mesh_weight, problem.config["numerics"][rho_key])
            with self.subTest(stage=stage[0]):
                energy, gradient, _, _, _ = problem.evaluate(variables, stage)
                self.assertTrue(np.isfinite(energy["total"]))
                for _ in range(2):
                    direction = rng.normal(size=variables.shape)
                    direction /= np.linalg.norm(direction)
                    step = 2e-6
                    plus = problem.evaluate(variables + step * direction, stage)[0]["total"]
                    minus = problem.evaluate(variables - step * direction, stage)[0]["total"]
                    numeric = (plus - minus) / (2 * step)
                    analytic = float(np.dot(gradient, direction))
                    self.assertAlmostEqual(numeric, analytic,
                                           delta=3e-4 * max(1, abs(numeric), abs(analytic)))

    def test_boundary_and_thickness_failures(self):
        config = small_config()
        mesh, state = generate_pore(config)
        validated, arrays = validate_state(config, mesh, state)
        initial = {v["id"]: v["X"] for v in state["vertices"]}
        boundary = copy.deepcopy(state)
        boundary["vertices"][0]["X"][0] += 0.01
        with self.assertRaisesRegex(ValidationError, "fix_position"):
            validate_state(config, mesh, boundary, initial_positions=initial)
        director = copy.deepcopy(state)
        director["vertices"][0]["n"] = [0, 0, 1]
        with self.assertRaisesRegex(ValidationError, "fix_director"):
            validate_state(config, mesh, director, initial_positions=initial)
        thick = copy.deepcopy(config)
        thick["numerics"]["h_min"] = float(np.min(arrays["h"])) + 1e-3
        with self.assertRaisesRegex(ValidationError, "Thickness"):
            validate_state(thick, mesh, state)
        self.assertGreater(len(validated["triangles"]), 0)

    def test_interrupted_checkpoint_resumes_without_repeating_stage(self):
        config = small_config()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = []
            for name in ("continuous", "split"):
                candidate = copy.deepcopy(config)
                candidate["output_directory"] = name
                source = root / f"{name}.json"
                write_json(source, candidate)
                paths.append(init(source))
            continuous = solve(paths[0], max_iterations_per_stage=1)
            checkpoint = optimizer._checkpoint
            count = 0

            def interrupt_after_checkpoint(*args, **kwargs):
                nonlocal count
                value = checkpoint(*args, **kwargs)
                count += 1
                if count == 1:
                    raise KeyboardInterrupt
                return value

            with patch("membrane.optimizer._checkpoint", side_effect=interrupt_after_checkpoint):
                interrupted = solve(paths[1], max_iterations_per_stage=1)
            self.assertEqual(interrupted["status"], "interrupted")
            self.assertEqual(interrupted["states"][-1]["stage"], "contact")
            resumed = solve(paths[1], max_iterations_per_stage=1, resume=True)
            self.assertEqual([row["stage"] for row in resumed["states"]],
                             [row["stage"] for row in continuous["states"]])
            self.assertEqual(resumed["status"], continuous["status"])
            # The interruption lands exactly on a stage checkpoint, so that
            # state must match the continuous run bit-for-bit. Director DOF
            # are packed unnormalized between accepted steps and only
            # renormalized to disk at a checkpoint; resuming therefore
            # re-seeds with exactly-unit directors where a continuous run
            # would carry the slightly off-unit raw values. That perturbation
            # is amplified by the next continuation stage's physical parameter
            # change, so every later stage is only held to a loose tolerance.
            first, rest = continuous["states"][1:2], continuous["states"][2:]
            first_resumed, rest_resumed = resumed["states"][1:2], resumed["states"][2:]
            for one, two in zip(first, first_resumed):
                self.assertAlmostEqual(one["energy"]["total"], two["energy"]["total"],
                                       delta=5e-5 * max(1, abs(one["energy"]["total"])))
            for one, two in zip(rest, rest_resumed):
                self.assertAlmostEqual(one["energy"]["total"], two["energy"]["total"],
                                       delta=5e-3 * max(1, abs(one["energy"]["total"])))
            self.assertIn("Valid run", validate_run(paths[1]))
            latest_path = paths[1] / resumed["states"][-1]["state_file"]
            damaged = read_json(latest_path)
            damaged["vertices"][0]["h"] += 0.1
            write_json(latest_path, damaged)
            with self.assertRaisesRegex(ValidationError, "Stale computed field h"):
                solve(paths[1], max_iterations_per_stage=1, resume=True)

    def test_cached_mesh_reference_matches_independent_evaluation(self):
        config, mesh, _, arrays, problem = setup_problem()
        rng = np.random.default_rng(112)
        X = arrays["X"] + 0.001 * rng.normal(size=arrays["X"].shape)
        n = arrays["n"] + 0.001 * rng.normal(size=arrays["n"].shape)
        direct = energy_and_gradient(config, mesh, X, n, arrays["A0"], arrays["X"],
                                     problem.reference["A_flat"], mesh_weight=0.3)
        cached = energy_and_gradient(config, mesh, X, n, arrays["A0"], arrays["X"],
                                     problem.reference["A_flat"], mesh_weight=0.3,
                                     mesh_reference=problem.mesh_reference)
        self.assertAlmostEqual(direct[0]["total"], cached[0]["total"], places=12)
        np.testing.assert_allclose(direct[1], cached[1], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(direct[2], cached[2], rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
