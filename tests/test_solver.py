import json
from pathlib import Path
import tempfile
import unittest

from membrane.cli import init, validate_run
from membrane.optimizer import ReducedProblem, solve
from membrane.geometry import generate_pore, compute_fields
from membrane.midplane import Midplane, generate_midplane
import numpy as np


def _small_problem(example="reference_pore.json", **numerics):
    config = json.loads((Path(__file__).resolve().parents[1] / "examples" / example).read_text(encoding="utf-8"))
    config["numerics"].update(numerics)
    config["mesh_resolution"] = {"flat_meridional_intervals": 2,
                                 "rim_meridional_intervals": 4,
                                 "azimuthal_intervals": 8}
    mesh, state = generate_pore(config)
    state, arrays = compute_fields(mesh, state, config["material"]["h0"], config["material"])
    reference = {"A_flat": 2 * np.pi * config["geometry"]["outer_radius"]**2}
    problem = ReducedProblem(config, mesh, reference, state, Midplane(*generate_midplane(config)))
    rng = np.random.default_rng(3)
    # Nonzero multipliers, mid-surface heights and lipid scale exercise every
    # gradient block, not just the trivial ones at the initial point.
    problem.contact_lambda = rng.normal(0, 0.5, len(problem.X0))
    variables = problem.pack(arrays["X"], arrays["n"], rng.normal(0, 0.05, problem.nw), 1.01)
    if problem.curved:
        variables[-3 * len(problem.X0):] += rng.normal(0, 0.01, 3 * len(problem.X0))
        problem.volume_mu = rng.normal(0, 0.1, len(problem.volume_mu))
    return problem, variables


class SolverTests(unittest.TestCase):
    def test_reduced_gradient_matches_finite_differences(self):
        problem, variables = _small_problem()
        stage = ("contact", 0.7, 30.0)
        energy, gradient, _, _, _ = problem.evaluate(variables, stage)
        rng = np.random.default_rng(14)
        direction = rng.normal(size=variables.shape)
        direction /= np.linalg.norm(direction)
        eps = 1e-6
        plus = problem.evaluate(variables + eps * direction, stage)[0]["total"]
        minus = problem.evaluate(variables - eps * direction, stage)[0]["total"]
        self.assertAlmostEqual((plus - minus) / (2 * eps), np.dot(gradient, direction), places=5)

    def test_prism_law_has_no_director_unknowns_and_exact_gradient(self):
        problem, variables = _small_problem(thickness_law="prism", face_volume_stiffness=5.0)
        self.assertEqual(problem.na, problem.nxc)
        stage = ("contact", 0.7, 30.0)
        energy, gradient, diagnostic, X, n = problem.evaluate(variables, stage)
        self.assertEqual(energy["tail_bend"], 0.0)
        self.assertGreater(energy["face_volume"], 0.0)
        Y = problem.tail_ends(variables)
        chord = (Y - X) / np.linalg.norm(Y - X, axis=1)[:, None]
        np.testing.assert_allclose(n, chord, atol=1e-12)
        fixed = problem.fixed_n
        np.testing.assert_allclose(n[fixed], problem.fixed_n_values[fixed], atol=1e-12)
        rng = np.random.default_rng(15)
        for _ in range(3):
            direction = rng.normal(size=variables.shape)
            direction /= np.linalg.norm(direction)
            eps = 1e-6
            plus = problem.evaluate(variables + eps * direction, stage)[0]["total"]
            minus = problem.evaluate(variables - eps * direction, stage)[0]["total"]
            self.assertAlmostEqual((plus - minus) / (2 * eps), np.dot(gradient, direction), places=5)

    def test_prism_face_volume_constraint_gradient(self):
        problem, variables = _small_problem(thickness_law="prism", volume_constraint="face")
        self.assertEqual(len(problem.volume_mu), len(problem.faces))
        stage = ("contact", 0.7, 30.0)
        _, gradient, _, _, _ = problem.evaluate(variables, stage)
        rng = np.random.default_rng(16)
        for _ in range(3):
            direction = rng.normal(size=variables.shape)
            direction /= np.linalg.norm(direction)
            eps = 1e-6
            plus = problem.evaluate(variables + eps * direction, stage)[0]["total"]
            minus = problem.evaluate(variables - eps * direction, stage)[0]["total"]
            self.assertAlmostEqual((plus - minus) / (2 * eps), np.dot(gradient, direction), places=5)
        c, _ = problem.volume_terms(variables)
        self.assertEqual(c.shape, (len(problem.faces),))

    def test_prism_tail_smoothing_gradient(self):
        problem, variables = _small_problem(thickness_law="prism", volume_constraint="face", tail_smoothing=0.5,
                                            tail_variance=3.0, focus_min=0.0)
        stage = ("contact", 0.7, 30.0)
        energy, gradient, _, _, _ = problem.evaluate(variables, stage)
        rng = np.random.default_rng(5)
        variables = variables + 1e-3 * rng.normal(size=variables.shape)
        energy, gradient, _, _, _ = problem.evaluate(variables, stage)
        self.assertGreater(energy["tail_smooth"], 0.0)
        self.assertGreater(energy["tail_variance"], 0.0)
        direction = rng.normal(size=variables.shape)
        direction /= np.linalg.norm(direction)
        eps = 1e-6
        plus = problem.evaluate(variables + eps * direction, stage)[0]["total"]
        minus = problem.evaluate(variables - eps * direction, stage)[0]["total"]
        self.assertAlmostEqual((plus - minus) / (2 * eps), np.dot(gradient, direction), places=5)

    def test_relaxed_zone_diagnostics_keep_exact_gradient(self):
        for mode in ("closure", "volume", "soft", "pool", "soft+pool"):
            problem, variables = _small_problem(thickness_law="prism", volume_constraint="face",
                                                relax_zone=1.6, relax_mode=mode, soft_contact_stiffness=5.0)
            self.assertTrue(np.any(problem.contact_mask == 0) or np.any(problem.volume_mask == 0))
            problem.volume_mu = np.random.default_rng(3).normal(size=problem.volume_mu.shape)
            if "pool" in mode:
                self.assertIsNotNone(problem.pool_idx)
            stage = ("contact", 0.7, 30.0)
            _, gradient, _, _, _ = problem.evaluate(variables, stage)
            rng = np.random.default_rng(17)
            direction = rng.normal(size=variables.shape)
            direction /= np.linalg.norm(direction)
            eps = 1e-6
            plus = problem.evaluate(variables + eps * direction, stage)[0]["total"]
            minus = problem.evaluate(variables - eps * direction, stage)[0]["total"]
            self.assertAlmostEqual((plus - minus) / (2 * eps), np.dot(gradient, direction), places=5)

    def test_stage_checkpoints_and_resume(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "examples" / "reference_pore.json").read_text(encoding="utf-8"))
        config["mesh_resolution"] = {"flat_meridional_intervals": 2,
                                     "rim_meridional_intervals": 4,
                                     "azimuthal_intervals": 8}
        config["output_directory"] = "run"
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "config.json"
            source.write_text(json.dumps(config), encoding="utf-8")
            directory = init(source)
            result = solve(directory, max_iterations_per_stage=1, trace_iterations=True)
            self.assertEqual(result["status"], "failed")
            self.assertIn(result["kkt"]["status"], ("converged", "failed", "not_evaluated"))
            self.assertGreater(len(result["states"]), 1)
            trace = [json.loads(line) for line in (directory / "optimizer_trace.jsonl").read_text(encoding="utf-8").splitlines()]
            iterations = [entry for entry in trace if entry["event"] == "iteration"]
            self.assertTrue(iterations)
            self.assertIn("alpha", iterations[0])
            self.assertIn("kkt_force_max", iterations[0])
            self.assertIn("tighten", [entry["stage"] for entry in result["states"]])
            local_energy = result["states"][1]["energy"]
            last_contact = [entry for entry in iterations if entry["stage"] == "contact"][-1]
            self.assertAlmostEqual(last_contact["energy_physical"],
                                   local_energy["membrane_excess"] + local_energy["stretch"]
                                   + local_energy["tension"])
            self.assertIn("Valid run", validate_run(directory))
            resumed = solve(directory, max_iterations_per_stage=1, resume=True, trace_iterations=True)
            self.assertGreater(len(resumed["states"]), len(result["states"]))
            self.assertIn("kkt", resumed)
            resumed_trace = (directory / "optimizer_trace.jsonl").read_text(encoding="utf-8")
            self.assertEqual(resumed_trace.count('"event": "run_start"'), 2)
            self.assertIn("Valid run", validate_run(directory))


if __name__ == "__main__":
    unittest.main()
