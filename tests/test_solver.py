import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from membrane.cli import init, validate_run
from membrane.optimizer import (ReducedProblem, STAGES, solve, _active_normals,
                                _cone_directions, _normal_matrix, _kkt_diagnostics,
                                _choose_candidate, _run_at_params)
from membrane.geometry import generate_pore, compute_fields
import numpy as np


class SolverTests(unittest.TestCase):
    def test_equilibrium_selection_respects_energy_window(self):
        problem = SimpleNamespace(config={"tolerances": {
            "force": 0.1, "director_torque": 0.1, "stretch_residual": 1e-4}})
        candidates = [(value, None, None, None,
                       {"force_max": force, "director_torque_max": force,
                        "stretch_residual_max": 0.0},
                       1.0, "test", None)
                      for value, force in ((10.0, 3.0), (10.05, 1.0),
                                           (10.11, 0.2))]
        def diagnostic(_, __, ___, row):
            return row
        with patch("membrane.optimizer._kkt_diagnostics", side_effect=diagnostic):
            chosen, minimum = _choose_candidate(problem, candidates,
                                                 "equilibrium", 0.1)
            self.assertEqual(minimum, 10.0)
            self.assertEqual(chosen[0], 10.05)
            chosen, _ = _choose_candidate(problem, candidates, "energy", 0.1)
            self.assertEqual(chosen[0], 10.0)

    def test_active_qp_tangent_direction(self):
        gradient = np.array([2., -1.])
        matrix, gram, rhs = _normal_matrix([np.array([1., 0.])], gradient)
        directions = _cone_directions(gradient, [], matrix, gram, rhs)
        self.assertTrue(directions)
        for direction, _ in directions:
            self.assertLess(np.dot(gradient, direction), 0)
            self.assertGreaterEqual(np.min(matrix @ direction), -1e-10)
        self.assertLess(directions[0][0][0], 1e-3)

    def test_kkt_with_more_than_256_active_constraints(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "examples" / "reference_pore.json").read_text(encoding="utf-8"))
        config["mesh_resolution"] = {"flat_meridional_intervals": 2,
                                     "rim_meridional_intervals": 4,
                                     "azimuthal_intervals": 8}
        config["numerics"]["epsilon_q"] = 0.999999
        mesh, state = generate_pore(config)
        state, arrays = compute_fields(mesh, state, config["material"]["h0"])
        from membrane.constraints import certificate
        q_ref, _, _ = certificate(arrays["X"], arrays["Y"], arrays["faces"],
                                  None, config["numerics"]["epsilon_q"], arrays["triangle_ids"])
        reference = {"A_flat": 2 * np.pi * config["geometry"]["outer_radius"]**2,
                     "q_ref": [{"triangle_id": name, "values": row.tolist()}
                               for name, row in zip(arrays["triangle_ids"], q_ref)]}
        problem = ReducedProblem(config, mesh, reference, state)
        variables = problem.pack(arrays["X"], arrays["n"], arrays["alpha"])
        _, gradient, diagnostic, _, _, _ = problem.evaluate(variables, STAGES[-1])
        normals, _, count = _active_normals(problem, variables)
        self.assertGreater(count, 256)
        self.assertEqual(len(normals), count)
        self.assertNotEqual(_kkt_diagnostics(problem, variables, gradient, diagnostic)["status"],
                            "not_evaluated")

    def test_alpha_closure_moves_only_area_strain(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "examples" / "reference_pore.json").read_text(encoding="utf-8"))
        config["mesh_resolution"] = {"flat_meridional_intervals": 2,
                                     "rim_meridional_intervals": 4,
                                     "azimuthal_intervals": 8}
        mesh, state = generate_pore(config)
        state, arrays = compute_fields(mesh, state, config["material"]["h0"])
        from membrane.constraints import certificate
        q_ref, _, _ = certificate(arrays["X"], arrays["Y"], arrays["faces"],
                                  None, config["numerics"]["epsilon_q"], arrays["triangle_ids"])
        reference = {"A_flat": 2 * np.pi * config["geometry"]["outer_radius"]**2,
                     "q_ref": [{"triangle_id": name, "values": row.tolist()}
                               for name, row in zip(arrays["triangle_ids"], q_ref)]}
        problem = ReducedProblem(config, mesh, reference, state)
        stage = next(s for s in STAGES if s[0] == "alpha_closure")
        variables = problem.pack(arrays["X"], arrays["n"], arrays["alpha"])
        energy, gradient, diagnostic, _, _, _ = problem.evaluate(variables, stage)
        result, final, full_gradient, _, accepted, _ = _run_at_params(
            problem, variables, energy, gradient, diagnostic, [], stage, 20,
            None, "legacy", 1e-5, "energy", 0.1, None)
        self.assertGreater(accepted, 0)
        self.assertIsNone(problem.variable_mask)
        np.testing.assert_array_equal(result[:problem.na], variables[:problem.na])
        self.assertGreater(np.max(np.abs(result[problem.na:] - variables[problem.na:])), 0)
        self.assertLess(final["closure"], energy["closure"])
        self.assertEqual(len(full_gradient), len(variables))

    def test_reduced_gradient_with_cylindrical_throat(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "examples" / "reference_pore.json").read_text(encoding="utf-8"))
        config["mesh_resolution"] = {"flat_meridional_intervals": 2,
                                     "rim_meridional_intervals": 4,
                                     "azimuthal_intervals": 8}
        mesh, state = generate_pore(config)
        state, arrays = compute_fields(mesh, state, config["material"]["h0"])
        from membrane.constraints import certificate
        q_ref, _, _ = certificate(arrays["X"], arrays["Y"], arrays["faces"],
                                  None, config["numerics"]["epsilon_q"], arrays["triangle_ids"])
        reference = {"A_flat": 2 * np.pi * config["geometry"]["outer_radius"]**2,
                     "q_ref": [{"triangle_id": name, "values": row.tolist()}
                               for name, row in zip(arrays["triangle_ids"], q_ref)]}
        reference["q_ref"].reverse()  # IDs, not list order, determine the reference pairing.
        problem = ReducedProblem(config, mesh, reference, state)
        variables = problem.pack(arrays["X"], arrays["n"], arrays["alpha"])
        energy, gradient, _, _, _, _ = problem.evaluate(variables, STAGES[0])
        rng = np.random.default_rng(14)
        direction = rng.normal(size=variables.shape)
        direction /= np.linalg.norm(direction)
        eps = 1e-6
        plus = problem.evaluate(variables + eps * direction, STAGES[0])[0]["total"]
        minus = problem.evaluate(variables - eps * direction, STAGES[0])[0]["total"]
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
            self.assertGreaterEqual(result["kkt"]["active_terminal_constraints"], 0)
            self.assertGreater(len(result["states"]), 1)
            trace = [json.loads(line) for line in (directory / "optimizer_trace.jsonl").read_text(encoding="utf-8").splitlines()]
            iterations = [entry for entry in trace if entry["event"] == "iteration"]
            self.assertTrue(iterations)
            self.assertIn("alpha", iterations[0])
            self.assertIn("kkt_force_max", iterations[0])
            self.assertIn("closure_mid", [entry["stage"] for entry in result["states"]])
            local_energy = result["states"][1]["energy"]
            self.assertAlmostEqual(iterations[0]["energy_physical"],
                                   local_energy["membrane_excess"] + local_energy["stretch"]
                                   + local_energy["tension"] + local_energy["boundary"]
                                   + local_energy["external"])
            self.assertIn("max_alpha_step", iterations[0])
            self.assertIn("kkt_stretch_residual_max", iterations[0])
            self.assertIn("Valid run", validate_run(directory))
            resumed = solve(directory, max_iterations_per_stage=1, resume=True,
                            trace_iterations=True, active_method="sqp",
                            active_window=3e-4)
            self.assertGreater(len(resumed["states"]), len(result["states"]))
            self.assertIn("kkt", resumed)
            resumed_trace = (directory / "optimizer_trace.jsonl").read_text(encoding="utf-8")
            self.assertEqual(resumed_trace.count('"event": "run_start"'), 2)
            self.assertIn('"active_method": "sqp"', resumed_trace)
            self.assertIn('"active_window": 0.0003', resumed_trace)
            self.assertIn("Valid run", validate_run(directory))
