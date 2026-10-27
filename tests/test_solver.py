import json
from pathlib import Path
import tempfile
import unittest

from membrane.cli import init, validate_run
from membrane.optimizer import ReducedProblem, STAGES, solve
from membrane.geometry import generate_pore, generate_pressure_closure, compute_fields
import numpy as np


def _small_problem(example="reference_pore.json"):
    config = json.loads((Path(__file__).resolve().parents[1] / "examples" / example).read_text(encoding="utf-8"))
    config["mesh_resolution"] = {"flat_meridional_intervals": 2,
                                 "rim_meridional_intervals": 4,
                                 "azimuthal_intervals": 8}
    mesh, state = generate_pore(config)
    state, arrays = compute_fields(mesh, state, config["material"]["h0"], config["material"])
    reference = {"A_flat": 2 * np.pi * config["geometry"]["outer_radius"]**2}
    pressure_closure = (generate_pressure_closure(mesh, config)
                        if config["loads"]["pressure"]["closure_mesh_file"] else None)
    problem = ReducedProblem(config, mesh, reference, state, pressure_closure)
    variables = problem.pack(arrays["X"], arrays["n"])
    return problem, variables


class SolverTests(unittest.TestCase):
    def test_reduced_gradient_matches_finite_differences(self):
        problem, variables = _small_problem()
        stage = STAGES[0] + (0.0, 0.0)
        energy, gradient, _, _, _ = problem.evaluate(variables, stage)
        rng = np.random.default_rng(14)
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
            self.assertIn("closure", [entry["stage"] for entry in result["states"]])
            local_energy = result["states"][1]["energy"]
            self.assertAlmostEqual(iterations[0]["energy_physical"],
                                   local_energy["membrane_excess"] + local_energy["stretch"]
                                   + local_energy["tension"] + local_energy["boundary"]
                                   + local_energy["external"])
            self.assertIn("Valid run", validate_run(directory))
            resumed = solve(directory, max_iterations_per_stage=1, resume=True, trace_iterations=True)
            self.assertGreater(len(resumed["states"]), len(result["states"]))
            self.assertIn("kkt", resumed)
            resumed_trace = (directory / "optimizer_trace.jsonl").read_text(encoding="utf-8")
            self.assertEqual(resumed_trace.count('"event": "run_start"'), 2)
            self.assertIn("Valid run", validate_run(directory))


if __name__ == "__main__":
    unittest.main()
