"""Checks for the cylindrical bilayer (tube) initialization and its solver
variables: two monolayer sheets, radially sliding end rings with radial
directors, one lipid-number scale per sheet and a cylindrical mid surface."""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from membrane.cli import init, validate_run
from membrane.formats import ValidationError, read_json, write_json
from membrane.geometry import compute_fields, face_components, generate_tube
from membrane.midplane import Midplane, generate_midplane_tube
from membrane.optimizer import ReducedProblem, solve
from membrane.validation import validate_state


ROOT = Path(__file__).resolve().parents[1]


def small_config():
    config = read_json(ROOT / "examples" / "reference_tube.json")
    config["geometry"]["tube_length"] = 8.0
    config["mesh_resolution"] = {"axial_intervals": 8, "azimuthal_intervals": 42}
    return config


class TubeTests(unittest.TestCase):
    def test_generated_tube_is_two_sheets_touching_the_mid_cylinder(self):
        config = small_config()
        mesh, state = generate_tube(config)
        computed, arrays = validate_state(config, mesh, state)
        component = face_components(arrays["faces"])
        self.assertEqual(component.max(), 1)
        self.assertEqual(sum(g["kind"] == "boundary" for g in mesh["groups"]), 4)
        # Face normals point along the director (into the bilayer).
        n_face = arrays["n"][arrays["faces"]].mean(axis=1)
        self.assertTrue(np.all(np.einsum("ij,ij->i", n_face, arrays["N"]) > 0.99))
        # Initial tail ends of both sheets lie on the mid cylinder (up to the
        # chord error of the polygonal M).
        mid = Midplane(*generate_midplane_tube(config))
        gap = mid.gap_and_gradient(arrays["Y"], np.zeros(len(mid.P0)))[0]
        self.assertLess(np.abs(gap).max(), 0.05)
        self.assertGreater(arrays["h"].min(), config["numerics"]["h_min"])

    def test_bending_energy_of_the_initial_cylinder(self):
        # Splay excess of a bilayer cylinder: 2 * B/2 * (1/R)^2 * 2 pi R L =
        # 2 pi B L / R (the J0 terms of the two sheets cancel).
        config = read_json(ROOT / "examples" / "reference_tube.json")
        problem, variables = _problem(config, perturb=False)
        energy = problem.evaluate(variables, ("contact", 1.0, 10.0))[0]
        g, B = config["geometry"], config["material"]["B"]
        expected = 2 * math.pi * B * g["tube_length"] / g["tube_radius"]
        self.assertAlmostEqual(energy["membrane_excess"] / expected, 1.0, delta=0.03)

    def test_boundary_rules_must_remove_rigid_modes_and_keep_directors_radial(self):
        config = small_config()
        mesh, state = generate_tube(config)
        sliding_only = dict(config, boundary_conditions=[
            r for r in config["boundary_conditions"] if r["type"] == "radial_slide"])
        validate_state(sliding_only, mesh, state)
        free_ring = dict(config, boundary_conditions=[
            r for r in config["boundary_conditions"]
            if not (r["type"] == "radial_slide" and r["group"] == "outer_leaflet_top")])
        with self.assertRaisesRegex(ValidationError, "requires radial_slide"):
            validate_state(free_ring, mesh, state)
        directors_only = dict(config, boundary_conditions=[
            r for r in config["boundary_conditions"] if r["type"] == "fix_director_radial"])
        with self.assertRaisesRegex(ValidationError, "requires radial_slide"):
            validate_state(directors_only, mesh, state)

    def test_reduced_gradient_matches_finite_differences(self):
        problem, variables = _problem(small_config())
        self.assertEqual(problem.ns, 2)
        self.assertEqual(problem.nr, 4 * 42)
        stage = ("contact", 0.7, 30.0)
        _, gradient, _, _, _ = problem.evaluate(variables, stage)
        rng = np.random.default_rng(21)
        for block in (slice(None), slice(problem.nx, problem.nxc), slice(-problem.ns, None)):
            direction = np.zeros_like(variables)
            direction[block] = rng.normal(size=direction[block].shape)
            direction /= np.linalg.norm(direction)
            eps = 1e-6
            plus = problem.evaluate(variables + eps * direction, stage)[0]["total"]
            minus = problem.evaluate(variables - eps * direction, stage)[0]["total"]
            self.assertAlmostEqual((plus - minus) / (2 * eps), np.dot(gradient, direction), places=5)

    def test_point_just_outside_a_convex_edge_stays_on_the_near_side(self):
        mid = Midplane(*generate_midplane_tube(small_config()))
        # Points slightly outside the polygonal cylinder, over its edges and
        # vertices, project into no adjacent face but into far-side faces.
        P = mid.P0[np.abs(mid.P0[:, 2]) < 3]
        Y = P * np.array([1.01, 1.01, 1.0])
        g = mid.gap_and_gradient(Y, np.zeros(len(mid.P0)))[0]
        self.assertLess(np.abs(g).max(), 0.2)

    def test_init_solve_and_validate_run(self):
        config = small_config()
        config["output_directory"] = "run"
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "config.json"
            write_json(source, config)
            directory = init(source)
            self.assertEqual(read_json(directory / "reference.json")["A_flat"], 0.0)
            result = solve(directory, max_iterations_per_stage=3)
            state = read_json(directory / result["states"][-1]["state_file"])
            self.assertEqual(len(state["lipid_scale"]), 2)
            self.assertEqual(len(result["states"][-1]["diagnostics"]["lipid_scale"]), 2)
            self.assertIn("Valid run", validate_run(directory))


def _problem(config, perturb=True):
    mesh, state = generate_tube(config)
    state, arrays = compute_fields(mesh, state, config["material"]["h0"], config["material"])
    problem = ReducedProblem(config, mesh, {"A_flat": 0.0}, state,
                             Midplane(*generate_midplane_tube(config)))
    if not perturb:
        return problem, problem.pack(arrays["X"], arrays["n"])
    rng = np.random.default_rng(4)
    problem.contact_lambda = rng.normal(0, 0.5, len(problem.X0))
    variables = problem.pack(arrays["X"], arrays["n"], rng.normal(0, 0.05, problem.nw), [1.01, 0.99])
    variables[:problem.na] += rng.normal(0, 0.01, problem.na)
    return problem, variables


if __name__ == "__main__":
    unittest.main()
