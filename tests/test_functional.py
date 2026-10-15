"""Independent directional-derivative checks of the P1 energy."""

import json
import copy
import math
from pathlib import Path
import unittest

import numpy as np

from membrane.closure import Closure
from membrane.functional import energy_and_gradient, terminal_ratio_gradient, _geometry
from membrane.constraints import wedge_polynomials
from membrane.geometry import compute_fields, generate_pore


class FunctionalTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "reference_pore.json"
        self.config = json.loads(path.read_text(encoding="utf-8"))
        self.config["mesh_resolution"] = {"flat_meridional_intervals": 4,
                                          "rim_meridional_intervals": 8,
                                          "azimuthal_intervals": 16}
        self.mesh, state = generate_pore(self.config)
        _, arrays = compute_fields(self.mesh, state, self.config["material"]["h0"])
        self.X, self.n = arrays["X"], arrays["n"]
        self.flat = 2 * math.pi * self.config["geometry"]["outer_radius"]**2

    def test_local_energy_directional_derivative(self):
        rng = np.random.default_rng(12)
        dX = rng.normal(size=self.X.shape)
        dn = rng.normal(size=self.n.shape)
        dX /= np.linalg.norm(dX)
        dn /= np.linalg.norm(dn)

        def evaluate(t):
            return energy_and_gradient(self.config, self.mesh, self.X + t * dX,
                                       self.n + t * dn, self.X, self.flat)

        energy, gx, gn, _ = evaluate(0)
        eps = 1e-5
        fd = (evaluate(eps)[0]["total"] - evaluate(-eps)[0]["total"]) / (2 * eps)
        analytic = float(np.sum(gx * dX) + np.sum(gn * dn))
        self.assertAlmostEqual(fd, analytic, delta=1e-5 * max(1, abs(fd)))

    def test_soft_boundaries_and_external_work_gradient(self):
        config, mesh = copy.deepcopy(self.config), copy.deepcopy(self.mesh)
        config["boundary_conditions"].extend([
            {"type": "position_spring", "group": "throat", "target": "initial", "stiffness": 0.3},
            {"type": "director_spring", "group": "throat", "vector": [0., 0., 1.], "stiffness": 0.2},
            {"type": "radial_spring", "group": "outer_top", "axis": [0., 0., 1.],
             "center": [0., 0., 0.], "radius": 20., "stiffness": 0.1},
        ])
        config["loads"]["nodal_forces"].append({"vertex_id": mesh["vertices"][30], "force": [0.1, -0.2, 0.3]})
        mesh["groups"].append({"id": "patch", "kind": "face_region",
                               "triangle_ids": [mesh["triangles"][5]["id"]]})
        config["loads"]["face_tractions"].append({"group": "patch", "traction": [0.2, 0.1, -0.3]})
        rng = np.random.default_rng(41)
        X = self.X + 0.01 * rng.normal(size=self.X.shape)
        n = self.n + 0.01 * rng.normal(size=self.n.shape)
        dX, dn = rng.normal(size=X.shape), rng.normal(size=n.shape)
        dX /= np.linalg.norm(dX)
        dn /= np.linalg.norm(dn)
        def evaluate(t):
            return energy_and_gradient(config, mesh, X + t * dX, n + t * dn,
                                       self.X, self.flat)
        _, gx, gn, _ = evaluate(0)
        eps = 1e-5
        fd = (evaluate(eps)[0]["total"] - evaluate(-eps)[0]["total"]) / (2 * eps)
        self.assertAlmostEqual(fd, np.sum(gx * dX) + np.sum(gn * dn),
                               delta=1e-5 * max(1, abs(fd)))

    def test_local_geometry_matches_initializer(self):
        _, state = generate_pore(self.config)
        _, arrays = compute_fields(self.mesh, state, self.config["material"]["h0"])
        fields = _geometry(arrays["X"], arrays["n"], arrays["faces"],
                           self.config["material"]["h0"])
        np.testing.assert_allclose(fields["J"], arrays["J"], atol=1e-12)
        np.testing.assert_allclose(fields["h"], arrays["h"], atol=1e-12)

    def test_rigid_translation_has_zero_internal_gradient(self):
        _, gx, _, _ = energy_and_gradient(self.config, self.mesh, self.X, self.n,
                                          self.X, self.flat)
        self.assertLess(np.linalg.norm(gx.sum(axis=0)), 1e-9)

    def test_rigid_rotation_preserves_energy(self):
        theta = 0.37
        R = np.array([[np.cos(theta), -np.sin(theta), 0],
                      [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        original = energy_and_gradient(self.config, self.mesh, self.X, self.n,
                                       self.X, self.flat, mesh_weight=1)[0]["total"]
        rotated = energy_and_gradient(self.config, self.mesh, self.X @ R.T,
                                      self.n @ R.T, self.X @ R.T, self.flat,
                                      mesh_weight=1)[0]["total"]
        self.assertAlmostEqual(original, rotated, places=9)

    def test_planar_splay_with_nonzero_curl(self):
        mesh = {"vertices": ["a", "b", "c", "d"],
                "triangles": [{"id": "t1", "vertex_ids": ["a", "b", "c"]},
                              {"id": "t2", "vertex_ids": ["a", "c", "d"]}]}
        X = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        alpha, beta = 0.02, 0.07
        parallel = np.column_stack((alpha * X[:, 0] - beta * X[:, 1],
                                    beta * X[:, 0] + alpha * X[:, 1]))
        n = np.column_stack((parallel, np.sqrt(1 - np.sum(parallel**2, axis=1))))
        state = {"vertices": [{"id": name, "X": X[i].tolist(), "n": n[i].tolist()}
                              for i, name in enumerate(mesh["vertices"])]}
        _, fields = compute_fields(mesh, state, 1.5)
        np.testing.assert_allclose(fields["J"], 2 * alpha, atol=1e-12)
        np.testing.assert_allclose(fields["h"], 1.5 - 1.5**2 * alpha, atol=1e-12)
        self.assertNotEqual(beta, 0)  # curl of the in-plane director is 2*beta

    def test_closure_thickness_chain_and_mesh_gauge(self):
        rng = np.random.default_rng(31)
        X = self.X + 0.002 * rng.normal(size=self.X.shape)
        n = self.n + 0.002 * rng.normal(size=self.n.shape)
        faces = np.asarray([[self.mesh["vertices"].index(v) for v in t["vertex_ids"]]
                            for t in self.mesh["triangles"]])
        closure = Closure(faces, self.X, self.config["numerics"]["ell_excl"])
        dX = rng.normal(size=X.shape)
        dn = rng.normal(size=n.shape)
        dX /= np.linalg.norm(dX)
        dn /= np.linalg.norm(dn)

        def evaluate(t):
            return energy_and_gradient(self.config, self.mesh, X + t * dX,
                                       n + t * dn, self.X, self.flat, closure,
                                       k_c=0.1, delta=0.2, mesh_weight=1)

        energy, gx, gn, _ = evaluate(0)
        eps = 1e-5
        fd = (evaluate(eps)[0]["total"] - evaluate(-eps)[0]["total"]) / (2 * eps)
        analytic = float(np.sum(gx * dX) + np.sum(gn * dn))
        self.assertAlmostEqual(fd, analytic, delta=2e-4 * max(1, abs(fd)))

    def test_terminal_constraint_gradient(self):
        faces = np.asarray([[self.mesh["vertices"].index(v) for v in t["vertex_ids"]]
                            for t in self.mesh["triangles"]])
        rng = np.random.default_rng(11)
        X = self.X + 0.001 * rng.normal(size=self.X.shape)
        n = self.n + 0.001 * rng.normal(size=self.n.shape)
        dX, dn = rng.normal(size=X.shape), rng.normal(size=n.shape)
        dX /= np.linalg.norm(dX)
        dn /= np.linalg.norm(dn)
        face_index, local_index = 25, 1
        def ratio(t):
            xx, nn = X + t * dX, n + t * dn
            fields = _geometry(xx, nn, faces, self.config["material"]["h0"])
            a, b, c = wedge_polynomials(xx, fields["Y"], faces)
            return a[face_index, local_index] + b[face_index, local_index] + c[face_index, local_index]
        qref = ratio(0)
        gx, gn = terminal_ratio_gradient(self.config, faces, X, n, qref, face_index, local_index)
        stencil = np.flatnonzero(np.any(np.isin(faces, faces[face_index]), axis=1))
        local_gx, local_gn = terminal_ratio_gradient(
            self.config, faces, X, n, qref, face_index, local_index,
            geometry=_geometry(X, n, faces, self.config["material"]["h0"]),
            incident_faces=stencil)
        np.testing.assert_allclose(local_gx, gx, atol=1e-12)
        np.testing.assert_allclose(local_gn, gn, atol=1e-12)
        eps = 1e-6
        fd = (ratio(eps) - ratio(-eps)) / (2 * eps) / qref
        self.assertAlmostEqual(fd, np.sum(gx * dX) + np.sum(gn * dn), places=5)
