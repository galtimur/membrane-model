"""Checks for the inter-monolayer mid surface and the tail-end contact term."""

import json
from pathlib import Path
import unittest

import numpy as np

from membrane.functional import energy_and_gradient
from membrane.geometry import compute_fields, generate_pore
from membrane.midplane import Midplane, generate_midplane


ROOT = Path(__file__).resolve().parents[1]


def _config():
    config = json.loads((ROOT / "examples" / "reference_pore.json").read_text(encoding="utf-8"))
    config["mesh_resolution"] = {"flat_meridional_intervals": 4,
                                 "rim_meridional_intervals": 8,
                                 "azimuthal_intervals": 16}
    return config


class MidplaneTests(unittest.TestCase):
    def setUp(self):
        self.config = _config()
        self.mid = Midplane(*generate_midplane(self.config))
        self.rng = np.random.default_rng(5)

    def test_generated_midplane_is_oriented_and_covers_the_frame(self):
        self.assertTrue(np.all(self.mid.nu_f[:, 2] > 0.999))
        # The frame's tail ends lie on the circle r = outer_radius; they must
        # project inside M, not onto the extrapolated boundary.
        theta = np.linspace(0, 2 * np.pi, 500, endpoint=False)
        r = self.config["geometry"]["outer_radius"]
        Y = np.stack((r * np.cos(theta), r * np.sin(theta), np.zeros_like(theta)), axis=1)
        _, b = self.mid.locate(Y)
        self.assertGreaterEqual(b.min(), -1e-12)

    def test_flat_midplane_gap_is_height(self):
        Y = self.rng.uniform(-15, 15, (200, 3))
        g, dg, _, _ = self.mid.gap_and_gradient(Y, np.zeros(len(self.mid.P0)))
        np.testing.assert_allclose(g, Y[:, 2], atol=1e-12)
        np.testing.assert_allclose(dg, np.tile([0, 0, 1.0], (200, 1)), atol=1e-12)

    def test_point_location_does_not_depend_on_cache(self):
        Y = self.rng.uniform(-15, 15, (300, 3))
        w = self.rng.normal(0, 0.1, len(self.mid.P0))
        g1 = self.mid.gap_and_gradient(Y, w)[0]
        self.mid.assign = self.rng.integers(len(self.mid.faces), size=len(Y))
        g2 = self.mid.gap_and_gradient(Y, w)[0]
        np.testing.assert_allclose(g1, g2, atol=1e-12)

    def test_bending_regularization_gradient_and_invariants(self):
        w = self.rng.normal(0, 0.1, len(self.mid.P0))
        energy, grad = self.mid.regularization(w, 3.0)
        direction = self.rng.normal(size=w.shape)
        eps = 1e-6
        numeric = (self.mid.regularization(w + eps * direction, 3.0)[0]
                   - self.mid.regularization(w - eps * direction, 3.0)[0]) / (2 * eps)
        self.assertAlmostEqual(numeric, float(np.dot(grad, direction)), places=6)
        # A tilted plane and a translation cost nothing (free boundary).
        tilt = 0.3 * self.mid.P0[:, 0] + 0.2 * self.mid.P0[:, 1] + 1.0
        self.assertLess(self.mid.regularization(tilt, 3.0)[0], 1e-20)

    def test_free_node_regularization_has_no_bias(self):
        # Free (tail-less) nodes: an inner disc, boundary ring included. For
        # any heights of the carried nodes the free part admits a zero-energy
        # (harmonic, Neumann at the hole) extension, and it is unique.
        r = np.hypot(self.mid.P0[:, 0], self.mid.P0[:, 1])
        free = r < 4.0
        stiffness = 3.0
        w = self.rng.normal(0, 0.3, len(self.mid.P0))
        _, g0 = self.mid.regularization(np.zeros_like(w), stiffness, free)
        columns = []
        for k in np.nonzero(free)[0]:
            e = np.zeros_like(w)
            e[k] = 1.0
            columns.append(self.mid.regularization(e, stiffness, free)[1][free] - g0[free])
        H = np.array(columns).T  # Hessian block over free nodes (energy is quadratic)
        w_free = w.copy()
        w_free[free] = 0.0
        rhs = self.mid.regularization(w_free, stiffness, free)[1][free]
        w_free[free] = np.linalg.solve(H, -rhs)
        self.assertLess(self.mid.regularization(w_free, stiffness, free)[0], 1e-18)
        self.assertGreater(np.linalg.eigvalsh((H + H.T) / 2).min(), 1e-9)

    def test_attachment_counts_tail_area(self):
        Y = self.rng.uniform(-10, 10, (2000, 3))
        Y[:, 2] = 0.0
        weight = np.full(len(Y), 400.0 / len(Y))  # 400 nm^2 of tails on a 20x20 square
        ratio = self.mid.attachment(Y, weight)
        r = np.hypot(self.mid.P0[:, 0], self.mid.P0[:, 1])
        self.assertAlmostEqual(np.sum(ratio * self.mid.vertex_area), 400.0, places=6)
        self.assertEqual(np.max(ratio[r > 16]), 0.0)

    def test_fitted_midplane_covers_tail_ends(self):
        import tempfile
        from membrane.cli import build_midplane
        from membrane.formats import read_json, write_json
        from membrane.validation import validate_midplane
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "config.json"
            write_json(source, self.config)
            out = Path(temp) / "midplane.json"
            build_midplane(source, out)
            document = read_json(out)
        mesh, state = generate_pore(self.config)
        validate_midplane(mesh, document)
        _, arrays = compute_fields(mesh, state, self.config["material"]["h0"], self.config["material"])
        fitted = Midplane.from_document(document)
        _, b = fitted.locate(arrays["Y"])
        self.assertGreaterEqual(b.min(), -1e-9)
        # Symmetric bilayer: the fitted mid surface is the plane z = 0.
        self.assertLess(np.abs(fitted.P0[:, 2]).max(), 1e-9)
        self.assertTrue(np.all(fitted.nu_f[:, 2] > 0.999))

    def test_contact_energy_gradient(self):
        config = self.config
        mesh, state = generate_pore(config)
        _, arrays = compute_fields(mesh, state, config["material"]["h0"], config["material"])
        X = arrays["X"] + self.rng.normal(0, 0.02, arrays["X"].shape)
        n = arrays["n"] + self.rng.normal(0, 0.05, arrays["n"].shape)
        contact = dict(midplane=self.mid, w=self.rng.normal(0, 0.05, len(self.mid.P0)),
                       lam=self.rng.normal(0, 1, len(X)), rho=50.0,
                       weight=np.full(len(X), 0.3), m_stiffness=10.0)
        dX, dn = self.rng.normal(size=X.shape), self.rng.normal(size=n.shape)
        dw = self.rng.normal(size=contact["w"].shape)

        def total(t, ds=0.0):
            c = dict(contact, w=contact["w"] + t * dw)
            return energy_and_gradient(config, mesh, X + t * dX, n + t * dn, arrays["A0"],
                                       arrays["X"], 1.0, 0.0, None, 1.02 * np.exp(ds), c)

        energy, gx, gn, fields = total(0.0)
        eps = 1e-6
        numeric = (total(eps)[0]["total"] - total(-eps)[0]["total"]) / (2 * eps)
        analytic = np.sum(gx * dX) + np.sum(gn * dn) + np.dot(fields["grad_w"], dw)
        self.assertAlmostEqual(numeric, analytic, delta=1e-5 * max(1, abs(numeric)))
        numeric_s = (total(0, eps)[0]["total"] - total(0, -eps)[0]["total"]) / (2 * eps)
        self.assertAlmostEqual(numeric_s, fields["dF_dlog_s"], delta=1e-5 * max(1, abs(numeric_s)))


if __name__ == "__main__":
    unittest.main()
