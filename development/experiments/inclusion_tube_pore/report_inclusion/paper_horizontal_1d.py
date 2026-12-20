"""paper_horizontal_1d.py : one-dimensional check of the horizontal region of the Akimov et al. (2017) model
for a cylindrical inclusion (radius r, hydrophobic height H = 2 h0 + dH), both monolayers (mirror).

Unknowns on rho in [r, R_out]: director in-plane component n(rho), area strain alpha(rho).
Paper's linear law with h = h0 (tail ends along the director):
    H(rho) = h0 - h0^2/2 * div n - h0 * alpha          (height of the neutral surface above the midplane)
    t = n - H'                                           (tilt of the director against the surface slope)
    div n = n' + n/rho,   J = -div n,  (div n + J0)^2 - J0^2 = (J - J0)^2 - J0^2   (our sign convention)
Density per unit base area (monolayer), our convention (AGENTS.md):
    B/2 [(div n + J0)^2 - J0^2] + kt/2 t^2 + K_a/2 alpha^2
Measure: dA0 = dA/(1+alpha) with dA = 2 pi rho drho (our convention, `measure="dA0"`), or dA = 2 pi rho drho
(paper, `measure="dA"`).  Boundary conditions:
    wall rho = r : H(r) = H_w/2 (neutral surface at the inclusion wall), director free;
    rho = R_out  : n = alpha = 0 (flat, undeformed far field, sigma_m = 0).
Total energy F = 2 * monolayer (mirror).  Unlike the 3D solver, the 1D model is small-slope (t^2 instead of
|n - N|^2) and uses the linear thickness law of the paper with h = h0 (the 3D `linear` option keeps
h0^2/2 J and -h0 alpha nonlinear in alpha).

Usage: paper_horizontal_1d.py [out.csv]
"""
import csv, sys
from pathlib import Path
import numpy as np

B, KT, KA, J0, H0, ROUT = 10.3, 9.888, 32.8776, -0.091, 1.45, 25.0
N = 200


def d1_matrix(x):
    n = len(x); D = np.zeros((n, n))
    for i in range(1, n - 1):
        h1, h2 = x[i] - x[i - 1], x[i + 1] - x[i]
        D[i, i - 1] = -h2 / (h1 * (h1 + h2)); D[i, i] = (h2 - h1) / (h1 * h2); D[i, i + 1] = h1 / (h2 * (h1 + h2))
    h1, h2 = x[1] - x[0], x[2] - x[1]
    D[0, 0] = -(2 * h1 + h2) / (h1 * (h1 + h2)); D[0, 1] = (h1 + h2) / (h1 * h2); D[0, 2] = -h1 / (h2 * (h1 + h2))
    h1, h2 = x[-2] - x[-3], x[-1] - x[-2]
    D[-1, -3] = h2 / (h1 * (h1 + h2)); D[-1, -2] = -(h1 + h2) / (h1 * h2); D[-1, -1] = (h1 + 2 * h2) / (h2 * (h1 + h2))
    return D


def d2_matrix(x):
    n = len(x); D = np.zeros((n, n))
    for i in range(1, n - 1):
        h1, h2 = x[i] - x[i - 1], x[i + 1] - x[i]
        D[i, i - 1] = 2 / (h1 * (h1 + h2)); D[i, i] = -2 / (h1 * h2); D[i, i + 1] = 2 / (h2 * (h1 + h2))
    for i, (a, b, c) in ((0, (0, 1, 2)), (n - 1, (n - 1, n - 2, n - 3))):
        h1, h2 = abs(x[b] - x[a]), abs(x[c] - x[b])
        D[i, a] = 2 / (h1 * (h1 + h2)); D[i, b] = -2 / (h1 * h2); D[i, c] = 2 / (h2 * (h1 + h2))
    return D


def trap(x):
    w = np.zeros(len(x)); dx = np.diff(x); w[:-1] += dx / 2; w[1:] += dx / 2; return w


class Horizontal:
    def __init__(self, r, measure="dA0", n=N):
        self.measure = measure
        t = np.linspace(0, 1, n)
        rho = r + (ROUT - r) * np.expm1(3.0 * t) / np.expm1(3.0)
        self.rho, self.n = rho, n
        D1, D2, I = d1_matrix(rho), d2_matrix(rho), np.eye(n)
        self.div = D1 + np.diag(1 / rho)                                      # div n = n' + n/rho
        self.tn = I + 0.5 * H0**2 * (D2 + np.diag(1 / rho) @ D1 - np.diag(1 / rho**2))
        self.ta = H0 * D1
        self.w = trap(rho) * 2 * np.pi * rho                                  # quadrature of 2 pi rho drho

    def parts(self, x):
        n, a = x[:self.n], x[self.n:]
        u = self.div @ n + 0 * n                                              # div n
        T = self.tn @ n + self.ta @ a                                          # t = n - H'
        m = 1 / (1 + a) if self.measure == "dA0" else np.ones_like(a)
        dm = -m * m if self.measure == "dA0" else np.zeros_like(a)
        dens = B / 2 * ((u + J0) ** 2 - J0**2) + KT / 2 * T**2 + KA / 2 * a**2
        return n, a, u, T, m, dm, dens

    def energy(self, x):
        _, _, _, _, m, _, dens = self.parts(x)
        return 2 * float(np.sum(self.w * m * dens))

    def energy_grad(self, x):
        n, a, u, T, m, dm, dens = self.parts(x)
        c = self.w * m
        gn = self.div.T @ (c * B * (u + J0)) + self.tn.T @ (c * KT * T)
        ga = self.ta.T @ (c * KT * T) + self.w * (dm * dens + m * KA * a)
        return 2 * np.concatenate([gn, ga])

    def wall(self, x):
        n = x[:self.n]
        return H0 - H0**2 / 2 * (self.div @ n)[0] - H0 * x[self.n] - self.Hw_half

    def wall_grad(self):
        g = np.zeros(2 * self.n)
        g[:self.n] = -H0**2 / 2 * self.div[0]
        g[self.n] = -H0
        return g

    def solve(self, dH, tol=1e-10, maxit=100):
        """Newton on the KKT system. All constraints are linear: C x = d."""
        self.Hw_half = (2 * H0 + dH) / 2
        n, k = self.n, self.n
        t = np.linspace(0, 1, n)
        x = np.zeros(2 * n)
        x[n:] = (H0 - self.Hw_half) / H0 * (1 - t) ** 2       # alpha decays from the wall value, director 0
        C = np.zeros((3, 2 * n)); d = np.zeros(3)
        C[0] = self.wall_grad(); d[0] = self.Hw_half - H0 + 0.0
        # wall(x) = H0 - H0^2/2 div_0 n - H0 alpha_0 - Hw_half is linear: C x = -(const part) with const = H0 - Hw_half
        C[0] = self.wall_grad(); d[0] = -(H0 - self.Hw_half)
        C[1, k - 1] = 1.0; C[2, 2 * k - 1] = 1.0
        lam = np.zeros(3)
        eps = 1e-7
        for it in range(maxit):
            g = self.energy_grad(x)
            # Hessian by central differences of the analytic gradient
            Hs = np.empty((2 * n, 2 * n))
            for i in range(2 * n):
                e = np.zeros(2 * n); e[i] = eps
                Hs[:, i] = (self.energy_grad(x + e) - self.energy_grad(x - e)) / (2 * eps)
            Hs = 0.5 * (Hs + Hs.T)
            K = np.block([[Hs, C.T], [C, np.zeros((3, 3))]])
            rhs = np.concatenate([-(g + C.T @ lam), -(C @ x - d)])
            sol = np.linalg.solve(K, rhs)
            dx, dlam = sol[:2 * n], sol[2 * n:]
            x = x + dx; lam = lam + dlam
            if np.max(np.abs(dx)) < tol and np.max(np.abs(C @ x - d)) < tol:
                break
        return dict(fun=self.energy(x), x=x, ok=bool(np.max(np.abs(C @ x - d)) < 1e-8 and np.max(np.abs(dx)) < 1e-6),
                    iters=it + 1)


def check_gradient(r=2.0, dH=0.2):
    h = Horizontal(r)
    rng = np.random.default_rng(0)
    x = np.concatenate([0.05 * rng.normal(size=h.n), 0.02 * rng.normal(size=h.n)])
    g = h.energy_grad(x)
    e = 1e-6
    d = np.zeros_like(x)
    for i in (0, 37, h.n + 5, 2 * h.n - 3):
        d[:] = 0; d[i] = e
        fd = (h.energy(x + d) - h.energy(x - d)) / (2 * e)
        assert abs(fd - g[i]) < 1e-5 * max(1, abs(fd)), (i, fd, g[i])
    return True


def run(r, dH, measure="dA0"):
    h = Horizontal(r, measure)
    res = h.solve(dH)
    return res["fun"], res["ok"], f"newton {res['iters']} it", h, res["x"]


if __name__ == "__main__":
    print("gradient check:", check_gradient(), file=sys.stderr)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data" / "paper_horizontal_1d_DOPC.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    R = [5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.25, 1.0, 0.75, 0.5]
    DH = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]
    rows = []
    for r in R:
        for dh in DH:
            f_a, ok_a, msg_a, _, _ = run(r, dh, "dA0")
            f_p, ok_p, msg_p, _, _ = run(r, dh, "dA")
            rows.append(dict(r_inc=r, dh=dh, F_dA0=f_a, ok_dA0=ok_a, F_paper_measure=f_p, ok_paper=ok_p, msg=msg_a))
            print(r, dh, round(f_a, 3), ok_a, round(f_p, 3), ok_p, msg_a, file=sys.stderr, flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)


# ----------------------------------------------------------------------------------------------------------
# Variant with exact small-slope-free geometry (diagnostic, not the paper's model).
#   cos : the tail runs along the director, so its vertical projection is h*cos(theta), sin(theta) = n:
#         H = h_s * sqrt(1 - n^2),  h_s = h0 - h0*alpha - h0^2/2*div n     (3D `linear` contact on the mid plane)
#   arc : exact surface normal and area element of the profile H(rho): t = n - H'/sqrt(1+H'^2),
#         dA = 2 pi rho sqrt(1+H'^2) drho.
# Energy and the Lagrangian gradient are analytic (checked against finite differences in check_geo_gradient).
# ----------------------------------------------------------------------------------------------------------
class HorizontalGeo(Horizontal):
    def __init__(self, r, measure="dA0", cos=True, arc=True, n=N):
        super().__init__(r, measure, n)
        self.cos, self.arc = cos, arc
        self.D1 = d1_matrix(self.rho)

    def _fields(self, x):
        k = self.n
        n, a = x[:k], x[k:]
        u = self.div @ n
        hs = H0 - H0 * a - H0**2 / 2 * u
        c = np.sqrt(1 - n * n) if self.cos else np.ones(k)
        H = hs * c
        s = self.D1 @ H
        Nn = s / np.sqrt(1 + s * s) if self.arc else s
        t = n - Nn
        q = np.sqrt(1 + s * s) if self.arc else np.ones(k)
        m = 1 / (1 + a) if self.measure == "dA0" else np.ones(k)
        dens = B / 2 * ((u + J0) ** 2 - J0**2) + KT / 2 * t**2 + KA / 2 * a**2
        return n, a, u, hs, c, H, s, t, q, m, dens

    def energy(self, x):
        *_, q, m, dens = self._fields(x)
        return 2 * float(np.sum(self.w * q * m * dens))

    def energy_grad(self, x):
        n, a, u, hs, c, H, s, t, q, m, dens = self._fields(x)
        e = 2 * self.w
        kk = e * q * m
        dE_dq = e * m * dens
        dE_dt = kk * KT * t
        dt_ds = -(1 + s * s) ** -1.5 if self.arc else -np.ones_like(s)
        dq_ds = s / q if self.arc else np.zeros_like(s)
        dE_ds = dE_dt * dt_ds + dE_dq * dq_ds
        dE_dH = self.D1.T @ dE_ds
        dE_dhs = c * dE_dH
        dE_dc = hs * dE_dH
        dc_dn = -n / c if self.cos else np.zeros_like(n)
        gn = self.div.T @ (kk * B * (u + J0) - H0**2 / 2 * dE_dhs) + dE_dt + dc_dn * dE_dc
        ga = -H0 * dE_dhs + kk * KA * a
        if self.measure == "dA0":
            ga = ga - e * q * dens * m * m
        return np.concatenate([gn, ga])

    def wall_value(self, x):
        n, a, u, hs, c, H, *_ = self._fields(x)
        return H[0] - self.Hw_half

    def wall_grad(self, x=None):
        k = self.n
        x = x if x is not None else np.zeros(2 * k)
        n, a = x[:k], x[k:]
        u = self.div @ n
        hs = H0 - H0 * a - H0**2 / 2 * u
        c = np.sqrt(1 - n * n) if self.cos else np.ones(k)
        g = np.zeros(2 * k)
        g[:k] = c[0] * (-H0**2 / 2) * self.div[0]
        if self.cos:
            g[0] += hs[0] * (-n[0] / c[0])
        g[k] = -H0 * c[0]
        return g

    def solve(self, dH, x_start=None, tol=1e-9, maxit=60):
        self.Hw_half = (2 * H0 + dH) / 2
        k = self.n
        if x_start is None:
            lin = Horizontal(self.rho[0], self.measure, k)
            x = lin.solve(dH)["x"]
        else:
            x = x_start.copy()
        lam = np.zeros(3)
        eps = 1e-6
        C = np.zeros((3, 2 * k)); C[1, k - 1] = 1.0; C[2, 2 * k - 1] = 1.0

        def lag_grad(x, lam):
            C[0] = self.wall_grad(x)
            return self.energy_grad(x) + C.T @ lam

        for it in range(maxit):
            g = lag_grad(x, lam)
            Hs = np.empty((2 * k, 2 * k))
            for i in range(2 * k):
                d = np.zeros(2 * k); d[i] = eps
                Hs[:, i] = (lag_grad(x + d, lam) - lag_grad(x - d, lam)) / (2 * eps)
            Hs = 0.5 * (Hs + Hs.T)
            C[0] = self.wall_grad(x)
            res = np.array([self.wall_value(x), x[k - 1], x[2 * k - 1]])
            K = np.block([[Hs, C.T], [C, np.zeros((3, 3))]])
            sol = np.linalg.solve(K, -np.concatenate([g, res]))
            dx, dl = sol[:2 * k], sol[2 * k:]
            step = 1.0
            while step > 1e-3 and (np.max(np.abs(x[:k] + step * dx[:k])) >= 0.95 or np.min(x[k:] + step * dx[k:]) <= -0.9):
                step /= 2
            x = x + step * dx; lam = lam + step * dl
            if np.max(np.abs(dx)) < tol:
                break
        res = np.array([self.wall_value(x), x[k - 1], x[2 * k - 1]])
        return dict(fun=self.energy(x), x=x, ok=bool(np.max(np.abs(res)) < 1e-8 and np.max(np.abs(dx)) < 1e-6), iters=it + 1)


def check_geo_gradient(r=2.0):
    rng = np.random.default_rng(1)
    for cos, arc in [(False, False), (True, False), (False, True), (True, True)]:
        h = HorizontalGeo(r, "dA0", cos, arc, n=120)
        x = np.concatenate([0.05 * rng.normal(size=h.n), 0.02 * rng.normal(size=h.n)])
        g = h.energy_grad(x)
        for i in (0, 11, 60, h.n + 3, 2 * h.n - 4):
            d = np.zeros_like(x); d[i] = 1e-6
            fd = (h.energy(x + d) - h.energy(x - d)) / 2e-6
            assert abs(fd - g[i]) < 2e-5 * max(1, abs(fd)), (cos, arc, i, fd, g[i])
    return True
