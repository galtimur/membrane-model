"""1D axisymmetric model with the `curved` thickness law of the 3D solver (curved_tails._curved_tails).

Same neutral-surface functional as axisym1d.py; the linear thickness law is replaced by independent tail ends
Y_i = (rhoY_i, 0) on the mid plane (strict contact, mirror symmetry):
  * tail bend  k_b/2 W_i |e_i - n_i|^2,  e_i = (Y_i - X_i)/|Y_i - X_i| (chord),  W_i = lumped reference area,
  * nodal prism volume  V_i = (1/2) sum_e V_e  =  (1/2) sum_e s A0_e h0   (c_i = (V_i - Vnom_i)/W_i = 0, AL),
    V_e = volume of revolution of the ruled quadrilateral X_i X_{i+1} Y_{i+1} Y_i (bilinear map, 2x2 Gauss),
  * focus: tail Jacobian ratio r_e >= j_min (PHR, weight A0_e),
  * optional smoothing eps/2 sum (dh)^2 2 pi rho0_m / l0 (not physical, kills the sublattice mode).
Everything else (equator chi = 0, far field, factor 2, material elements) as in axisym1d.py.
"""
import sys, time
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import axisym1d as A
jax.config.update("jax_enable_x64", True)
G2 = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))


class PoreCurved(A.Pore):
    def __init__(self, lipid, r, kb=None, jmin=0.01, eps=0.0, **kw):
        super().__init__(lipid, r, **kw)
        self.kb = 3 * self.B / self.h0 ** 2 if kb is None else kb
        self.jmin, self.eps = jmin, eps
        self.W = jnp.array(0.5 * (np.concatenate([[0], np.array(self.A0)]) + np.concatenate([np.array(self.A0), [0]])))
        # reference geometry for smoothing
        self.l0 = jnp.array(np.hypot(np.diff(self.rho0), np.diff(self.z0)))
        self.rm0 = jnp.array(0.5 * (self.rho0[1:] + self.rho0[:-1]))
        self._build_curved()

    # x = [rho(1..N-1), z(1..N-1), chi(1..N-1), s, rhoY(0..N)]
    def split(self, x):
        n0 = 3 * (self.N - 1) + 1
        return x[:n0], x[n0:]

    def fields_c(self, x):
        xb, rY = self.split(x)
        f = self.fields(xb)
        rho, z, chi, s = f["rho"], f["z"], f["chi"], f["s"]
        N = self.N
        X = jnp.stack([rho, z], 1); Y = jnp.stack([rY, jnp.zeros_like(rY)], 1)
        D = Y - X; ell = jnp.sqrt(jnp.sum(D ** 2, 1)); e = D / ell[:, None]
        n = jnp.stack([jnp.cos(chi), jnp.sin(chi)], 1)
        bend = 0.5 * self.kb * self.W * jnp.sum((e - n) ** 2, 1)
        # element volumes, bilinear map P(u,t) = X(u) + t D(u)
        dX, dD = X[1:] - X[:-1], D[1:] - D[:-1]
        V = jnp.zeros(N)
        for u in G2:
            for t in G2:
                Xu = X[:-1] + u * dX; Du = D[:-1] + u * dD
                rhoP = Xu[:, 0] + t * Du[:, 0]
                Pu = dX + t * dD; Pt = Du
                det = Pt[:, 0] * Pu[:, 1] - Pt[:, 1] * Pu[:, 0]    # (P_t x P_u)_z > 0
                V = V + 0.25 * 2 * jnp.pi * rhoP * det
        Vn = jnp.zeros(N + 1).at[:-1].add(0.5 * V).at[1:].add(0.5 * V)
        Vnom = jnp.zeros(N + 1).at[:-1].add(0.5 * s * self.A0 * self.h0).at[1:].add(0.5 * s * self.A0 * self.h0)
        c = (Vn - Vnom) / self.W
        # focus (tail Jacobian ratio)
        dm = 0.5 * (D[1:] + D[:-1]); dh = dm / jnp.sqrt(jnp.sum(dm ** 2, 1))[:, None]
        cr = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        wX, wY = cr(dX, dh), cr(Y[1:] - Y[:-1], dh)
        rj = (wY * 0.5 * (Y[1:, 0] + Y[:-1, 0])) / (wX * 0.5 * (X[1:, 0] + X[:-1, 0]))
        sm = 0.5 * self.eps * jnp.sum(2 * jnp.pi * self.rm0 / self.l0 * (ell[1:] - ell[:-1]) ** 2)
        return dict(f=f, bend=bend, c=c, rj=rj, ell=ell, Y=Y, V=V, sm=sm)

    def _build_curved(self):
        def base(x):
            g = self.fields_c(x); f = g["f"]
            return 2.0 * jnp.sum(f["splay"] + f["tilt"] + f["stretch"] + 0 * g["bend"][:-1] * 0) + 2.0 * jnp.sum(g["bend"]) + g["sm"]
        def phys(x):
            g = self.fields_c(x); f = g["f"]
            return 2.0 * jnp.sum(f["splay"] + f["tilt"] + f["stretch"]) + 2.0 * jnp.sum(g["bend"])
        def lag(x, lam, nu, mu):
            g = self.fields_c(x)
            viol = jnp.maximum(0.0, nu - mu * (g["rj"] - self.jmin))
            return (base(x) + jnp.sum(self.W * (lam * g["c"] + 0.5 * mu * g["c"] ** 2))
                    + 2.0 * jnp.sum(self.A0 * (viol ** 2 - nu ** 2)) / (2 * mu) * 0.5)
        self.phys_c = jax.jit(phys)
        self.lag_c = jax.jit(lag)
        self.grad_c = jax.jit(jax.grad(lag))
        self.hess_c = jax.jit(jax.hessian(lag))
        self.gc = jax.jit(self.fields_c)

    def init_from_linear(self):
        p = A.Pore((self.B, self.Ka / A.KT_MN, self.h0, self.J0), self.r)
        x, lam, info = p.solve(p.mask(1))
        f = p.report(x)
        rY = f["rho"] + f["h"] * np.cos(f["chi"])
        return np.concatenate([np.array(x), rY]), info

    def solve_c(self, x=None, mu0=10.0, mu_max=1e5, tol=2e-6, verbose=False, max_newton=80):
        if x is None: x, _ = self.init_from_linear()
        x = jnp.array(x); lam = jnp.zeros(self.N + 1); nu = jnp.zeros(self.N); mu = mu0
        for outer in range(40):
            for it in range(max_newton):
                g = self.grad_c(x, lam, nu, mu); gn = float(jnp.max(jnp.abs(g)))
                if gn < 1e-8: break
                H = self.hess_c(x, lam, nu, mu)
                w, V = jnp.linalg.eigh(H)
                step = -(V @ ((V.T @ g) / jnp.maximum(jnp.abs(w), 1e-3)))
                L0 = float(self.lag_c(x, lam, nu, mu)); gd = float(g @ step); t = 1.0
                while t > 1e-10:
                    xn = x + t * step; Ln = float(self.lag_c(xn, lam, nu, mu))
                    if np.isfinite(Ln) and Ln <= L0 + 1e-4 * t * gd: break
                    t *= 0.5
                if t <= 1e-10: break
                x = xn
            gg = self.gc(x); c = np.array(gg["c"]); cm = float(np.max(np.abs(c)))
            rj = np.array(gg["rj"]); fv = float(np.max(np.maximum(0, self.jmin - rj)))
            if verbose: print(f"  outer {outer} mu={mu:g} |c|={cm:.2e} focus_viol={fv:.1e} gn={gn:.1e} E={float(self.phys_c(x)):.4f}")
            if cm < tol and fv < 1e-5 and gn < 1e-6: break
            lam = lam + mu * jnp.array(c)
            nu = jnp.maximum(0.0, nu - mu * (jnp.array(rj) - self.jmin))
            mu = min(mu * 4, mu_max)
        gg = self.gc(x)
        info = dict(E=float(self.phys_c(x)), cmax=cm, gn=gn, focus_min=float(jnp.min(gg["rj"])),
                    hmin=float(jnp.min(gg["ell"])), hmax=float(jnp.max(gg["ell"])),
                    bend=float(2 * jnp.sum(gg["bend"])), outer=outer)
        return x, info


if __name__ == "__main__":
    lip, r = sys.argv[1], float(sys.argv[2]); eps = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    t = time.time(); p = PoreCurved(lip, r, eps=eps); x, info = p.solve_c(verbose=True)
    print(lip, r, {k: round(v, 3) for k, v in info.items()}, "kb=%.2f" % p.kb, "%.0fs" % (time.time() - t))
