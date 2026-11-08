"""Straight-edge ("infinite radius pore") 1D model: flat membrane, one straight hydrophobic edge.

Cross-section of a translation-invariant membrane (edge along y). The same functional as axisym1d.py
(AGENTS.md), with the cylindrical factors removed: area per unit edge length dA = ell (no 2 pi rho),
surface divergence div_s n = chi' (n.N) (no cos(chi)/rho), no lateral-stretch rho weights.
Node x = 0 is the edge (director horizontal, tail ends on the mid plane), node N is the far field
x = L, z = h0, director pointing down. Mirror symmetry z -> -z: energy of the half cross-section x2.

Energy gamma = E (kT/nm; 1 kT/nm = 4.14 pN). Compare with the paper's large-radius asymptotes:
  gamma_inf(paper, Fig 4B): DOPC 22.2 pN, POPC 17.9 pN, DMPC 7.2 pN; reference lipid J0 = -0.1 / 0 / +0.1: ~16.5 / 10 / 3.6 pN (Fig 5B dashed, read by eye).

Laws:  'linear' (h = h0 - h0 alpha + h0^2/2 J, tail ends Y = X + h n, contact Y_z = 0 at all nodes but the far one)
       'curved' (tail ends Y = (xY, 0) independent; tail-bend k_b/2 W |e-n|^2; nodal prism-area constraint;
                 focus ratio >= j_min; same conventions as axisym1d_curved.py without the smoothing term).
"""
import sys, time
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from axisym1d import LIPIDS, KT_MN, grid
jax.config.update("jax_enable_x64", True)
G2 = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))
PN_PER_KT_NM = 4.14   # 1 kT/nm = 4.14 pN


def _newton_accept(evalL, x, g, H, L0, gd_scale=1e-4):
    """Newton step with Levenberg shift tau (raised until the Armijo condition holds).
    evalL(x_trial) -> augmented Lagrangian. Returns the accepted x or None."""
    H = np.asarray(H); g = np.asarray(g); n = len(g)
    tau = 0.0
    for _ in range(40):
        try:
            step = -np.linalg.solve(H + tau * np.eye(n), g)
        except np.linalg.LinAlgError:
            tau = max(1e-6, 10 * tau); continue
        gd = float(g @ step)
        if gd < 0:
            t = 1.0
            while t > 1e-6:
                xn = np.asarray(x) + t * step
                Ln = float(evalL(jnp.array(xn)))
                if np.isfinite(Ln) and Ln < 1e29 and Ln <= L0 + gd_scale * t * gd:
                    return jnp.array(xn)
                t *= 0.5
        tau = max(1e-6, 10 * tau)
    return None


class Strip:
    def __init__(self, lipid, L=14.0, curved=False, kb=None, jmin=0.01, kt=9.66, d0=0.04, growth=1.04, dmax=0.4, legacy=False):
        self.legacy = legacy
        B, KA, h0, J0 = LIPIDS[lipid] if isinstance(lipid, str) else lipid
        self.B, self.Ka, self.h0, self.J0, self.kt = B, KA * KT_MN, h0, J0, kt
        self.curved, self.jmin = curved, jmin
        self.kb = 3 * B / h0 ** 2 if kb is None else kb
        x, z = grid(0.0, h0, L, d0, growth, dmax)          # same initial profile as the pore models (r = 0)
        self.N = len(x) - 1
        psi = np.arctan2(np.diff(z), np.diff(x))
        psin = np.concatenate([[np.pi / 2], 0.5 * (psi[1:] + psi[:-1]), [0.0]])
        chi = psin - np.pi / 2; chi[0] = 0.0
        self.x0, self.z0, self.chi0 = x, z, chi
        self.ends = (x[0], z[0], chi[0], x[-1], z[-1], chi[-1])
        self.A0 = jnp.array(np.hypot(np.diff(x), np.diff(z)))         # reference element lengths per unit y
        self.Wn = jnp.array(0.5 * (np.concatenate([[0], np.array(self.A0)]) + np.concatenate([np.array(self.A0), [0]])))
        self.L = L
        self._build()

    def unpack(self, x):
        N = self.N; e = self.ends
        xs = jnp.concatenate([jnp.array([e[0]]), x[:N - 1], jnp.array([e[3]])])
        zs = jnp.concatenate([jnp.array([e[1]]), x[N - 1:2 * (N - 1)], jnp.array([e[4]])])
        chis = jnp.concatenate([jnp.array([e[2]]), x[2 * (N - 1):3 * (N - 1)], jnp.array([e[5]])])
        return xs, zs, chis, x[3 * (N - 1)]

    def fields(self, x):
        xs, zs, chi, s = self.unpack(x[:3 * (self.N - 1) + 1])
        dx, dz = xs[1:] - xs[:-1], zs[1:] - zs[:-1]
        ell = jnp.sqrt(dx ** 2 + dz ** 2)
        psi = jnp.arctan2(dz, dx)
        chim = 0.5 * (chi[1:] + chi[:-1])
        nN = jnp.sin(psi - chim)
        J = -(chi[1:] - chi[:-1]) / ell * nN                       # J_n = -div_s n, no 1/rho term
        dA = ell
        alpha = dA / (s * self.A0) - 1.0
        splay = 0.5 * self.B * ((J - self.J0) ** 2 - self.J0 ** 2) * dA
        tilt = 0.5 * self.kt * (2.0 - 2.0 * nN) * dA
        stretch = 0.5 * self.Ka * alpha ** 2 * self.A0 * s
        w = jnp.zeros(self.N + 1).at[:-1].add(dA).at[1:].add(dA)
        Jn = (jnp.zeros(self.N + 1).at[:-1].add(dA * J).at[1:].add(dA * J)) / w
        an = (jnp.zeros(self.N + 1).at[:-1].add(dA * alpha).at[1:].add(dA * alpha)) / w
        h = self.h0 - self.h0 * an + 0.5 * self.h0 ** 2 * Jn
        out = dict(x=xs, z=zs, chi=chi, s=s, ell=ell, J=J, alpha=alpha, splay=splay, tilt=tilt, stretch=stretch, h=h,
                   c=zs + h * jnp.sin(chi))
        return out

    # ---------- curved tails: independent tail ends Y_i = (xY_i, 0) on the mid plane
    def fields_c(self, x):
        n0 = 3 * (self.N - 1) + 1
        f = self.fields(x[:n0]); s = f["s"]; xs, zs, chi = f["x"], f["z"], f["chi"]
        rY = x[n0:]
        X = jnp.stack([xs, zs], 1); Y = jnp.stack([rY, jnp.zeros_like(rY)], 1)
        D = Y - X; ell = jnp.sqrt(jnp.sum(D ** 2, 1)); e = D / ell[:, None]
        n = jnp.stack([jnp.cos(chi), jnp.sin(chi)], 1)
        bend = 0.5 * self.kb * self.Wn * jnp.sum((e - n) ** 2, 1)
        dX, dD = X[1:] - X[:-1], D[1:] - D[:-1]
        V = jnp.zeros(self.N)
        for u in G2:
            for t in G2:
                Xu = X[:-1] + u * dX; Du = D[:-1] + u * dD
                Pu = dX + t * dD; Pt = Du
                det = Pt[:, 0] * Pu[:, 1] - Pt[:, 1] * Pu[:, 0]
                V = V + 0.25 * det
        V = jnp.abs(V)                                           # element cross-section area (orientation-free)
        Vn = jnp.zeros(self.N + 1).at[:-1].add(0.5 * V).at[1:].add(0.5 * V)
        Vnom = jnp.zeros(self.N + 1).at[:-1].add(0.5 * s * self.A0 * self.h0).at[1:].add(0.5 * s * self.A0 * self.h0)
        c = (Vn - Vnom) / self.Wn
        dm = 0.5 * (D[1:] + D[:-1]); dh = dm / jnp.sqrt(jnp.sum(dm ** 2, 1))[:, None]
        cr = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        rj = cr(Y[1:] - Y[:-1], dh) / cr(dX, dh)
        return dict(f=f, bend=bend, c=c, rj=rj, ell=ell, Y=Y)

    def _build(self):
        N = self.N
        def phys(x):
            if self.curved:
                g = self.fields_c(x); f = g["f"]
                return 2.0 * (jnp.sum(f["splay"] + f["tilt"] + f["stretch"]) + jnp.sum(g["bend"]))
            f = self.fields(x[:3 * (N - 1) + 1])
            return 2.0 * jnp.sum(f["splay"] + f["tilt"] + f["stretch"])
        def lag(x, lam, nu, mu, mask):
            if not self.curved:
                f = self.fields(x[:3 * (N - 1) + 1]); c = f["c"] * mask
                return 2.0 * jnp.sum(f["splay"] + f["tilt"] + f["stretch"]) + jnp.sum(lam * c) + 0.5 * mu * jnp.sum(c ** 2)
            g = self.fields_c(x)
            viol = jnp.maximum(0.0, nu - mu * (g["rj"] - self.jmin))
            return (phys(x) + jnp.sum(self.Wn * (lam * g["c"] + 0.5 * mu * g["c"] ** 2))
                    + jnp.sum(self.A0 * (viol ** 2 - nu ** 2)) / (2 * mu))
        self.phys = jax.jit(phys)
        self.lag = jax.jit(lag)
        self.grad = jax.jit(jax.grad(lag))
        self.hess = jax.jit(jax.hessian(lag))
        def _geo(y):
            if self.curved:
                g = self.fields_c(y); f = g['f']
            else:
                f = self.fields(y[:3 * (N - 1) + 1])
            return jnp.min(f['h']), jnp.min(f['ell'])
        self._geo_min = jax.jit(_geo)
        self.cons = jax.jit(lambda x: self.fields_c(x)["c"] if self.curved else self.fields(x[:3 * (N - 1) + 1])["c"])

    def x_init(self):
        if not self.curved:
            return np.array(self.x0_vec())
        f = self.fields(jnp.array(self.x0_vec()))
        rY = np.array(f["x"]) + np.array(f["h"]) * np.cos(np.array(f["chi"]))
        return np.concatenate([self.x0_vec(), rY])

    def x0_vec(self):
        x = self.x0; z = self.z0; chi = self.chi0
        return np.concatenate([x[1:-1], z[1:-1], chi[1:-1], [1.0]])

    def _guard(self, val, y):
        """Admissible states only: positive thickness (>= 0.3 h0), elements longer than 1e-3 nm."""
        hm, em = self._geo_min(jnp.asarray(y))
        ok = float(hm) >= 0.3 * self.h0 and float(em) > 1e-3
        return val if ok else jnp.inf

    def solve(self, mask=None, x=None, mu0=10.0, mu_max=1e5, tol=2e-6, max_newton=200):
        if self.curved:
            x = jnp.array(self.x_init() if x is None else x)
            Nn = self.N + 1
            lam = jnp.zeros(Nn); nu = jnp.zeros(self.N); mu = mu0
            for outer in range(40):
                for it in range(max_newton):
                    g = self.grad(x, lam, nu, mu, jnp.ones(1)); gn = float(jnp.max(jnp.abs(g)))
                    if gn < 1e-8: break
                    H = self.hess(x, lam, nu, mu, jnp.ones(1))
                    if self.legacy:
                        w, V = np.linalg.eigh(np.asarray(H))
                        step = jnp.array(-(V @ ((V.T @ np.asarray(g)) / np.maximum(np.abs(w), 1e-3))))
                        L0 = float(self.lag(x, lam, nu, mu, jnp.ones(1))); gd = float(g @ step); t = 1.0
                        while t > 1e-10:
                            xn = x + t * step; Ln = float(self.lag(xn, lam, nu, mu, jnp.ones(1)))
                            if np.isfinite(Ln) and Ln <= L0 + 1e-4 * t * gd: break
                            t *= 0.5
                        if t <= 1e-10: break
                        x = xn
                    else:
                        L0 = float(self.lag(x, lam, nu, mu, jnp.ones(1)))
                        xn = _newton_accept(lambda y: self._guard(self.lag(y, lam, nu, mu, jnp.ones(1)), y), x, g, H, L0)
                        if xn is None: break
                        x = xn
                gg = self.fields_c(x); c = np.array(gg["c"]); cm = float(np.max(np.abs(c)))
                rj = np.array(gg["rj"]); fv = float(np.max(np.maximum(0, self.jmin - rj)))
                if cm < tol and fv < 1e-5 and gn < 1e-6: break
                lam = lam + mu * jnp.array(c)
                nu = jnp.maximum(0.0, nu - mu * (jnp.array(rj) - self.jmin))
                mu = min(mu * 4, mu_max)
            gg = self.fields_c(x)
            return dict(E=float(self.phys(x)), gamma_pN=float(self.phys(x)) * PN_PER_KT_NM, cmax=cm, gn=gn,
                        focus_min=float(jnp.min(gg["rj"])), hmin=float(jnp.min(gg["ell"])), outer=outer,
                        bend=float(2 * jnp.sum(gg["bend"])), x=np.array(x))
        # linear: strict contact on all nodes except the far field (mask = nodes 1..N-1)
        x = jnp.array(self.x0_vec() if x is None else x)
        m = np.zeros(self.N + 1); m[1:self.N] = 1.0 if mask is None else mask[1:self.N]
        m = jnp.array(m)
        lam = jnp.zeros(self.N + 1); nu = jnp.zeros(1); mu = mu0
        for outer in range(40):
            for it in range(max_newton):
                g = self.grad(x, lam, nu, mu, m); gn = float(jnp.max(jnp.abs(g)))
                if gn < 1e-8: break
                H = self.hess(x, lam, nu, mu, m)
                L0 = float(self.lag(x, lam, nu, mu, m))
                xn = _newton_accept(lambda y: self._guard(self.lag(y, lam, nu, mu, m), y), x, g, H, L0)
                if xn is None: break
                x = xn
            c = np.array(self.cons(x)) * np.array(m); cm = float(np.max(np.abs(c)))
            if cm < tol and gn < 1e-6: break
            lam = lam + mu * jnp.array(c)
            mu = min(mu * 4, mu_max)
        f = self.fields(x)
        return dict(E=float(self.phys(x)), gamma_pN=float(self.phys(x)) * PN_PER_KT_NM, cmax=cm, gn=gn,
                    hmin=float(jnp.min(f["h"])), s=float(f["s"]), outer=outer, x=np.array(x))


if __name__ == "__main__":
    lip, L = sys.argv[1], float(sys.argv[2]); curved = len(sys.argv) > 3 and sys.argv[3] == "curved"
    t = time.time(); p = Strip(lip, L=L, curved=curved); r = p.solve()
    print(lip, "L=%g" % L, "curved" if curved else "linear",
          {k: round(v, 4) for k, v in r.items() if k in ("E", "gamma_pN", "cmax", "gn", "hmin", "s", "focus_min", "bend")},
          "%.0fs" % (time.time() - t))


def solve_continuation(lipid, L=14.0, steps=6, curved=False, **kw):
    """Continuation in J0 from 0 to the target (warm start), to avoid the folded branch that fine meshes
    fall into at once. Returns the result at the target and the path."""
    B, KA, h0, J0 = LIPIDS[lipid] if isinstance(lipid, str) else lipid
    x = None; path = []
    for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
        p = Strip((B, KA / KT_MN, h0, t * J0), L=L, curved=curved, **kw)
        if x is not None:
            r = p.solve(x=x)
        else:
            r = p.solve()
        x = r["x"]; path.append((round(t * J0, 4), round(r["gamma_pN"], 3), round(r["hmin"], 3)))
    return r, p, path
