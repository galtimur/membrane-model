"""1D axisymmetric model of the pore edge: our functional (AGENTS.md) on a meridian curve.

Run with an interpreter that has jax and scipy (a separate environment; not the project .venv); not part of the package.

Half meridian (upper monolayer sheet, mirror symmetry z -> -z; energy x2), nodes i = 0..N:
  node 0  : equator, (rho, z) = (r, 0), director angle chi = 0 (horizontal)           [pinned throat]
  node N  : far field, (rho_max, h_ff), chi = -pi/2 (director down)                    [pinned]
  director n = (cos chi, sin chi)  lies in the meridional plane (azimuthal part = 0);
  surface normal toward the tails N = (sin psi, -cos psi), psi = tangent angle.
Element (i, i+1): div_s n = chi' (n.N) + n_rho/rho,   J_n = -div_s n,  |n-N|^2 = 2 - 2 n.N,
  n.N = sin(psi - chi);   F = 2 sum_e [ B/2((J-J0)^2-J0^2) + kt/2|n-N|^2 ] dA + Ka/2 alpha^2 dA0,
  alpha_e = dA/(s dA0) - 1 (material elements, fixed reference areas from the initial profile).
Thickness law (linear): h = h0 - h0 alpha + h0^2/2 J_n (nodal, area-lumped), tail end Y = X + h n.
Closure: Y_z,i = z_i + h_i sin(chi_i) = 0 (tail ends on the mid plane z = 0, mirror symmetry) for the
nodes in the set C.  'strict' : C = all nodes (what the 3D solver imposes with M free & symmetric);
'paper'  : C = nodes i >= k only (rim zone i < k is free: tail ends M unconstrained, as in the paper's
vertical region); the junction k (R0, Z0 of the paper) is minimised over.
Start: zero tilt (n = N), quarter-circle rim of radius h0, then relax everything (no n - v = 1 condition).
"""
import json, sys, time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

KT_MN = 0.2415   # 1 mN/m in kT/nm^2

LIPIDS = {   # B kT, KA mN/m, h nm, J0 1/nm
    "ref": (8.0, 100.0, 2.0, 0.0), "ref-0.1": (8.0, 100.0, 2.0, -0.1), "ref+0.1": (8.0, 100.0, 2.0, 0.1),
    "DOPC": (10.3, 133.0, 1.45, -0.091), "POPC": (11.0, 117.0, 1.46, -0.022), "DMPC": (6.8, 117.0, 1.37, 0.075)}


def grid(r, h0, rho_max, d0=0.04, growth=1.04, dmax=0.4):
    """arc-length nodes of the initial profile: quarter circle (radius h0) + flat."""
    L = np.pi / 2 * h0 + (rho_max - r - h0)
    s, d = [0.0], d0
    while s[-1] < L - 1e-9:
        s.append(min(s[-1] + d, L)); d = min(d * growth, dmax)
    s = np.array(s)
    th = np.minimum(s / h0, np.pi / 2)
    rho = np.where(s <= np.pi / 2 * h0, r + h0 - h0 * np.cos(th), r + h0 + (s - np.pi / 2 * h0))
    z = np.where(s <= np.pi / 2 * h0, h0 * np.sin(th), h0)
    return rho, z


class Pore:
    def __init__(self, lipid, r, rho_extra=14.0, d0=0.04, growth=1.04, dmax=0.4, kt=9.66, ff=None):
        B, KA, h0, J0 = LIPIDS[lipid] if isinstance(lipid, str) else lipid
        self.B, self.Ka, self.h0, self.J0, self.kt, self.r = B, KA * KT_MN, h0, J0, kt, r
        rho, z = grid(r, h0, r + rho_extra, d0, growth, dmax)
        self.N = len(rho) - 1
        psi = np.arctan2(np.diff(z), np.diff(rho))
        psin = np.concatenate([[np.pi / 2], 0.5 * (psi[1:] + psi[:-1]), [0.0]])
        chi = psin - np.pi / 2; chi[0] = 0.0
        self.x0 = np.concatenate([rho[1:-1], z[1:-1], chi[1:-1], [1.0]])
        self.rho0, self.z0, self.chi0 = rho, z, chi
        A0 = np.pi * (rho[1:] + rho[:-1]) * np.hypot(np.diff(rho), np.diff(z))
        self.A0 = jnp.array(A0)
        self.ends = (rho[0], z[0], chi[0], rho[-1], z[-1], chi[-1])
        self._build()

    def unpack(self, x):
        N = self.N; e = self.ends
        rho = jnp.concatenate([jnp.array([e[0]]), x[:N - 1], jnp.array([e[3]])])
        z = jnp.concatenate([jnp.array([e[1]]), x[N - 1:2 * (N - 1)], jnp.array([e[4]])])
        chi = jnp.concatenate([jnp.array([e[2]]), x[2 * (N - 1):3 * (N - 1)], jnp.array([e[5]])])
        return rho, z, chi, x[-1]

    def fields(self, x):
        rho, z, chi, s = self.unpack(x)
        dr, dz = rho[1:] - rho[:-1], z[1:] - z[:-1]
        ell = jnp.sqrt(dr ** 2 + dz ** 2)
        psi = jnp.arctan2(dz, dr)
        rm = 0.5 * (rho[1:] + rho[:-1]); chim = 0.5 * (chi[1:] + chi[:-1])
        nN = jnp.sin(psi - chim)
        div = (chi[1:] - chi[:-1]) / ell * nN + jnp.cos(chim) / rm
        J = -div
        dA = jnp.pi * (rho[1:] + rho[:-1]) * ell
        alpha = dA / (s * self.A0) - 1.0
        splay = 0.5 * self.B * ((J - self.J0) ** 2 - self.J0 ** 2) * dA
        tilt = 0.5 * self.kt * (2.0 - 2.0 * nN) * dA
        stretch = 0.5 * self.Ka * alpha ** 2 * self.A0 * s   # K_a/2 alpha^2 dA0, dA0 = A0 s? see note
        # lumping to nodes
        w = jnp.zeros(self.N + 1).at[:-1].add(dA).at[1:].add(dA)
        Jn = (jnp.zeros(self.N + 1).at[:-1].add(dA * J).at[1:].add(dA * J)) / w
        an = (jnp.zeros(self.N + 1).at[:-1].add(dA * alpha).at[1:].add(dA * alpha)) / w
        h = self.h0 - self.h0 * an + 0.5 * self.h0 ** 2 * Jn
        c = z + h * jnp.sin(chi)
        return dict(rho=rho, z=z, chi=chi, s=s, ell=ell, J=J, alpha=alpha, dA=dA, splay=splay, tilt=tilt,
                    stretch=stretch, h=h, c=c, Jn=Jn)

    def _build(self):
        def energy(x):
            f = self.fields(x)
            return 2.0 * jnp.sum(f["splay"] + f["tilt"] + f["stretch"])
        def lag(x, lam, mu, mask):
            f = self.fields(x); c = f["c"] * mask
            return 2.0 * jnp.sum(f["splay"] + f["tilt"] + f["stretch"]) + jnp.sum(lam * c) + 0.5 * mu * jnp.sum(c ** 2)
        self.energy = jax.jit(energy)
        self.lag = jax.jit(lag)
        self.grad = jax.jit(jax.grad(lag))
        self.hess = jax.jit(jax.hessian(lag))
        self.cons = jax.jit(lambda x: self.fields(x)["c"])

    def solve(self, mask, x=None, mu0=10.0, mu_max=1e5, tol_c=2e-6, verbose=False, max_newton=60, lam=None):
        x = jnp.array(self.x0 if x is None else x)
        mask = jnp.array(mask, float)
        lam = jnp.zeros(self.N + 1) if lam is None else jnp.array(lam)
        mu = mu0
        for outer in range(40):
            for it in range(max_newton):
                g = self.grad(x, lam, mu, mask); gn = float(jnp.max(jnp.abs(g)))
                if gn < 1e-8: break
                H = self.hess(x, lam, mu, mask)
                w, V = jnp.linalg.eigh(H)
                tau = max(0.0, 1e-6 - float(w[0]))
                step = -(V @ ((V.T @ g) / (w + tau + 1e-12 * 0)))
                if tau > 0 or float(w[0]) < 1e-6:
                    wm = jnp.maximum(jnp.abs(w), 1e-3)
                    step = -(V @ ((V.T @ g) / wm))
                L0 = float(self.lag(x, lam, mu, mask)); t = 1.0
                gd = float(g @ step)
                while t > 1e-10:
                    xn = x + t * step
                    Ln = float(self.lag(xn, lam, mu, mask))
                    if np.isfinite(Ln) and Ln <= L0 + 1e-4 * t * gd: break
                    t *= 0.5
                if t <= 1e-10: break
                x = xn
            c = np.array(self.cons(x)) * np.array(mask)
            cm = float(np.max(np.abs(c)))
            if verbose: print(f"  outer {outer} mu={mu:g} |c|max={cm:.2e} gn={gn:.1e} E={float(self.energy(x)):.4f}")
            if cm < tol_c and gn < 1e-6: break
            lam = lam + mu * jnp.array(c)
            mu = min(mu * 4, mu_max)
        return x, lam, dict(E=float(self.energy(x)), cmax=cm, gn=gn, outer=outer)

    def mask(self, k=1):
        m = np.zeros(self.N + 1); m[k:self.N] = 1.0; return m

    def report(self, x):
        f = {k: np.array(v) for k, v in self.fields(x).items()}
        return f


def solve_strict(lipid, r, **kw):
    p = Pore(lipid, r, **kw); x, lam, info = p.solve(p.mask(1))
    f = p.report(x); info.update(h_min=float(f["h"].min()), s=float(f["s"]), alpha_max=float(np.abs(f["alpha"]).max()))
    return p, x, lam, info


if __name__ == "__main__":
    lip, r = sys.argv[1], float(sys.argv[2])
    t = time.time(); p, x, lam, info = solve_strict(lip, r); print(lip, r, info, round(time.time() - t, 1), "s", "N", p.N)
