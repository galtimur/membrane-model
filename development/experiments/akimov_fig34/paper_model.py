"""Literal numerical implementation of the two-region linear model of Akimov et al. (2017).

Horizontal bilayer region rho >= R0 (Eq. 4-5, both monolayers):
   W_b = int 2 pi rho Kt { l^2[(n'+n/rho+J0)^2 - J0^2] + t^2 + A alpha^2 } drho,
   t = n - H' = n + h^2/2 (n'' + n'/rho - n/rho^2) + h alpha',   H = h - h^2/2 (n'+n/rho) - h alpha.
Vertical monolayer region |z| <= Z0 (Eq. 9-12), R = Rv + u(z), beta = 0 (it decouples), Rv = r:
   W_m = int_{-Z0}^{Z0} 2 pi R sqrt(1+R'^2) { B/2 (v'+1/R+J0)^2 - B/2 J0^2 + Kt/2 (v + u')^2 } dz,
   density Taylor-expanded to 2nd order in (u, u', v, v') about the cylinder (the paper's truncation).
Junction (R0, Z0): H(R0) = Z0, u(Z0) = R0 - Rv, n(R0) - v(Z0) = c (c = 1 in the paper);
equator: v(0) = 0, u(0) = 0; far field n = alpha = 0.   W(R0, Z0) minimised over (R0, Z0).
Everything is quadratic: for fixed (R0, Z0) one linear (KKT) solve on a graded finite-difference grid.
"""
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update("jax_enable_x64", True)
KT_MN = 0.2415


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
    D[0] = D[1] * 0; D[-1] = D[-2] * 0
    # one-sided second derivative at ends (3 points)
    for i, (a, b, c) in ((0, (0, 1, 2)), (n - 1, (n - 1, n - 2, n - 3))):
        h1, h2 = abs(x[b] - x[a]), abs(x[c] - x[b])
        D[i, a] = 2 / (h1 * (h1 + h2)); D[i, b] = -2 / (h1 * h2); D[i, c] = 2 / (h2 * (h1 + h2))
    return D


def trap(x):
    w = np.zeros(len(x)); dx = np.diff(x); w[:-1] += dx / 2; w[1:] += dx / 2; return w


class Paper:
    def __init__(self, B, KA_mN, h, J0, Kt_mN=40.0, nz=60, nh=260, Lh=14.0, c=1.0):
        self.B, self.h, self.J0, self.c = B, h, J0, c
        self.Kt = Kt_mN * KT_MN; self.KA = KA_mN * KT_MN
        self.l2, self.A = B / self.Kt, self.KA / self.Kt
        self.nz, self.nh, self.Lh = nz, nh, Lh

    # ---- vertical density Taylor coefficients about q=0 for given Rv
    def vert_coeffs(self, Rv):
        B, Kt, J0 = self.B, self.Kt, self.J0
        def f(q):
            u, up, v, vp = q
            R = Rv + u
            return 2 * jnp.pi * R * jnp.sqrt(1 + up ** 2) * (0.5 * B * ((vp + 1 / R + J0) ** 2 - J0 ** 2) + 0.5 * Kt * (v + up) ** 2)
        q0 = jnp.zeros(4)
        return float(f(q0)), np.array(jax.grad(f)(q0)), np.array(jax.hessian(f)(q0))

    def energy(self, R0, Z0, r, ret=False, Rv=None):
        h, B, l2, A, Kt, J0 = self.h, self.B, self.l2, self.A, self.Kt, self.J0
        Rv = r if Rv is None else Rv
        # ---------- horizontal grid
        t = np.linspace(0, 1, self.nh)
        rho = R0 + self.Lh * (np.expm1(3.0 * t) / np.expm1(3.0))
        D1, D2 = d1_matrix(rho), d2_matrix(rho)
        M = self.nh; I = np.eye(M); w = trap(rho) * 2 * np.pi * rho * Kt
        div = D1 + np.diag(1 / rho)                      # acting on n
        tn = I + 0.5 * h ** 2 * (D2 + np.diag(1 / rho) @ D1 - np.diag(1 / rho ** 2))
        ta = h * D1                                      # t = tn n + ta alpha
        # variables x = [n (M), alpha (M)]
        nv = 2 * M
        Div = np.hstack([div, np.zeros((M, M))])
        T = np.hstack([tn, ta])
        Al = np.hstack([np.zeros((M, M)), I])
        Q = 2 * (l2 * Div.T @ (w[:, None] * Div) + T.T @ (w[:, None] * T) + A * Al.T @ (w[:, None] * Al))
        g = 2 * l2 * J0 * (Div.T @ w)
        # ---------- vertical grid z in [0, Z0], variables [u (K), v (K)] ; doubled for +-z
        K = self.nz; z = np.linspace(0, Z0, K)
        E1 = d1_matrix(z); wz = trap(z)
        f0, G, Hq = self.vert_coeffs(Rv)
        Iz = np.eye(K)
        Zr = np.zeros((K, K))
        Qs = [np.hstack([Iz, Zr]), np.hstack([E1, Zr]), np.hstack([Zr, Iz]), np.hstack([Zr, E1])]   # q components
        Qv = np.zeros((2 * K, 2 * K)); gv = np.zeros(2 * K)
        for a in range(4):
            gv += G[a] * (Qs[a].T @ wz)
            for b in range(4):
                Qv += Hq[a, b] * (Qs[a].T @ (wz[:, None] * Qs[b]))
        Qv *= 2.0; gv *= 2.0; cv = 2.0 * f0 * wz.sum()
        # ---------- assemble
        nt = nv + 2 * K
        Qt = np.zeros((nt, nt)); gt = np.zeros(nt)
        Qt[:nv, :nv] = Q; gt[:nv] = g
        Qt[nv:, nv:] = Qv; gt[nv:] = gv
        # constraints C x = d
        rows, rhs = [], []
        def add(row, val): rows.append(row); rhs.append(val)
        ni = lambda i: i; ai = lambda i: M + i; ui = lambda j: nv + j; vi = lambda j: nv + K + j
        # far field
        r_ = np.zeros(nt); r_[ni(M - 1)] = 1; add(r_, 0.0)
        r_ = np.zeros(nt); r_[ai(M - 1)] = 1; add(r_, 0.0)
        r_ = np.zeros(nt); r_[nv + 0] = 1; add(r_, r - Rv)                # u(0)=r-Rv
        r_ = np.zeros(nt); r_[vi(0)] = 1; add(r_, 0.0)                    # v(0)=0
        r_ = np.zeros(nt); r_[ui(K - 1)] = 1; add(r_, R0 - Rv)            # R(Z0)=R0
        # H(R0)=Z0 :  h - h^2/2 div(n)_0 - h alpha_0 = Z0
        r_ = np.zeros(nt); r_[:M] = -0.5 * h ** 2 * div[0]; r_[ai(0)] = -h; add(r_, Z0 - h)
        # n(R0) - v(Z0) = c
        r_ = np.zeros(nt); r_[ni(0)] = 1; r_[vi(K - 1)] = -1; add(r_, self.c)
        C = np.array(rows); d = np.array(rhs); m = len(d)
        KKT = np.block([[Qt, C.T], [C, np.zeros((m, m))]])
        sol = np.linalg.solve(KKT, np.concatenate([-gt, d]))
        x = sol[:nt]
        W = 0.5 * x @ Qt @ x + gt @ x + cv
        if ret: return W, dict(x=x, rho=rho, z=z, M=M, K=K, nv=nv)
        return W

    def minimize(self, r, starts=None, Rv=None):
        best = None
        starts = starts or [(r + 0.3, 0.5), (r + 0.8, 1.0), (r + 1.5, 1.5), (r + 0.5, 1.5), (r + 1.0, 0.7)]
        for s in starts:
            f = lambda p: self.energy(max(p[0], r + 1e-3), max(p[1], 1e-3), r, Rv=Rv) if (p[0] > r and p[1] > 0) else 1e6
            res = minimize(f, s, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=600))
            if best is None or res.fun < best.fun: best = res
        return best


if __name__ == "__main__":
    import sys
    B, KA, h, J0 = 8.0, 100.0, 2.0, 0.0
    P = Paper(B, KA, h, J0)
    for r in [0.7, 1.0, 1.5, 1.9, 2.5, 3.0, 4.0]:
        b = P.minimize(r); print(r, "W=%.2f" % b.fun, "R0=%.3f Z0=%.3f" % tuple(b.x), flush=True)
