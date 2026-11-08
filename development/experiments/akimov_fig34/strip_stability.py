"""strip_stability.py LIPID : two stationary states of the straight-edge linear model (direct start vs
J0-continuation), their energies, and the second-order check: eigenvalues of the Hessian of the Lagrangian
reduced to the tangent space of the active constraints (strict contact, nodes 1..N-1)."""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np, jax, jax.numpy as jnp
import strip1d as S
jax.config.update("jax_enable_x64", True)
lip = sys.argv[1]
def check(p, x, tag):
    x = jnp.asarray(x); N = p.N
    m = np.zeros(N + 1); m[1:N] = 1.0; m = jnp.asarray(m)
    phys = lambda y: p.phys(y)
    cons = lambda y: p.cons(y) * m
    g = np.asarray(jax.grad(phys)(x))
    Jc = np.asarray(jax.jacfwd(cons)(x))                       # (N+1, n)
    rows = np.where(np.asarray(m) > 0)[0]; Jc = Jc[rows]
    lam = np.linalg.lstsq(Jc.T, -g, rcond=None)[0]
    Lag = lambda y: phys(y) + jnp.dot(jnp.asarray(lam), cons(y)[rows])
    HL = np.asarray(jax.hessian(Lag)(x))
    U, sv, Vt = np.linalg.svd(Jc)
    rank = int(np.sum(sv > 1e-8 * sv[0]))
    Z = Vt[rank:].T                                            # null space basis
    ev = np.linalg.eigvalsh(Z.T @ HL @ Z)
    print(f"{lip} {tag}: E={float(phys(x)):.4f} kT/nm = {float(phys(x))*4.14:.3f} pN; |grad_L| (reduced) = {np.linalg.norm(Z.T @ g):.2e}; "
          f"constraint rank {rank}/{len(rows)}; reduced Hessian eigen min={ev[0]:.4g}, max={ev[-1]:.4g}, n_neg={int(np.sum(ev < -1e-8))}", flush=True)
p = S.Strip(lip, L=14.0)
r1 = p.solve(); check(p, r1["x"], "direct start")
r2, p2, path = S.solve_continuation(lip, L=14.0, steps=6)
check(p2, r2["x"], "J0-continuation (6 steps)")
