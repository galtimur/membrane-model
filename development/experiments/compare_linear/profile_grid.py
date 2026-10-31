"""profile_grid.py SYS(flat|tube) OUT.png : 3x3 grid (J0 rows, r_p cols), linear vs curved."""
import sys, json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from membrane.formats import read_json
from membrane.geometry import compute_fields
R = Path("/tmp/exact/cmp"); sysname, out = sys.argv[1], sys.argv[2]
J0s, rps = ["-0.1", "0.0", "0.1"], ["1.0", "2.0", "3.0"]
rows = json.load(open("/tmp/exact/cmp.json"))
def load(name):
    run = R / name / "run"
    if not (run / "trajectory.json").exists(): return None
    traj = read_json(run/"trajectory.json"); cfg = read_json(run/"config.json"); mesh = read_json(run/"mesh.json")
    st = read_json(run/traj["states"][-1]["state_file"])
    init = read_json(run/traj["states"][0]["state_file"]); X0 = {v["id"]: v["X"] for v in init["vertices"]}
    _, a = compute_fields(mesh, st, cfg["material"]["h0"], cfg["material"], np.array([X0[k] for k in mesh["vertices"]]))
    return cfg, a
def section(cfg, a):
    X, Y = a["X"], a["Y"]
    if sysname == "flat":
        na = cfg["mesh_resolution"]["azimuthal_intervals"]; sl = np.arange(0, len(X), na)
        f = lambda P: (np.hypot(P[sl, 0], P[sl, 1]), P[sl, 2])
        return f(X), f(Y), np.argsort(np.hypot(X[sl, 0], X[sl, 1]) * 0 + np.arange(len(sl)))
    # tube: cut by the plane y = 0 through the tube axis (z) and the pore axis (x), z > 0 half
    sel = np.where((np.abs(X[:, 1]) < 0.12) & (X[:, 2] > -0.05) & (X[:, 0] > 0))[0]
    f = lambda P: (P[sel, 2], P[sel, 0])
    return f(X), f(Y), None
fig, axes = plt.subplots(3, 3, figsize=(13, 11), sharex=False, sharey=False)
for i, J0 in enumerate(J0s):
    for j, rp in enumerate(rps):
        ax = axes[i, j]
        for k, (m, lab) in enumerate((("l", "линейный"), ("c", "изогнутые, $k_b=13$"))):
            name = f"{sysname}_{m}_J{J0}_r{rp}"
            d = load(name)
            if d is None: continue
            cfg, a = d
            (xs, zs), (ys, zy), _ = section(cfg, a)
            st = rows.get(name, {}).get("status", "?")
            E = rows.get(name, {}).get("E", np.nan)
            if sysname == "tube":
                ref = rows.get(f"tfix_{m}_J{J0}", {}).get("E", np.nan); E = E - ref
            c = f"C{k}"
            ax.plot(xs, zs, ".-" if sysname == "flat" else ".", color=c, ms=3, lw=0.8, label=f"{lab}: {E:.1f} kT" + ("" if st == "converged" else " (не сошёлся)"))
            ax.plot(ys, zy, "x", color=c, ms=3)
            step = 2 if sysname == "flat" else 1
            for q in range(0, len(xs), step): ax.plot([xs[q], ys[q]], [zs[q], zy[q]], color=c, lw=0.35)
        if sysname == "flat":
            ax.set_xlim(float(rp) - 0.5, float(rp) + 7); ax.set_ylim(-2.8, 2.8)
        else:
            ax.set_xlim(float(rp) - 0.5, float(rp) + 6); ax.set_ylim(5.6, 11.4)
        ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.legend(fontsize=7, loc="upper right")
        ax.set_title(f"$J_0={float(J0):+.1f}$ нм$^{{-1}}$, $r_p={float(rp):.0f}$ нм", fontsize=10)
        if i == 2: ax.set_xlabel("r, нм" if sysname == "flat" else "z (вдоль оси трубы), нм")
        if j == 0: ax.set_ylabel("z, нм" if sysname == "flat" else "x (от оси трубы), нм")
fig.tight_layout(); fig.savefig(out, dpi=int(__import__("os").environ.get("DPI", 130)))
