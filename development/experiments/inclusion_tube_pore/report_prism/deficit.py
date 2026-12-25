"""deficit.py -- volume deficit and prism quality of the flat-pore states r_p = 2 (needs /tmp/itp/pc/flat states).
Writes tables/tab_deficit.tex.  dV = sum_T (V_T - s A0_T h0) over the faces of both monolayers, V_T the exact P1 prism volume X -> Y."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import analyse_r2 as A
from membrane.curved_tails import prism_volume, tail_jacobian

ROWS = [("linear", "flat_linear_rp2.0"), ("curved $k_b{=}13$", "flat_curved_rp2.0"), ("curved $k_b{=}1300$", "flat_curved_rp2.0_kb1300"),
        ("prism $k_v{=}10$", "flat_prism_rp2.0_kv10"), ("prism $k_v{=}100$", "flat_prism_rp2.0_kv100")]
with open(HERE / "tables" / "tab_deficit.tex", "w") as o:
    o.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n law & $F$, kT & $\\Delta V$, nm$^3$ & at throat ($\\rho<4.5$) & $\\min V_T/V_{\\rm nom}$ & $\\max V_T/V_{\\rm nom}$ & "
            "prisms with $r_T<0$ \\\\\n\\midrule\n")
    for lab, tag in ROWS:
        L = A.load(Path("/tmp/itp/pc/flat") / tag); A.evaluate(L)
        p, X, Y = L["p"], L["X"], L["Y"]
        faces = p.faces
        N = L["s"] * p.A0 * L["cfg"]["material"]["h0"]
        V = prism_volume(X[faces], Y[faces])[0]
        jr = tail_jacobian(X[faces], Y[faces])[0]
        near = np.hypot(*X[faces].mean(axis=1)[:, :2].T) < 4.5
        o.write(f"\\texttt{{{lab.split()[0]}}} {' '.join(lab.split()[1:])} & {L['acc']['F_phys']:.2f} & {np.sum(V - N):+.2f} & {np.sum((V - N)[near]):+.2f} & "
                f"{np.min(V / N):.2f} & {np.max(V / N):.2f} & {int((jr < 0).sum())} \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
print(open(HERE / "tables" / "tab_deficit.tex").read())
