"""Lipid parameter sets of the plan (docs/2017_Akimov_SciRep_Pores1.pdf), T = 293 K.

1 mN/m = 0.2472 kT/nm^2 (kT = 4.045e-21 J).  K_t = 40 mN/m for all lipids; k_b = 13 kT/nm^2.
"""
import math

KT_J = 1.380649e-23 * 293.0
MN_M = 1e-3 / KT_J * 1e-18          # 1 mN/m in kT/nm^2

LIPIDS = {  # B [kT], K_A [mN/m], h0 [nm], J0 [1/nm]
    "DOPC": dict(B=10.3, KA=133.0, h0=1.45, J0=-0.091),
    "POPC": dict(B=11.0, KA=117.0, h0=1.46, J0=-0.022),
    "DMPC": dict(B=6.8, KA=117.0, h0=1.37, J0=0.075),
}
KB = 13.0


def material(lipid: str, sigma_m: float = 0.0) -> dict:
    p = LIPIDS[lipid]
    return {"B": p["B"], "k_t": round(40 * MN_M, 4), "K_a": round(p["KA"] * MN_M, 4),
            "J0": p["J0"], "h0": p["h0"], "sigma_m": sigma_m}


def sigma_tube(lipid: str, R: float) -> float:
    """Zeroth-order tension of an equilibrium tube of mid radius R: B/R^2 (kT/nm^2)."""
    return LIPIDS[lipid]["B"] / R ** 2


if __name__ == "__main__":
    for k in LIPIDS:
        print(k, material(k), [round(sigma_tube(k, R), 3) for R in (3, 5, 7, 9)])
