"""campaign_prism.py STAGE [workers] -- prism-law campaign (2026-12-22): flat | incl | scan | tube.

Every finished job appends one JSON line to /tmp/itp/pc/<stage>.jsonl (accept() result incl. chequerboard diagnostics
fv_dev = max|V_T/V_nom - 1| and E_fv, the face-volume penalty).  Force/torque tolerance 0.003, cold starts.
  flat : flat pore (generate_pore), r_p = 2, 3; linear, curved (k_b = 13, 1300), prism (k_v = 0, 100) and a k_v scan.
  incl : reliability of the inclusion r_inc = 2, DOPC, prism k_v = 100: mesh (na, radial grading), R_out, k_v, initial profile.
  scan : r_inc x dH scan (70 points) for prism k_v = 100, independent cold starts, one retry with fallback numerics.
  tube : pore-free tube R = 5 and a pore in its wall (free R_t), linear / prism (k_v = 0, 100).
"""
import json, os, subprocess, sys, shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common.accept import accept, load_states, min_quality_of
from common.lipids import sigma_tube

ROOT = Path("/tmp/itp/pc")
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}
TOL = 0.003
MESH = dict(na=96, first=0.1, last=1.0)


def execute(d, cfg, iters=3000):
    d.mkdir(parents=True, exist_ok=True)
    cfg["tolerances"].update(force=TOL, director_torque=TOL)
    json.dump(cfg, open(d / "cfg.json", "w"), indent=1)
    subprocess.run([sys.executable, str(HERE / "common/run_config.py"), str(d), str(iters)], capture_output=True, env=ENV)
    states, row = load_states(d)
    a = accept(states, min_quality_of(d)) if states else {"accepted": False, "F_phys": None, "reason": row.get("reason", "")[:100]}
    e = states[-1]["energy"] if states else {}
    return dict(a, status=row.get("status"), time_s=row.get("time_s"),
                **{"E_" + k: e.get(k) for k in ("membrane_excess", "stretch", "tension", "tail_bend", "mesh", "midplane", "face_volume")})


def record(stage, tag, meta, res):
    res = {k: v for k, v in res.items() if k != "checks"}
    with open(ROOT / f"{stage}.jsonl", "a") as fh:
        fh.write(json.dumps({"tag": tag, **meta, **res}) + "\n")
    return tag, res.get("accepted"), res.get("F_phys")


# ---------------------------------------------------------------- flat pore
def flat_job(j):
    from flat_pore import build
    law, rp, kb, kv = j["law"], j["rp"], j.get("kb"), j.get("kv")
    vc, na = j.get("vc", "node"), j.get("na", 96)
    tag = (f"flat_{law}_rp{rp}" + (f"_kb{kb:g}" if kb else "") + (f"_kv{kv:g}" if kv is not None else "")
           + ("" if vc == "node" else "_" + vc) + ("" if na == 96 else f"_na{na}") + (f"_vt{j['vtol']:g}" if "vtol" in j else "") + j.get("xtag", ""))
    d = ROOT / "flat" / tag
    if not (d / "row.json").exists():
        c = build("DOPC", law, rp, 0.0, kv=kv, na=na)
        c["geometry_init"]["rim_radial_extent"] = 2.0
        c["numerics"]["volume_constraint"] = vc
        if "vtol" in j:
            c["tolerances"]["volume_residual"] = j["vtol"]
        if kb:
            c["numerics"]["tail_bend"] = kb
        c["numerics"].update(j.get("xnum", {}))
        res = execute(d, c)
        if not res["accepted"] and law != "linear":       # one retry with the fallback numerics of the scans
            c["numerics"].update({"contact_rho": 1000.0, "focus_min": 0.01})
            res = execute(ROOT / "flat" / (tag + "_fb"), c)
    else:
        states, row = load_states(d); res = accept(states, min_quality_of(d))
    return record(j.get("stage", "flat"), tag, j, res)


def flat_jobs():
    J = [dict(law="linear", rp=rp) for rp in (2.0, 3.0)] + [dict(law="curved", rp=rp) for rp in (2.0, 3.0)]
    J += [dict(law="curved", rp=2.0, kb=1300.0), dict(law="curved", rp=3.0, kb=1300.0)]
    J += [dict(law="prism", rp=rp, kv=kv) for rp in (2.0, 3.0) for kv in (0.0, 100.0)]
    J += [dict(law="prism", rp=2.0, kv=kv) for kv in (10.0, 30.0, 300.0, 1000.0)]
    return flat_job, J


# ---------------------------------------------------------------- inclusion reliability
def incl_job(j):
    from inclusion import build
    dh, r = j["dh"], j.get("r", 2.0)
    kv, kw = j.get("kv", 100.0), {**MESH, **j.get("mesh", {})}
    vc = j.get("vc", "node")
    tag = f"incl_r{r}_dh{dh}_" + j["name"] + ("" if vc == "node" else "_" + vc) + (f"_vt{j['vtol']:g}" if "vtol" in j else "") + j.get("xtag", "")
    d = ROOT / "incl" / tag
    if not (d / "row.json").exists():
        c = build("DOPC", "prism", r, dh, d, **kw, **({"decay": j["decay"]} if "decay" in j else {}))
        c["numerics"]["face_volume_stiffness"] = kv
        c["numerics"]["volume_constraint"] = vc
        if "vtol" in j:
            c["tolerances"]["volume_residual"] = j["vtol"]
        c["numerics"].update(j.get("xnum", {}))
        res = execute(d, c, 3000)
        if not j.get("keep"):
            subprocess.run(["rm", "-rf", str(d / "run")])
    else:
        states, row = load_states(d); res = accept(states, min_quality_of(d))
    return record(j.get("stage", "incl"), tag, j, res)


def incl_jobs():
    J = []
    for dh in (0.4, 0.6):
        J += [dict(dh=dh, name="base")]
        J += [dict(dh=dh, name="na64", mesh=dict(na=64)), dict(dh=dh, name="na128", mesh=dict(na=128)),
              dict(dh=dh, name="na160", mesh=dict(na=160)), dict(dh=dh, name="radial", mesh=dict(first=0.05, last=0.5)),
              dict(dh=dh, name="rout18", mesh=dict(R_out=18.0)), dict(dh=dh, name="rout40", mesh=dict(R_out=40.0))]
        J += [dict(dh=dh, name=f"kv{kv:g}", kv=kv) for kv in (30.0, 300.0)]
        J += [dict(dh=dh, name=f"lam{lam}", decay=lam) for lam in (0.7, 3.0)]
    for dh in (-0.6, 0.0):
        J += [dict(dh=dh, name="na128", mesh=dict(na=128)), dict(dh=dh, name="rout40", mesh=dict(R_out=40.0))]
    return incl_job, J


# ---------------------------------------------------------------- scan
R_INC = [5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.25, 1.0, 0.75, 0.5]
DH = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]


def scan_job(j):
    from inclusion import build
    r, dh = j["r"], j["dh"]
    res = None
    for fb in (False, True):
        tag = f"scan_r{r}_dh{dh}" + ("_fb" if fb else "")
        d = ROOT / "scan" / tag
        if not (d / "row.json").exists():
            c = build("DOPC", "prism", r, dh, d, **MESH)
            c["numerics"]["face_volume_stiffness"] = 100.0
            if fb:
                c["numerics"].update(contact_rho=1000.0, focus_min=0.01)
            res = execute(d, c, 3000)
        else:
            states, row = load_states(d); res = accept(states, min_quality_of(d))
        subprocess.run(["rm", "-rf", str(d / "run")])
        if res["accepted"]:
            break
    return record("scan", tag, dict(j, fallback=fb), res)


def scan_jobs():
    # slow points first (large positive dH, small r) so that the pool does not end on a long tail
    J = [dict(r=r, dh=dh) for dh in sorted(DH, reverse=True) for r in R_INC]
    return scan_job, J


# ---------------------------------------------------------------- tube with a pore
def tube_job(j):
    import tube_base, tube_pore
    from membrane.formats import write_json
    law, kv, R, rp, ext = j["law"], j.get("kv"), j["R"], j.get("rp"), j.get("ext", 1.5)
    vc = j.get("vc", "node")
    sfx = "" if vc == "node" else "_" + vc
    rz = j.get("relax")
    basetag = f"base_{law}_R{R:g}" + (f"_kv{kv:g}" if kv else "") + sfx
    bdir = ROOT / "tube" / basetag
    if not (bdir / "row.json").exists():
        # one base tube per (law, kv, R): a lock directory avoids concurrent construction
        try:
            bdir.mkdir(parents=True)
        except FileExistsError:
            import time
            while not (bdir / "row.json").exists():
                time.sleep(20)
        else:
            c = tube_base.build("DOPC", R, law, kv=kv)
            c["numerics"]["volume_constraint"] = vc
            res = execute(bdir, c, 3000)
            if rp is None:
                return record(j.get("stage") or ("tube9" if j["R"] == 9.0 else "tube"), basetag, j, res)
    if rp is None:
        states, row = load_states(bdir); return record(j.get("stage") or ("tube9" if j["R"] == 9.0 else "tube"), basetag, j, accept(states, min_quality_of(bdir)))
    tag = (f"pore_{law}_R{R:g}_rp{rp:g}_ext{ext:g}" + (f"_kv{kv:g}" if kv else "") + sfx
           + (f"_rz-{rz[0]}{rz[1]:g}" if rz else "") + j.get("xtag", ""))
    d = ROOT / "tube" / tag
    if not (d / "row.json").exists():
        c = tube_pore.build("DOPC", rp, bdir / "run", d, law=law, rim_extent=ext,
                            thickness_numerics={"volume_constraint": vc, **({"face_volume_stiffness": kv} if kv else {}),
                                                **({"relax_mode": rz[0], "relax_zone": rz[1]} if rz else {}),
                                                **j.get("xnum", {})})
        res = execute(d, c, 3000)
    else:
        states, row = load_states(d); res = accept(states, min_quality_of(d))
    return record(j.get("stage") or ("tube9" if j["R"] == 9.0 else "tube"), tag, j, res)


def tube_jobs():
    J = []
    for law, kv in (("linear", None), ("prism", 0.0), ("prism", 100.0)):
        J.append(dict(law=law, kv=kv or None, R=5.0))
        for rp in (3.0, 2.0):
            for ext in (1.5, 3.0):
                J.append(dict(law=law, kv=kv or None, R=5.0, rp=rp, ext=ext))
    return tube_job, J


def tube9_jobs():
    """R = 9 nm: `linear` converged here in the earlier pilots (tube_pore_closure_problem.md)."""
    J = []
    for law, kv in (("linear", None), ("prism", 100.0), ("prism", 30.0)):
        J.append(dict(law=law, kv=kv, R=9.0))
        for rp in (1.5, 2.0):
            J.append(dict(law=law, kv=kv, R=9.0, rp=rp, ext=1.5))
    return tube_job, J


def face_jobs():
    """Per-face volume constraint (volume_constraint = "face", k_v = 0): inclusion r = 2, mesh refinement (locking test),
    flat pore, and the tube with a pore.  Results go to face.jsonl (stage key)."""
    J = []
    St = dict(stage="face", vc="face", kv=0.0)
    for dh in (-0.6, 0.0, 0.4, 0.6):
        J.append(("incl", dict(St, dh=dh, name="base")))
    for dh in (0.4, 0.6):
        for na in (64, 128, 160):
            J.append(("incl", dict(St, dh=dh, name=f"na{na}", mesh=dict(na=na))))
    for rp in (2.0, 3.0):
        J.append(("flat", dict(St, law="prism", rp=rp)))
    for na in (64, 128):
        J.append(("flat", dict(St, law="prism", rp=2.0, na=na)))
    for R, rps in ((9.0, (1.5, 2.0)), (5.0, (3.0, 2.0))):
        J.append(("tube", dict(St, law="prism", kv=None, R=R)))
        for rp in rps:
            for ext in (1.5, 3.0):
                J.append(("tube", dict(St, law="prism", kv=None, R=R, rp=rp, ext=ext)))
    return face_dispatch, J


def diag_jobs():
    """D1/D2 of tube_pore_closure_problem.md on the failing tube pore (R = 9, r_p = 1.5, kante 1.5), per-face volume mode:
    no closure (contact Y in M) / no volume constraint within `zone` nm of the throat."""
    St = dict(stage="diag", vc="face", kv=None, law="prism", R=9.0, rp=1.5, ext=1.5)
    J = [("tube", dict(St, relax=(mode, z))) for mode in ("closure", "volume") for z in (1.0, 2.0, 3.0)]
    return face_dispatch, J


def exp_jobs():
    """Closure fixes at the throat (R = 9, r_p = 1.5, kante 1.5, per-face volume): soft closure in the zone (variant B),
    pooled zone volume (Z), both, and a lower j_min."""
    St = dict(stage="exp", vc="face", kv=None, law="prism", R=9.0, rp=1.5, ext=1.5)
    J = []
    for kc in (1.0, 10.0, 100.0):
        J.append(("tube", dict(St, relax=("soft", 2.0), xtag=f"_kc{kc:g}", xnum={"soft_contact_stiffness": kc})))
    for z in (1.0, 2.0, 3.0):
        J.append(("tube", dict(St, relax=("pool", z))))
    J.append(("tube", dict(St, relax=("soft+pool", 2.0), xtag="_kc10", xnum={"soft_contact_stiffness": 10.0})))
    J.append(("tube", dict(St, relax=("soft+pool", 3.0), xtag="_kc10", xnum={"soft_contact_stiffness": 10.0})))
    J.append(("tube", dict(St, relax=("pool", 2.0), xtag="_fm0.01", xnum={"focus_min": 0.01})))
    J.append(("tube", dict(St, relax=("soft+pool", 2.0), xtag="_kc10_fm0.01", xnum={"soft_contact_stiffness": 10.0, "focus_min": 0.01})))
    J.append(("tube", dict(St, relax=None, xtag="_fm0.01only", xnum={"focus_min": 0.01})))
    return face_dispatch, J


def exp2_jobs():
    """Soft closure + pooled volume: scan of zone and stiffness (R = 9, r_p = 1.5), then r_p = 2 at the best-looking point."""
    St = dict(stage="exp2", vc="face", kv=None, law="prism", R=9.0, rp=1.5, ext=1.5)
    J = []
    for z, kc in ((3.0, 3.0), (3.0, 30.0), (3.0, 100.0), (4.0, 3.0), (4.0, 10.0), (4.0, 30.0), (4.0, 100.0), (5.0, 10.0)):
        J.append(("tube", dict(St, relax=("soft+pool", z), xtag=f"_kc{kc:g}", xnum={"soft_contact_stiffness": kc})))
    St2 = dict(St, rp=2.0)
    J.append(("tube", dict(St2, relax=("soft+pool", 3.0), xtag="_kc10", xnum={"soft_contact_stiffness": 10.0})))
    J.append(("tube", dict(St2, relax=("soft+pool", 4.0), xtag="_kc10", xnum={"soft_contact_stiffness": 10.0})))
    return face_dispatch, J


def smooth_jobs():
    """tail_smoothing (Dirichlet of the tail length, not physical) against the 3-sublattice zigzag of tail
    lengths at the tube-pore throat; per-face volume, no zones, no l_max. Flat pore r_p = 2, 3 as controls."""
    J = []
    for eps in (0.1, 0.3):
        x = dict(xtag=f"_ts{eps:g}", xnum={"tail_smoothing": eps})
        St = dict(stage="smooth", vc="face", kv=None, law="prism", **x)
        J += [("tube", dict(St, R=9.0, rp=1.5, ext=1.5)), ("tube", dict(St, R=9.0, rp=2.0, ext=1.5)),
              ("tube", dict(St, R=5.0, rp=2.0, ext=1.5)), ("tube", dict(St, R=5.0, rp=3.0, ext=1.5))]
        J += [("flat", dict(St, kv=0.0, rp=rp)) for rp in (2.0, 3.0)]
    return face_dispatch, J


def tv_jobs():
    """Per-face tail-length variance regularization (numerics.tail_variance, not physical) against the zigzag of
    tail lengths, with the tail-focus bound r >= 0 (focus_min 0). Per-face volume, no zones, no l_max."""
    def x(k):
        return dict(xtag=f"_tv{k:g}_fm0", xnum={"tail_variance": k, "focus_min": 0.0})
    St = dict(stage="tv", vc="face", kv=None, law="prism")
    J = [("tube", dict(St, R=R, rp=rp, ext=1.5, **x(3.0))) for R, rp in ((9.0, 1.5), (9.0, 2.0), (5.0, 2.0), (5.0, 3.0))]
    J += [("tube", dict(St, R=9.0, rp=1.5, ext=1.5, **x(k))) for k in (1.0, 10.0)]
    J += [("flat", dict(St, kv=0.0, rp=rp, **x(k))) for rp in (2.0, 3.0) for k in (0.0, 3.0)]
    J += [("incl", dict(St, kv=0.0, dh=dh, name="base", keep=True, **x(k))) for dh in (0.4, 0.6) for k in (0.0, 3.0)]
    return face_dispatch, J


def face2_jobs():
    """Per-face constraint with the volume tolerance tightened from 1 % to 0.1 %."""
    St = dict(stage="face2", vc="face", kv=0.0, vtol=0.001)
    J = [("incl", dict(St, dh=dh, name="base")) for dh in (-0.6, 0.0, 0.4, 0.6)]
    J += [("flat", dict(St, law="prism", rp=rp)) for rp in (2.0, 3.0)]
    return face_dispatch, J


def face_dispatch(item):
    kind, j = item
    j = dict(j)
    if kind == "tube" and j.get("kv") == 0.0:
        j["kv"] = None
    return {"incl": incl_job, "flat": flat_job, "tube": tube_job}[kind](j)


STAGES = {"tv": tv_jobs, "smooth": smooth_jobs, "exp2": exp2_jobs, "exp": exp_jobs, "diag": diag_jobs, "face2": face2_jobs, "face": face_jobs, "flat": flat_jobs, "incl": incl_jobs, "scan": scan_jobs, "tube": tube_jobs, "tube9": tube9_jobs}

if __name__ == "__main__":
    stage = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    (ROOT / stage).mkdir(parents=True, exist_ok=True)
    fn, jobs = STAGES[stage]()
    if stage == "tube9":      # same directory and result file as `tube`
        pass
    print(stage, len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
        for out in ex.map(fn, jobs):
            print(out, flush=True)
