# MD runs of the flat DOPC pore stabilised with Hub's joint coordinate ξ_p

Set up 2026-12-24.  Data and inputs: `data/md/sim/` (not in git).  Analysis: `rim_alpha.py` (see `rim_alpha.md`).

## Why

Unbiased replicas (GROMACS 2023.2, 7 × ~35 ns, `data/md/sim/run/rep_*`) started from frames 40–100 ns of
`flat.xtc`.  The pore closed in rep_90 (after ~22 ns) and rep_100 (after ~8 ns), and it narrowed in rep_40,
rep_70 and rep_80.  All were stopped on 2026-12-24.

The pore in the original `flat.xtc` was not stationary either: ξ_p went 2.95 → 2.0 → 1.3 between 10 and 100 ns.

Ways of keeping it open:
- **tension / constant area** (Leontiadou et al. 2004): rejected, because it distorts the deformation, and
  the balance point is unknown;
- **restraints on phosphates / lipid exclusion cylinder:** rejected, because they impose the rim shape;
- **chosen: a bias on Hub's collective variable ξ_p** (Hub & Awasthi JCTC 2017; Hub JCTC 2021; Starke,
  Allolio & Hub PNAS Nexus 2025).  For an open pore, ξ_p = R/R0.  R is obtained from the number n_P of polar
  heavy atoms (water O plus phosphate O11–O14) in a 1 nm slab at the membrane centre, inside a cylinder of
  radius R + 0.5 nm: n_P v0 = π R² · 1 nm.  The bias acts on this one number, not on the rim shape.

Key property: any bias that depends only on ξ leaves the conditional distribution P(x | ξ) unchanged.  The
rim structure at a given ξ (R) is therefore unbiased.  With a lower wall (flat-bottom-high), frames above
the wall are exactly Boltzmann-distributed (conditioned on the pore being open).

## Software

- Hub's GROMACS chain-coordinate fork, branch `main` (GROMACS 2021.6 with geometry `pore-slices+radius`),
  from https://gitlab.com/cbjh/gromacs-chain-coordinate.
- Built as docker image `gmxchain:2021.6`: CUDA 11.8, sm_86/89, AVX2_256.  Dockerfile in
  `data/md/sim/hubbuild/`.  Wrapper: `data/md/sim/gmxc`; it passes the `SLICE_COORD_*` and
  `PORE_EXPANSION_*` environment variables through, and the GPU is chosen with `GPUS`.
- The original unbiased runs used the NGC image `nvcr.io/hpc/gromacs:2023.2`, wrapper `data/md/sim/gmxd`.
  It needs `--runtime=nvidia`.  GPU 4 is in compute mode Prohibited and must not be used.

## Parameters (`data/md/sim/hub/hub_env.sh`)

- `SLICE_COORD_N=30`: calibrated by reruns on the intact bilayer of `flat.xtc`, giving ξ_ch = 0.247 (the
  target is ≈ 0.25).  Other values gave: N 22 → 0.085, 26 → 0.162, 34 → 0.332, 38 → 0.403.
- `D=0.1`, `ZETA=0.75`, `CYL_R=1.2`; `PORE_EXPANSION_H=1.0`, `RMAX=-1`, `RMAX_RELATIVE=0.5`, `W=0.1`,
  `XI_SWITCH=0.925`, `XI_DELTA=0.05`.
- R0 = 0.38848 nm, detected automatically and identical in all runs.
- Pull groups: `TAILS` (chain carbons C22–C218 and C32–C318 of the pored bilayer) and `POLAR` (water OW plus
  phosphate O11–O14).  They are added by `hub/add_groups.py`.

**Pitfall:** in `mdrun -rerun` the counting radius Rmax is *not* updated.  It stays at its initial value
(0.597 nm), so R is capped and ξ_p comes out too low (1.4 instead of 2.0).  For reruns, set
`PORE_EXPANSION_RMAX=2.0 PORE_EXPANSION_RMAX_RELATIVE=-1`.

ξ_p of the original `flat.xtc` (rerun with Rmax = 2 nm, t > 5 ns):

| | p5 | p10 | p25 | p50 | p75 | p90 |
|---|---|---|---|---|---|---|
| ξ_p | 1.23 | 1.30 | 1.59 | 1.92 | 2.08 | 2.26 |
| R, nm | 0.48 | 0.50 | 0.62 | 0.75 | 0.81 | 0.88 |

R (the water-channel radius) is close to the P rim radius ρ_P ≈ 0.55 nm.  The CO rim radius is about 0.93 nm.

## Set A: original pore size (`data/md/sim/hub/setA`)

- System: the original two-bilayer box, 131 456 atoms, 9.1 × 9.1 × 15.3 nm.  Pored bilayer = DOPC block 2.
- Starts: `start_{40,50,60}.gro`, i.e. frames 40, 50 and 60 ns of `flat.xtc`.
- Bias: `flat-bottom-high` (lower wall only) at ξ_p = 1.9 (R = 0.74 nm, the median of `flat.xtc`),
  k = 2000 kJ/mol.  The potential is zero above the wall.
- 0.5 ns equilibration with new velocities, then 100 ns production; xtc every 100 ps, pullx/pullf every 1 ps.
- Containers `hubA_r{40,50,60}` on GPUs 0, 1, 2.  Restart: `run_rep.sh <T> <pinoffset>` (uses `-cpi`).
- A first attempt with the wall at ξ_p = 1.1 was discarded after 10 min: its percentiles were wrong because
  of the rerun pitfall above.

## Set B: R = 2 nm (`data/md/sim/hub/setB`)

- System: the intact bilayer of `run/rep_100` (last frame), cut out with its water slab and replicated 2 × 2.
  960 DOPC, 43 560 water, 12 NaCl; 263 184 atoms, 18.2 × 18.2 × 7.6 nm (`data/md/sim/big`,
  `extract_bilayer.py`).  Energy minimisation, then 5 ns NPT (GROMACS 2023.2).
- Pore opening: umbrella pulling along ξ_p from 0.25 to 5.15 (R = 2.0 nm) in 15 ns, k = 3000.  The cylinder
  is frozen at the box centre up to ξ_p = 0.7 (`hub_pull.env`), as Hub recommends for large patches.
- Hold: umbrella at ξ_p = 5.15, k = 1000 kJ/mol (σ_R ≈ 0.02 nm).  The line-tension offset is about 0.003 nm.
  100 ns.
- Weak flat-bottomed z-layer on C2 (`-DZLAYER`): |z − z_centre| < 2.4 nm, k = 100, with reference `ref.gro`
  (C2 placed at the bilayer centre).  It suppresses large undulations of the big patch.  C2 sits at
  |z| ≈ 1.7 nm (less at the rim), so the layer is inactive for normal configurations.
- 3 replicas from the same equilibrated structure with different velocity seeds, on GPUs 3, 5, 6.

## Performance (RTX 4090, 2 fs)

| system | build | GPUs | ns/day |
|---|---|---|---|
| 131k atoms, unbiased | 2023.2 | 1 | 279 |
| 131k atoms, unbiased | 2023.2 | 2 | 160 |
| 131k atoms, unbiased | 2023.2 | 4 | 150 |
| 131k atoms, ξ_p wall | 2021.6 chain | 1 | 213 |
| 263k atoms, unbiased | 2023.2 | 1 | 136–150 |
| 263k atoms, unbiased | 2023.2 | 2 | 59 |
| 263k atoms, unbiased | 2023.2 | 3 | 75 |

The 4090s have no peer-to-peer link ("CNS", no NVLink), so a single run split over several GPUs is slower
than on one GPU.  Use one replica per GPU.

## Analysis plan

Run `rim_alpha.py` on each replica's `prod.xtc` / `hold.xtc`.  Bin by ξ_p, taken from `pullx` at the frame
times.  For set A, use the frames above the wall (bias = 0) as the unbiased ensemble.  Compare α(s) at the
h0 level for R ≈ 0.75 nm and R = 2 nm.

## Incidents and the watchdog (2026-12-25)

- **setB rep_3 crash** at t ≈ 7.94 ns of pulling (ξ_p ≈ 2.8), around 22:30 on 2026-12-24.  Error:
  `Weight sum over slices is zero, W = 0` in `pullutil.cpp:1311`, preceded by
  `switch_func_3rd_order_polynomial(): x = nan`.  The system was healthy right up to the crash (energies,
  T = 303 K, LINCS all normal).  The NaN appears inside the collective-variable code: zRelMembrane is
  computed relative to the cylinder z, which is the COM of TAILS.  If that is NaN, every slice is empty and
  W = 0.  Most likely a rare corrupted coordinate in the GPU→CPU copy used by the CPU pull code
  (`-update gpu`).  It does not repeat: after the restart from the 22:24 checkpoint the run passed the same
  point.  Once in about 4 h × 6 runs.
- The restart at 00:15 was done by another Claude session.  Its files are `rep_3.crash1.out` and
  `rep_3/pull.crash1.log`.
- **`hub/watchdog.sh`** (nohup, started 00:23 on 2026-12-25) checks the containers every minute.  After a
  GROMACS "Fatal error" it copies the .out file and the logs to `*.crashN.*` and runs `docker start`; the run
  scripts resume with `-cpi`, and the setB pull → hold transition happens automatically.  At most 5 restarts
  per container.  Manual stops and normal ends are only logged.  Events go to `hub/watchdog.log`.
  Stop it with `pkill -f watchdog.sh`.
- **setB rep_3, second crash** at ~12.7 ns (ξ_p ≈ 4.3), 01:35, with the same error; the watchdog restarted it.
  Only rep_3 crashes; its outer slices 27–29 are nearly empty (N_p ≈ 1).  Likely mechanism: in the gradient
  of the cylinder centre, the factor 1/sum_fz[s] is singular for a slice holding a single atom at the edge
  of the switching function.  The force becomes huge, the coordinates turn NaN on the next step, the COM of
  TAILS is NaN, and W = 0.  The crash happens on the same step and the restart uses an earlier checkpoint,
  so the data are not corrupted.  Mitigation for the night: watchdog limit raised to 30 restarts, and
  checkpoints every 5 min (`-cpt 5`, from the next restart on).  Possible real fixes, to decide with the
  user: guard small sum_fz in `pullutil.cpp`, or freeze the cylinder (SLICE_COORD_FREEZE_CYLINDER) during
  the hold.
- Note: `pkill -f watchdog.sh` also kills the calling shell.  Kill the watchdog by its PID (printed in
  watchdog.log).
- 02:24–02:52: rep_3 entered the hold and kept crashing every 10–20 min (crashes 3–5; one variant was
  "box ... = nan": the NaN had reached the pressure coupling).  Just before a crash the umbrella energy
  jumps to about 137 kJ/mol; in between, ξ_p sits at 5.0–5.1 as in rep_2.  The other 5 runs had no crash.
  Changes at 02:52: checkpoints every 1 min (`-cpt 1`, from the next restart on) and the watchdog limit
  raised to 300.  To decide in the morning: freeze the cylinder during the hold, or patch the 1/sum_fz
  singularity.
