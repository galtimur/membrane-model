# Area per lipid α(s) and hydration along the rim of the flat MD pore

Script: `rim_alpha.py`.  Created 2026-12-24.  Model-free: uses only atom positions and lipid counts.

## Question

The continuum model gives α ≈ 0.6–0.8 at the rim of the pore (at the neutral surface X, which lies h0 above
the tail-end surface M).  A flat bilayer cannot be stretched homogeneously this far: water enters the core
and opens a pore.  So is the large α at the rim real (and then why is the rim not flooded), or is it an
artefact of the model geometry?  This analysis measures α along the rim directly in all-atom MD.

## Method

1. **Pore axis, per frame.**  The pored bilayer is the one with most water within |z − z_mid| < 1 nm.  The
   pore axis is at the maximum of the smoothed 2D density of that core water, refined by the mean within
   2 nm.  This is the same procedure as in `mean_field.py`.
2. **Levels.**  Each lipid of the pored bilayer gives one marker per level, in cylindrical coordinates
   (ρ = distance from the axis, ζ = height above the mid-plane):
   - `P`: phosphorus (head);
   - `C2`: glycerol;
   - `CO`: mean of the ester carbons C21 and C31;
   - `HX`: model level X, the atom whose mean depth |ζ| in the flat part equals h0 = 1.5 nm; for DOPC
     this is C31 (1.53 nm), fixed by `--hx C31`.

   Mean depths in the flat part, in nm: N 2.17, P 2.03, C2 1.72, C21 1.61, C31 1.53, C22 1.54, C32 1.41,
   C218/C318 (chain ends) 0.36.  The chain ends of the two leaflets overlap near ζ = 0, so they do not
   define a surface, and no α is given for them.
3. **Mean meridian.**  For each level, the (ρ, ζ) cloud of all frames is pooled.  It defines one curve:
   lower flat part → around the rim (polar binning around the rim centre) → upper flat part.  The pore
   joins the two leaflets into one sheet.  Arc length s runs along the curve: s = 0 at the rim (ζ = 0),
   s > 0 in the upper leaflet, s < 0 in the lower one.
4. **Area per lipid.**  Each marker is projected onto the nearest point of the curve.  For each s-bin
   (Δs = 0.2 nm):
   - n(s): lipids per frame in the bin;
   - A(s) = Σ 2πρ ds: area of the surface of revolution of the bin;
   - a(s) = A/n, and α(s) = a(s)/a_far − 1.

   a_far is the mean of a over the flat part ρ ∈ [3, L/2 − 0.3] for the same level.  For comparison,
   a_int = box area / lipids per leaflet of the intact bilayer.  The rim zone value is
   Σ A / Σ n − 1 over the bins with |s| < S.
5. **Water.**
   - Oxygen density, relative to bulk, on an (s, n) grid around the CO curve.  n is the signed normal
     distance, n > 0 towards the water.  `n50(s)` is where the density drops to half the bulk value.
   - Contacts: per lipid, the number of distinct water oxygens within 0.45 nm of its deep chain carbons
     (C24–C218, C34–C318).  These are binned by the lipid's s on the CO curve and compared with the flat
     part (|s| = 3–4 nm) and with the intact bilayer.
6. **Checks.**  Each check is a separate tag:
   - `--align`: shift ρ in each frame by (rim radius of that frame − median);
   - `--rsel small|mid|large`: frames by tercile of the CO rim radius.

## Running

```bash
cd development/md_analysis
# original trajectory (data/md/trajs/flat.{gro,xtc}, 0.8-100 ns, 100 ps/frame)
python rim_alpha.py --step 1 --tag flat
python rim_alpha.py --step 1 --align --tag flat_align
for r in small mid large; do python rim_alpha.py --step 1 --rsel $r --tag flat_$r; done
# new GROMACS replicas (data/md/sim/run/rep_T, T = 40..100; water SOL/OW is handled)
for T in 40 50 60 70 80 90 100; do
  python rim_alpha.py --gro ../../data/md/sim/run/rep_$T/start.gro --xtc ../../data/md/sim/run/rep_$T/prod.xtc \
                      --step 1 --tag rep$T
done
```

Plot α(s) across the rim (lower monolayer → rim → upper monolayer) with the meridians:
`python plot_rim_alpha.py flat flat_small flat_large` → `out/rim_alpha_profile_<tag>.png`.

Run it on cores 64–79 (`taskset -c 64-79`): the MD replicas are pinned to the other cores.  The full
trajectory takes about 1 min.  Outputs go to `out/rim_alpha_<tag>.{log,csv,npz,png}`, and the summary of
all tags to `out/rim_alpha_summary.txt`.  CSV columns: level, s, rho, zeta, n_lip_per_frame, a, a_err
(5 time blocks), alpha_far, alpha_int.

## Results, 2026-12-24 (flat.xtc, 939 frames with a pore)

The pore is narrow.  Rim radius of the CO level: median 0.93 nm, std 0.16 nm, p10–p90 0.70–1.11 nm.
Rim radius of the P level ≈ 0.55 nm.

Rim zone α, relative to a_far of the same level:

| set | frames | R_CO | P | CO | C2 | HX (C31) | HX, \|s\|<1.0 |
|---|---|---|---|---|---|---|---|
| all | 939 | 0.92 | +0.35 | +0.71 | +0.70 | +0.64 | +0.54 |
| aligned | 939 | 0.92 | +0.28 | +0.68 | +0.65 | +0.62 | +0.53 |
| small pore | 313 | 0.74 | +0.62 | +1.03 | +1.04 | +0.87 | +0.67 |
| mid | 313 | 0.92 | +0.23 | +0.60 | +0.56 | +0.52 | +0.47 |
| large pore | 313 | 1.05 | +0.19 | +0.55 | +0.53 | +0.53 | +0.49 |

The first five columns of α are for |s| < 0.6 nm.

Along the rim, the HX level gives α ≈ +0.6–0.8 at |s| < 0.6, +0.3–0.4 at s ≈ 0.8, +0.15 at s ≈ 1.5, and
0 from s ≈ 2.5 on (ρ ≈ 2.5 nm).  The P level stays at +0.15–0.35 everywhere.

Water:
- Water–deep-tail contacts per lipid: 5.2 at the rim, 2.2 in the flat part, 2.27 in the intact bilayer.
  That is ×2.3 at the rim.
- n50 relative to the CO surface: +0.2–0.3 nm at the rim, +0.35–0.42 nm in the flat part.  The 50 % water
  surface comes about 0.1–0.15 nm closer to the carbonyls at the rim.

Reference areas: a_int = 0.683 nm².  a_far: P 0.703, CO 0.675, C2 0.684, HX 0.675 nm².  The flat part at
3–4.2 nm is still slightly perturbed, so a_far differs between levels by up to 4 %.  This uncertainty in
the reference is small next to the rim values.

### Interpretation (preliminary)

- **The large α at the rim is real in MD**, not only in the model.  At the level of the model's neutral
  surface (h0, C31), and at the glycerol and carbonyl levels, the rim lipids cover 1.5–1.7 times the area
  they cover in the flat part.  It is +50–100 % depending on the pore size, and the model's 60–80 % lies
  in this range.
- **The rim is not flooded, but it is wetter.**  Deep tail carbons of rim lipids see 2.3 times more water
  than in the flat part.  The water front moves about 0.1–0.15 nm towards the carbonyls.  The headgroups
  are much less spread (α_P ≈ +0.2–0.35): the P surface lies about 0.5 nm closer to the axis, where the
  saddle geometry (meridional radius ≈ 1.5 nm, azimuthal ≈ 0.9 nm) shrinks the area.  The heads close
  the gap over the stretched glycerol/carbonyl level.  A flat bilayer stretched by 60 % has no such
  geometric shielding, which is why it porates while the rim does not.
- Consequence for the energy law: the large-α branch at the rim includes partial hydration of the tails.
  A homogeneous stretching experiment on a flat bilayer can reach this only with water kept out of the
  core (restraint), and then it measures a different state.  How to obtain f(α) at α ≈ 0.5–1 consistently
  with the rim is still open.

### Why α depends so strongly on the level (geometry, not error)

At the rim, α_P ≈ +0.3 and α_CO ≈ +0.7: a factor 2–3 in α.  In area per lipid the difference is about
20 %.  Compare 1 + α (or a), not α:

- a_P / a_CO = 0.82 at |s| < 0.6 nm and 0.88 at |s| < 1.0 nm;
- a_P / a_CO = 1.04 in the flat part.

The cause is that a thin belt of the rim, cut by normals to the monolayer, holds the same molecules at
every level: each lipid has both a P and a C31 in it.  The lipid count is the same, but the belt area is
not.  For a parallel surface shifted by δ towards the water,
dA_δ = (1 + δ k_mer)(1 − δ/ρ) dA, where k_mer is the meridional curvature.

- **Azimuthal direction (around the pore).**  The C31 and CO levels lie at ρ ≈ 0.9 nm, the heads at
  ρ ≈ 0.5 nm.  The circumference at the neutral level is about twice as long.
- **Meridional direction (across the rim).**  The heads are on the outer side of the bend, so their arc is
  longer.  This compensates only partly: the rim is a saddle, and the azimuthal curvature (ρ ≈ 0.9 nm) is
  the stronger one.

Numerical check, offsetting the mean CO meridian by δ = 0.45 nm (the P–CO depth difference in the flat
part) towards the water:

| area ratio | \|s\| < 0.6 | \|s\| < 1.0 |
|---|---|---|
| pure geometry, parallel offset CO → P | 0.69 | 0.78 |
| observed a_P / a_CO | 0.82 | 0.88 |
| flat part | 1.04 | 1.04 |

Geometry accounts for the whole difference, and more.  The heads are slightly *less* crowded than a
parallel surface would be, because the head layer at the rim is thinner: actual ρ_P = 0.52 nm, against
0.45 nm for the parallel offset.  C31 and CO are 0.03 nm apart and agree (a_HX/a_CO = 0.96–1.01).

Picture: in the azimuthal direction a rim lipid is a wedge, narrow at the heads (crowded near the pore
axis) and wide at the glycerol/upper-chain level.  The "stretching" of the rim lives at that deeper level,
and the heads cover it.  In the flat part there is no wedge, and all levels give the same area.

Consequences:
1. At the rim α is not an invariant.  "How stretched the rim is" has a meaning only together with the
   level; the spread between levels is 20–30 % in area.
2. The neutral-surface argument is at its limit.  The decoupling of α and J_n holds to first order in
   δ·J, where δ is the uncertainty in the position of X.  At the rim δ·J ~ 0.3–0.5.  The model's rim
   stretching energy is therefore sensitive to where X sits (h0 = 1.5 nm): moving X by 0.2–0.3 nm changes
   the rim α by tens of percent.
3. At the model's own level (C31, depth h0) MD gives α ≈ +0.6–0.7, matching the model's 60–80 %.  Model
   and MD agree when the same level is used.  What remains open is whether the flat-geometry law
   K_a α²/2 is the right price for it.

### Caveats

- α refers to the **mean** (axisymmetric, time-averaged) surface of each level, with markers projected
  along its normal.  Bins near the rim contain about 1 lipid per frame, so the block errors there are
  ±0.2–0.5 per bin.  Use the rim-zone sums.
- Pore axis accuracy: the water-based centre differs from the centre of a circle fitted to the CO ring by
  0.12 nm (median), 0.19 nm (p90).  The ring is nearly circular (radial scatter 13 %).  The resulting
  bias of ⟨ρ⟩ is below 0.01 nm, and `--align` changes the rim α by ≤ 0.07.
- Which molecular level corresponds to the model's X is a choice (depth = h0).  CO, C2 and C31 give the
  same rim α within ±0.07.  P differs strongly; see above.
- One trajectory (100 ns, one pore).  To be repeated on the 7 GROMACS replicas (data/md/sim/run, 100 ns
  each, started 2026-12-24 from frames 40–100 ns of flat.xtc).

## Next

1. Run on the replicas (commands above) and pool them: error bars, dependence on pore size.
2. Same quantities in the model solution for a pore of the same size: α(s) at X, the P-equivalent level,
   rim radius.  Compare on one plot.
3. Energy law at large α: decide how to probe it (restrained flat stretching vs. something rim-like).
