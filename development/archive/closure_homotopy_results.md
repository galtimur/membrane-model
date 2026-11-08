# closure_homotopy Part A + Part B: implementation and results

This documents an attempt to fix pore-closure convergence by combining two
changes on top of the continuation pipeline described in
`closure_homotopy_findings.md`. The full diff is saved as
`closure_homotopy_part_ab.diff` in this directory (reverted from the working
tree; not merged).

## What was implemented

**Part A — `closure_homotopy` stage with a corrected predictor direction.**
A new named stage `("closure_homotopy", 0.2, 2.0, 1.0)` was inserted between
`alpha_closure` and `closure_soft`. Its predictor step uses
`closure_gradient()` (new function in `functional.py`), the gradient of the
*raw closure energy alone* (`k_c=1`, isolated from the rest of the blended
functional), not the blended energy's gradient. This was the diagnosed fix
for the prior reverted attempt: a blended-energy gradient can be ~0 at a
point where the closure gap is still open, so a predictor built from it
stalls immediately. `closure_gradient` was verified correct against a
finite-difference check (`test_closure_gradient_matches_isolated_energy`).
The stage runs a certificate-gated steepest-descent predictor (step-halved
on `ValidationError` down to a floor, `HOMOTOPY_STEP_FLOOR_RATIO`) followed
by a short L-BFGS corrector (`_run_closure_homotopy` in `optimizer.py`),
repeated until `closure_gap_max <= 0` or `HOMOTOPY_MAX_STALLED_CYCLES`
consecutive predictor cycles fail to find an admissible step
(`homotopy_stalled_gap`, a non-fatal diagnostic flag).

**Part B — `regularize_directors` mesh repair.**
New functions in `geometry.py` (`_triangle_areas`, `_wedge_margins`,
`_vertex_margins`, `_neighbor_average_directors`, `regularize_directors`)
blend a vertex's director toward the area-weighted average of its neighbors
whenever its worst incident-wedge margin (`qmin/(2*area*h)`, dimensionless)
falls below a target (`numerics.director_margin`, default 0.2), raising
`ValidationError` if the repair is infeasible within the iteration budget.
Wired into `generate_pore` unconditionally, and into `cli.py`'s `prepare()`
import branch behind an opt-in `initialization.regularize_directors` flag.

Both parts were individually correct: all finite-difference and unit tests
passed, including new coverage
(`test_closure_gradient_matches_isolated_energy`,
`test_closure_homotopy_decreases_closure_gap`,
`test_regularize_directors_repairs_marginal_vertex`,
`test_regularize_directors_raises_when_infeasible`). Full suite: 38/38
passing.

## End-to-end result: convergence still fails

Running `membrane init` + `membrane solve` on the full-resolution
`examples/reference_pore.json` (mesh_resolution
20×24×96) with both parts active:

```
status: failed
stop_reason: line_search_failed at mesh_relax iteration 1:
  Wedge t0030_0000_a vertex 1: terminal ratio 0.0499998 below epsilon_q=0.05
```

Stage trace (`terminal_ratio_margin_min`, `closure_gap_max`):

```
local            margin_min ≈ 3.93e-09
alpha_closure    margin_min ≈ 4.26e-09   gap=0.4096
closure_homotopy margin_min ≈ 4.26e-09   gap=0.4096  (unchanged)
closure_soft     margin_min ≈ 4.26e-09   gap=0.4096
closure_mid      margin_min ≈ 4.26e-09   gap=0.4596
closure_target   margin_min ≈ 4.26e-09   gap=0.5096
mesh_relax       margin_min ≈ 4.26e-09   gap=0.5096  -> FAIL
```

`membrane init` itself succeeds — `regularize_directors` repairs the
initial director seed without raising. But by the end of the `local` stage
(plain energy relaxation, `k_c=0`, no closure term at all), the mesh has
already been pulled back to `terminal_ratio_margin_min ≈ 4e-9` — i.e.,
pinned at the admissibility certificate boundary — independent of anything
`closure_homotopy` or `regularize_directors` do. `closure_homotopy`'s
predictor then starts with essentially zero room and makes literally no
progress (`closure_gap_max` is bit-for-bit identical before and after:
0.4096 → 0.4096).

## Conclusion

Both diagnosed root causes (bad predictor direction, margin-starved initial
director seed) were real bugs and are fixed correctly in isolation, but
neither is the actual blocker for this example. The true cause is that
ordinary energy minimization (`local`/`alpha_closure`, with no closure
penalty active yet) drives this particular pore geometry's wedge margins
down to the certificate boundary on its own — a property of the energy
landscape near the throat, not of the initialization or the predictor. Any
closure-approaching stage that starts after `local`/`alpha_closure` inherits
a geometry with ~0 slack, so no predictor direction (correct or not) can
take an admissible step without first addressing *why* plain energy
relaxation pins the mesh to the boundary.

Next steps would need to investigate the `local`/`alpha_closure` stage
dynamics directly (e.g., whether the admissibility certificate margin
should be fed back into those stages' objective, or whether the reference
mesh/mesh_resolution choice makes the throat triangles inherently
boundary-adjacent even at rest) — out of scope for this attempt.

This implementation was reverted from the working tree after verification;
see `closure_homotopy_part_ab.diff` for the full change set if revisiting.
