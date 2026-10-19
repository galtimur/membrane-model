# closure_homotopy / regularize_directors — session findings (reverted)

## What was implemented

Plan: `/home/galimzyanov/.claude/plans/idempotent-juggling-pancake.md`
("General wedge-margin repair + geometric closure homotopy").

- **Part B** (`regularize_directors` in `geometry.py`): detects
  marginal/folded wedges at mesh-generation time via a dimensionless
  margin `qmin/(2*area*h)` and repairs them by damped blending toward the
  area-weighted neighbor-average director, capped per sweep
  (`_STEP_CAP=0.3`) and only applied non-worsening. This part worked
  correctly — verified to clear `target_margin=0.2` on both coarse and
  full-resolution reference meshes, with dedicated unit tests passing.
- **Part A** (`closure_homotopy` stage in `optimizer.py`): a new stage
  inserted between `alpha_closure` and `closure_soft` meant to advance
  `X, n, alpha` toward closure in small certificate-admissible
  predictor steps (steepest descent, step-halved on `ValidationError`)
  followed by short L-BFGS corrector relaxations, looping until
  `closure_gap_max <= 0` or `HOMOTOPY_MAX_STALLED_CYCLES` consecutive
  stalls.

Schema (`schemas/v2.schema.json` / `src/membrane/schema.json`), docs
(`README.md`, `docs/data_contract.md`), and tests were updated to match.
Full diff saved alongside this file: `closure_homotopy_wip.diff`.

## Result: it did not fix the original problem

Full-resolution end-to-end run (`membrane init examples/reference_pore.json
--force && membrane solve examples/reference_pore_run`, 7-stage pipeline):

```
alpha_closure      gap=0.4096  F=298 kT
closure_homotopy   gap=0.4096  F=298 kT   <- unchanged, bit-for-bit identical
closure_soft       gap=0.4096  F=298 kT   <- still unchanged
closure_mid        gap=0.4596  F=1100 kT  <- gap got WORSE
closure_target     gap=0.5096  F=3261 kT  <- gap got worse again
mesh_relax         gap=0.5096  F=3261 kT  -> FAILED: terminal ratio 0.0499998 < epsilon_q=0.05
```

`regularize_directors` did raise the starting rim margin as intended (no
regression there), but the `closure_homotopy` stage itself made **zero**
net progress on `closure_gap_max` — energy and gap are identical to the
last digit across `alpha_closure` -> `closure_homotopy` -> `closure_soft`.
`homotopy_stalled_gap` was never triggered (predictor steps were always
certificate-admissible), so the loop wasn't failing to find safe steps —
it converged and simply had nothing left to improve.

## Root cause

The predictor direction is `-gradient` of the *same* blended energy
functional used by the corrector and by `closure_soft` itself
(`k_c=0.2`, identical weight). There is no mechanism that specifically
targets the closure gap — once that functional's local stationary point
is reached (which `alpha_closure`'s preceding relaxation had basically
already found), `closure_homotopy` just re-finds the same point with
smaller steps. It is not qualitatively different from running
`closure_soft` again.

Downstream, `closure_mid`/`closure_target` then ramp `k_c` against that
same frozen local optimum, and the gap and energy explode — the exact
original failure mode the whole plan was meant to prevent, just deferred
by two stages instead of fixed.

## Implication for a future attempt

The predictor step needs a direction that actually reduces `closure_gap_max`
specifically — e.g. derived from the closure term's own gradient alone
(not the full blended objective), or an explicit geometric
contact-avoidance move (push mesh points away from their nearest
neighbor by the violated amount) — rather than steepest descent on the
same multi-term functional the later penalty-ramp stages already use.
Simply gating step size against the certificate, without changing the
search direction's objective, does not change the point it converges to.

## Status

All code/schema/doc/test changes from this session were reverted after
this diagnosis (see `closure_homotopy_wip.diff` for the full content, if
resuming this work later). `regularize_directors` (Part B) worked and may
be worth re-landing on its own, independent of the `closure_homotopy`
redesign.
