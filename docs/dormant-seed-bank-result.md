# Dormant seed-bank screening: not adopted

The fixed 96-run synthetic experiment on 16 seeds, two scenarios and three
arms completed Dec 24 2026. Protocol and implementation were committed
locally before seeing outcomes; checksums and all seed endpoints accompany
the result.

| Endpoint | Baseline | Random immigrant | Dormant seed bank |
|---|---:|---:|---:|
| Phase 1 best fitness (both scenarios) | .90924 | .90889 | .90889 |
| Phase 2 best fitness (both scenarios) | .85000 | .85000 | .85000 |
| Phase 3 recurrent best fitness | 1.00000 | 1.00000 | 1.00000 |
| Phase 3 novel best fitness | .85000 | .85000 | .85000 |
| Phase 3 peak occupancy (both scenarios) | 1.000 | 1.000 | 1.000 |
| Fitness evaluations per run | 2,160 | 2,160 | 2,160 |
| Mean genuine dormant releases | 0 | 0 | 33 |
| Mean random immigrants | 0 | 36 | 3 |

All 16 paired seeds in each scenario had the same phase 3 recovery/occupancy
across the three arms. Actual dormant releases occurred in every seed,
not merely fallback immigrants. The returning first dominant peak was
retained by all methods, so recurrence had a ceiling effect; no arm found
the new optimum. Added archive work had about 0.02–0.03 seconds/run
observed overhead, not a controlled speed measurement.

**Decision:** no adoption. All evaluation, genuine-release, pre-shift and
novel no-regression gates passed; both recurrent paired/quality gain gates
and recurrent occupancy gain gate failed. This specific simplified
screen does not establish whether a different dormant mechanism could work.
No adjustments or alternate outcomes were sought after the screen.
No market data were examined. Preserve the previously verified habitat
selection branch and observational genealogy; new financial experiments
require an independent dataset and frozen protocol.
