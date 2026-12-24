# Habitat resources experiment v1

**Research only. Freeze before inspecting this variant's development results.**
The running torch-signal-backend campaign is the comparison baseline and is not
modified. Candidate search is not independent evidence of trading profitability.

## Hypothesis

A bounded ecological resource quota preserves useful habitat specialists that
otherwise lose reproductive competition to high aggregate fitness. This is
different from adding new indicator genes or optimizing more parameters.
The life cycle still uses family protection, global elites, novelty,
mutation/crossover, and migration. This intervention adds local habitat
survival and habitat qualification/extinction telemetry; it is not a claim
of biological species or a complete lineage implementation.

## Fixed method

* First chronological third of the training prefix calibrates the existing
  HabitatModel. No validation or test data fits or updates it.
* The remaining two training eras each require at least 10 completed trades
  per habitat dimension (regime, volatility, structure), assigned to the
  completed signal candle, never the entry candle. Trades crossing the era
  boundary are excluded; unknown habitats are excluded.
* A niche qualifies only if its shrunken net-R mean is positive in both
  eras. Score is the minimum of those two means, each sum(R)/(n+20).
  Positive existing global training fitness is required.
* Up to four additional distinct behaviour champions per 32-member island,
  rarest qualified niche first; existing global and family elites retain
  precedence. Local niche champions already surviving do not consume a
  slot. No further quota if fewer than 25% island slots are available for
  births; existing family selection is unchanged. Migration cannot evict
  protected niche survivors. Finalist ranking and all validation gates
  remain identical to baseline.
* Config and niche version participate in checkpoint signature. Disabled
  by default; original disabled run signature/config remain compatible.

## Matched comparison

After the baseline eight cases finish, compare H4/H1 seeds 2061–2064 using
the identical 128 population, 30 generations, 2 migrants every 2 generations,
novelty 0.25, family quota 2, finalist limit 100, similarity 0.95, training
and validation minima 60, bid, 0.8 pip spread + 0.1 pip slip, verified
torch-cuda, and **only** add `--niche-elite-slots 4`.
Do not execute the final-test flag.

Primary outcome: number of runs with >=1 strict development candidate
(>=60 trades, positive expectancy and PF >1 in all three chronological
validation windows, positive expectancy and PF >1 at 2x costs, max drawdown
<=20%). Secondary: count, per-run best worst-window expectancy,
genome/behaviour diversity, qualified niches occupied/lost, actual quota
usage, runtime, and any negative effects. Compare all eight pairs; report
zero-effect slots and failed candidates. Do not select the intervention
by a single lucky seed. This historic comparison remains exploratory
because the baseline development results have already been observed.
No repeat tuning on holdout. Prospective evaluation requires a frozen
candidate and sufficiently long unseen data, and must distinguish data
gaps and different providers.
