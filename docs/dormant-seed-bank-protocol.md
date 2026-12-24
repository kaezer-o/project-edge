# Dormant seed-bank synthetic screening (predeclared Dec 24 2026)

Hypothesis: preserving and occasionally reintroducing previously evaluated,
diverse genotypes can recover adaptation after recurrence of an environment,
beyond a matched random-immigrant mechanism. This is a distinct mechanism
from recent-ancestry mating, not a retuning of that negative experiment.

- 24-bit binary genomes, four random peak templates spaced at Hamming >=9
  (separate landscape RNG, seed+999); maximum of peak height minus Hamming
  distance /24. Heights 1.0 dominant, .85 other peaks.
- Two new regimes: recurrent dominant peak 0,1,0 and novel 0,1,2.
  Three phases of 15 generations, 45 generations total. Seeds 4101–4116.
- Three islands, 16 individuals each; two elites by fitness, 3-way
  tournaments on .75 fitness rank + .25 local nearest-5-Hamming novelty rank;
  .55 uniform crossover otherwise one bit mutation; ring migration top
  individual every five generations. Matched initial populations and random
  streams, one random immigrant genome drawn each generation/island in all
  modes. All 48 current individuals evaluated exactly once per generation;
  no evaluation during reproduction, archive selection or migration.
- Baseline ordinary reproduction. Random control replaces last nonelite birth
  with one fresh uniform random genome every third generation (except if
  migration on same generation, so release cannot immediately be overwritten).
  Seed bank uses same slot/frequency, archive capacity 16 per island, only
  evaluated genomes, no future/peak information. Update bank with old
  retained entries + current genomes, retaining oldest entry first, then
  greedily maximizing minimum Hamming distance to retained entries,
  deterministic age and numeric ties. Track last evaluated generation,
  qualifying dormant members have not been evaluated in >=4 generations.
  Release most distant dormant member from current population by min-Hamming
  distance; tie oldest/numeric. If none qualifies use the matched uniform
  immigrant. Archives are updated in the seed-bank arm only; no extra fitness
  evaluation in any arm. Use chronological fitness and no oracle.
- Total 96 runs, fixed protocol. Report all paired results and actual archive
  releases/fallbacks/evaluation counts and measured wall time (not a
  controlled performance benchmark). No tuning or retesting on this screen.

Primary quality: mean best population fitness over phase 3 (gens 31–45);
pre-shift phase 1; phase 2 also reported. Occupancy: mean number of distinct
peaks within Hamming <=3 of any population member over phase 3.

Advance only if seed bank relative to **both** baseline and random controls
has mean phase 3 quality improvement >=.02 and improves >8 of 16 paired seeds
in recurrent regime, no mean phase 3 quality regression worse than .01 in
novel regime, no pre-shift mean quality regression worse than .01 in either,
and recurrent occupancy improvement >=.25 peak versus baseline. Require at
least one genuine dormant release per seed in each scenario and equal
evaluation counts. No market inference from synthetic success. Treat failure
as no adoption on this protocol; avoid adjusting archive size or weights
against these outcomes.
