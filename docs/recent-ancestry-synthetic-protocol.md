# Recent-ancestry mating: preregistered synthetic screening (2026-12-24)

Hypothesis: mild avoidance of close pedigree relatives during second-parent
selection preserves alternative niches and adaptation after a regime change.
Test this before touching financial data. This is a deliberately simplified
island model, not a performance claim for the production EDGE engine.

## Fixed design

- 24-bit genomes; four equally spaced peak templates (pairwise Hamming 16,
  based on three 8-bit blocks: 000, 011, 101, 110.
- Fitness is max over peaks of height minus Hamming distance / 24. Static
  heights [1,1,1,1]. Shifting landscape: [1,.70,.70,.70] for generations
  1–20, then [.70,.70,.70,1] for 21–40.
- Four islands, 16 individuals each, 40 evaluated generations, two elites
  by raw fitness; tournament size 3 on .75 fitness rank + .25 novelty rank.
  Novelty is mean Hamming distance to five nearest island neighbours.
  A uniform crossover (probability .55) selects each bit with equal
  probability; otherwise one-bit mutation of parent one.
  Ring migration every five generations copies the source best genome
  into the last birth slot of the next island; no extra evaluations.
- The baseline selects both tournament winners by combined score.
  Variant selects first identically, then second by combined score minus
  .25 times Jaccard overlap of each individual's self + last three
  genealogical ancestor levels. Same three candidates as baseline, no
  resampling, no extra random draws. Pedigree only, not genomic identity.
  Mutation ignores the second parent. Retained elites keep ID and ancestry;
  migrants preserve recent genealogy through a clone copy.
- Seeds 3101–3120 inclusive, matched initialization and random draws,
  both landscapes and both modes, total 80 runs; no repeated tuning,
  selection of favorable seeds or changing score after outcomes.

## Endpoints and fixed decision rule

Occupancy: number of the four distinct peaks with at least one individual
within Hamming distance <=4, across all islands, averaged over generations
21–40. Quality: average maximum population fitness over gens 21–40, and
average maximum fitness over gens 31–40 (recovery). Report paired mean
variant minus baseline of these endpoints, median paired deltas, counts
of positive/zero/negative per endpoint, plus average crossover pedigree
overlap and actual unchanged offspring counts.

Advance to an actual EDGE engine experiment **only if** both static and
shifting landscapes show mean occupancy improvement >=0.25 peak, positive
occupancy deltas in >10 of 20 seeds in each, and each mean quality and
recovery delta is >= -0.01. Also require reduced average crossover kinship
in both. Report all paired results regardless. If gates fail, keep lineage
telemetry observational; do not tune weights or invent alternate endpoints.
This synthetic gate is not sufficient to show improved trading performance.
Any market experiment must be separately preregistered with genuinely new
development and untouched evaluation data.

The model omits strategy families, habitat quota, duplicate rejection,
genome expression trees, costs, and detailed production archive novelty.
Results cannot be directly extrapolated to market robustness.
