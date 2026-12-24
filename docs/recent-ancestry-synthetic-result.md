# Recent-ancestry mating synthetic screening: not adopted

The fixed 80-run experiment completed on 2026-12-24. The protocol file
was committed before outcomes and its SHA-256 is recorded in the output.
The corrected template spacing is Hamming 16; the unfinished parenthesis
in the protocol is merely a formatting error. No outcomes were used to
change the protocol or selection penalty.

| Endpoint | Static baseline | Static variant | Shift baseline | Shift variant |
|---|---:|---:|---:|---:|
| Mean peak occupancy (gens 21–40) | 1.9000 | 1.9625 | 1.0000 | 1.0000 |
| Mean best fitness (gens 21–40) | 1.0000 | 1.0000 | .7000 | .7000 |
| Recovery fitness (gens 31–40) | 1.0000 | 1.0000 | .7000 | .7000 |
| Mean crossover pedigree overlap | .3134 | .2303 | .3150 | .2318 |

Static occupancy increased in 3/20 pairs, was unchanged in 15, decreased in
2. Shift occupancy and quality were unchanged in all 20. Both methods
failed to reach the new optimal peak after the shift. Crossover counts
were identical in every paired run. Mean overlap was reduced in all 40
pairs; unchanged offspring decreased, but this did not translate to the
predeclared exploration or adaptation benefit.

**Decision:** no advancement to market data or production selection. All
quality and relatedness gates pass; both occupation gates fail in both
landscapes. Recent ancestry telemetry remains observational. The negative
result is limited to this simplified synthetic model; it neither proves
nor disproves usefulness in real financial data.

Full run output can be reproduced with
`python scripts/benchmark_recent_ancestry.py --output <new-path>.json`.
The committed summary retains every paired seed endpoint and the checksum
of the original full report, including per-generation histories.
No financial data or previously frozen candidate were used.
