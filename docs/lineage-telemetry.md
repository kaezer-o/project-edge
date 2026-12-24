# Observational genealogy for the island engine (v1)

Enable with `edge evolve-program-islands ... --lineage-telemetry`.
This is a measurement intervention, not a fitness or selection intervention.
No extra RNG draws, evaluations, or data are required. The default is off;
off-mode configuration signatures remain compatible with existing checkpoints.
Enabled runs have a distinct signature and cannot resume an untraced population.

Each initial slot has a stable founder ID, even if two genomes are identical.
Retained elites keep their individual identity. The accepted offspring (not
discarded duplicate attempts) gets a birth ID, records its actual invoked
mutation or crossover operator, parent IDs, accepted attempt and child genome
hash. A mutation uses only the first tournament winner; a crossover invokes
both parents. If a generic callback supplies no operator receipt, its winners
are explicitly labeled unknown selected parents and ancestry is a possible
pedigree, not verified parentage. Exact hash matches are recorded separately:
an invoked crossover or mutation need not change a genotype.

Migration is a copy to a destination slot, not removal from the source island;
the migrant gets a new ID and records source island, source individual and
replaced birth. Children discarded through migration are separately counted.
Each transition records evaluated IDs and aligned genome hashes, next IDs,
retirements, lost founder representation, per-island founder descendants,
founder-island diversity and distinct founder sets. The final transition is
included even though its next population is not used until resume or finalist
selection. The current founder sets and aligned identities are checkpointed;
no transitive historical event graph is duplicated in runtime state.

Founder ancestry is a pedigree union, not a measurement of actual surviving
genes, and can saturate rapidly. Founder disappearance means no represented
descendants under this definition; it is not evidence of biological species
extinction. Individuals can retire while their descendants survive.
No ancestry-based selection or biological speciation claim yet. To test such
an intervention, define a defensible behavioural/genomic distance and a
matched, predeclared experiment on new development data, with separate
untouched evaluation data. Never reuse the locked prospective EURUSD cohort
or the consumed USDJPY challenge as an independent test.

Verification: fixed-seed synthetic island run with enrichment, migration and
duplicate behaviour; telemetry-on vs off exact population, non-lineage
history, archive and RNG state; resumed vs uninterrupted exact pedigree and
population; independent replay of ancestry, births, migrations, and extinctions;
program research entry point on synthetic market frame, identical candidates
and winner, no final-test evaluation.
