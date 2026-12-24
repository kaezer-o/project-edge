import importlib.util
from pathlib import Path
import sys

import numpy as np

spec = importlib.util.spec_from_file_location(
    "recent_ancestry_benchmark",
    Path(__file__).resolve().parents[1] / "scripts" / "benchmark_recent_ancestry.py"
)
benchmark = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = benchmark
spec.loader.exec_module(benchmark)


def test_peaks_and_shift():
    d = np.count_nonzero(benchmark.PEAKS[:, None] != benchmark.PEAKS[None, :], axis=2)
    assert set(d.ravel()) == {0, 16}
    assert np.argmax(benchmark.heights("shift", 20)) == 0
    assert np.argmax(benchmark.heights("shift", 21)) == 3
    assert np.array_equal(benchmark.rank([1, 2, 2]), [0, .75, .75])


def test_bounded_pedigree_and_overlap():
    x = np.zeros(24, dtype=np.int8)
    founder = benchmark.Individual(x, "f", ())
    other = benchmark.Individual(x.copy(), "o", ())
    first = benchmark.offspring(x, "a", (founder, other))
    second = benchmark.offspring(x, "b", (founder,))
    assert first.ancestry == {"a", "f", "o"}
    assert benchmark.overlap(first, second) == 1 / 4
    previous = first
    for i in range(4):
        previous = benchmark.offspring(x, str(i), (previous,))
    assert previous.ancestry == {"0", "1", "2", "3"}
    assert len(previous.levels) == 3


def test_decision_gates():
    def pair(scenario, i):
        base = dict(occupancy=1., quality=.9, recovery=.9, kinship=.5,
                    unchanged=3, crossovers=5)
        changed = dict(base, occupancy=1.3, kinship=.3)
        return dict(scenario=scenario, seed=i, baseline={"endpoint": base},
                    variant={"endpoint": changed})
    pairs = [pair(s, i) for s in ("static","shift") for i in range(20)]
    assert benchmark.summarize(pairs)["advance"]
    pairs[0]["variant"]["endpoint"]["quality"] = 0.
    assert not benchmark.summarize(pairs)["advance"]
