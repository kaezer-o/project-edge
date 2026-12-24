import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location("dormant_bank",Path(__file__).resolve().parents[1]/"scripts"/"benchmark_dormant_seed_bank.py")
bank=importlib.util.module_from_spec(spec)
spec.loader.exec_module(bank)


def test_archive_uses_evaluated_genomes_bounded_and_deterministic():
    old={0:(1,1),bank.MASK:(1,2)}
    population=[1,2,3,7,15]
    out=bank.update_archive(old,population,8,capacity=4)
    assert len(out)==4
    assert set(out)<=set(old)|set(population)
    assert out==bank.update_archive(old,population,8,capacity=4)
    assert out[0]==(1,1)


def test_release_has_no_oracle_and_fallback():
    archive={0:(1,1),bank.MASK:(1,7)}
    assert bank.release(archive,[bank.MASK],8,42)==(0,True)
    assert bank.release(archive,[bank.MASK],3,42)==(42,False)


def test_templates_and_shift():
    peaks=bank.templates(4101)
    assert len(set(peaks))==4
    assert all(bank.hamming(a,b)>=9 for i,a in enumerate(peaks) for b in peaks[i+1:])
    assert [bank.dominant("recurrent",g) for g in (1,16,31)]==[0,1,0]
    assert [bank.dominant("novel",g) for g in (1,16,31)]==[0,1,2]


def test_gate_checks_both_controls():
    def row(s, i):
        a=dict(phase1_quality=.9,phase2_quality=.85,phase3_quality=.9,
               phase3_occupancy=1.,evaluations=2160,dormant_releases=0,random_immigrants=0,wall_seconds=1.)
        b=dict(a,phase3_quality=.93,phase3_occupancy=1.3,dormant_releases=3)
        return dict(scenario=s, seed=i, baseline={"endpoint":a},
                    immigrant={"endpoint":a.copy()},seed_bank={"endpoint":b})
    rows=[row(s,i) for s in bank.SCENARIOS for i in range(16)]
    assert bank.summarize(rows)["advance"]
    for row in rows:
        row["immigrant"]["endpoint"]["phase3_quality"]=.94
    assert not bank.summarize(rows)["advance"]
