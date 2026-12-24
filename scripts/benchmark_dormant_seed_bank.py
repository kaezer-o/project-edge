"""Fixed synthetic comparison, not a financial backtest."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

BITS, ISLANDS, SIZE, GENERATIONS = 24, 3, 16, 45
MASK = (1 << BITS) - 1
SEEDS = range(4101, 4117)
MODES = ("baseline", "immigrant", "seed_bank")
SCENARIOS = ("recurrent", "novel")


def hamming(a, b):
    return (int(a) ^ int(b)).bit_count()


def templates(seed):
    rng = np.random.default_rng(seed + 999)
    peaks = []
    while len(peaks) < 4:
        x = int(rng.integers(0, MASK + 1))
        if all(hamming(x, y) >= 9 for y in peaks):
            peaks.append(x)
    return peaks


def dominant(scenario, g):
    if scenario not in SCENARIOS:
        raise ValueError("unknown scenario")
    return 0 if g <= 15 else 1 if g <= 30 else 0 if scenario == "recurrent" else 2


def ranks(values):
    arr = np.asarray(values)
    return ((arr[:, None] > arr).sum(axis=1) + .5 * ((arr[:, None] == arr).sum(axis=1) - 1)) / (len(arr) - 1)


def update_archive(archive, population, g, capacity=16):
    pool = dict(archive)
    for genome in population:
        first = pool.get(genome, (g, g))[0]
        pool[genome] = (first, g)
    selected = [min(pool, key=lambda x: (pool[x][0], x))]
    remaining = set(pool) - set(selected)
    distances = {x: hamming(x, selected[0]) for x in remaining}
    while remaining and len(selected) < capacity:
        best = min(remaining, key=lambda x: (-distances[x], pool[x][0], x))
        selected.append(best)
        remaining.remove(best)
        for x in remaining:
            distances[x] = min(distances[x], hamming(x, best))
    return {x: pool[x] for x in selected}


def release(archive, population, g, fallback):
    candidates = [x for x, (_,last) in archive.items() if g-last >= 4]
    if not candidates:
        return fallback, False
    return min(candidates, key=lambda x: (-min(hamming(x,p) for p in population), archive[x][0], x)), True


def simulate(seed, scenario, mode):
    if mode not in MODES:
        raise ValueError("unknown mode")
    start=time.perf_counter()
    peaks=templates(seed)
    rng=np.random.default_rng(seed)
    populations=[[int(x) for x in rng.integers(0,MASK+1,SIZE)] for _ in range(ISLANDS)]
    archives=[{} for _ in range(ISLANDS)]
    history=[]
    n_eval=n_release=n_fallback=0
    for g in range(1,GENERATIONS+1):
        current=[]; best=[]; occupied=set(); maxima=[]
        dom=dominant(scenario,g)
        for i,pop in enumerate(populations):
            distance=[[hamming(x,p) for p in peaks] for x in pop]
            fitness=[max((1. if j==dom else .85)-d/BITS for j,d in enumerate(row)) for row in distance]
            n_eval += len(pop)
            maxima.append(max(fitness))
            occupied.update(j for row in distance for j,d in enumerate(row) if d<=3)
            novelty=[sum(sorted(hamming(x,y) for k,y in enumerate(pop) if k!=j)[:5])/5 for j,x in enumerate(pop)]
            score=.75*ranks(fitness)+.25*ranks(novelty)
            elite=sorted(range(SIZE),key=lambda j:(-fitness[j],j))[:2]
            best.append(pop[elite[0]])
            new=[pop[j] for j in elite]
            random_immigrant=int(rng.integers(0,MASK+1))
            if mode=="seed_bank":
                archives[i]=update_archive(archives[i],pop,g)
            for j in range(2,SIZE):
                a,b=rng.choice(SIZE,3,replace=False),rng.choice(SIZE,3,replace=False)
                first=pop[max(a,key=lambda k:score[k])]
                second=pop[max(b,key=lambda k:score[k])]
                if rng.random()<.55:
                    mask=int(rng.integers(0,MASK+1))
                    child=(first&mask)|(second&(MASK^mask))
                else:
                    child=first^(1<<int(rng.integers(0,BITS)))
                new.append(child)
            if g%3==0 and g%5!=0 and mode!="baseline":
                if mode=="seed_bank":
                    new[-1],genuine=release(archives[i],pop,g,random_immigrant)
                    n_release+=int(genuine); n_fallback+=int(not genuine)
                else:
                    new[-1]=random_immigrant; n_fallback+=1
            current.append(new)
        history.append({"generation":g,"best_fitness":max(maxima),"occupancy":len(occupied)})
        if g%5==0:
            for i in range(ISLANDS): current[i][-1]=best[(i-1)%ISLANDS]
        populations=current
    def mean(name, a, b):
        return float(np.mean([row[name] for row in history[a:b]]))
    endpoint={"phase1_quality":mean("best_fitness",0,15),
              "phase2_quality":mean("best_fitness",15,30),
              "phase3_quality":mean("best_fitness",30,45),
              "phase3_occupancy":mean("occupancy",30,45),
              "evaluations":n_eval,"dormant_releases":n_release,
              "random_immigrants":n_fallback,"wall_seconds":time.perf_counter()-start}
    return {"endpoint":endpoint,"history":history}


def summarize(rows):
    summary={}
    for scenario in SCENARIOS:
        group=[p for p in rows if p["scenario"]==scenario]
        summaries={}
        for control in ("baseline","immigrant"):
            compared={}
            for key in ("phase1_quality","phase2_quality","phase3_quality","phase3_occupancy",
                        "evaluations","dormant_releases","random_immigrants","wall_seconds"):
                a=np.array([p[control]["endpoint"][key] for p in group])
                b=np.array([p["seed_bank"]["endpoint"][key] for p in group])
                delta=b-a
                compared[key]={"control_mean":float(a.mean()),"bank_mean":float(b.mean()),
                               "mean_delta":float(delta.mean()),"median_delta":float(np.median(delta)),
                               "positive":int((delta>1e-12).sum()),"zero":int((abs(delta)<=1e-12).sum()),
                               "negative":int((delta<-1e-12).sum())}
            summaries[control]=compared
        summary[scenario]=summaries
    gates={}
    for scenario in SCENARIOS:
        for control in ("baseline","immigrant"):
            x=summary[scenario][control]
            gates[f"{scenario}_{control}_phase1"]=x["phase1_quality"]["mean_delta"]>=-.01
            if scenario=="recurrent":
                gates[f"{scenario}_{control}_phase3_gain"]=x["phase3_quality"]["mean_delta"]>=.02
                gates[f"{scenario}_{control}_phase3_pairs"]=x["phase3_quality"]["positive"]>8
            else:
                gates[f"{scenario}_{control}_phase3"]=x["phase3_quality"]["mean_delta"]>=-.01
    gates["recurrent_occupancy"]=summary["recurrent"]["baseline"]["phase3_occupancy"]["mean_delta"]>=.25
    gates["genuine_releases"]=all(row["seed_bank"]["endpoint"]["dormant_releases"]>0 for row in rows)
    gates["equal_evaluations"]=all(len({row[m]["endpoint"]["evaluations"] for m in MODES})==1 for row in rows)
    return {"summary":summary,"gates":gates,"advance":all(gates.values())}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): raise SystemExit("output already exists")
    rows=[{"scenario":s,"seed":seed,**{m:simulate(seed,s,m) for m in MODES}} for s in SCENARIOS for seed in SEEDS]
    protocol=Path(__file__).resolve().parents[1]/"docs/dormant-seed-bank-protocol.md"
    report={"protocol_sha256":hashlib.sha256(protocol.read_bytes()).hexdigest(),
            "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"pairs":rows,**summarize(rows)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f: json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k!="pairs"},indent=2))

if __name__=="__main__": main()
