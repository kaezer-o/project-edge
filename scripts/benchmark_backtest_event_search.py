"""Measure exact, optional event-search fills on training data only.

No evolution, no candidate selection, no development/final metrics are used.
"""
from __future__ import annotations
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

from edge.backtest import BacktestSettings, run_backtest
from edge.config import ExecutionConfig, RiskConfig
from edge.data import validate_source_interval
from edge.island_program_research import _prepare_frames
from edge.program import evaluate_program
from edge.program_evolution import available_strategy_families, strategy_family_program
from edge.providers import CSVOHLCProvider


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True)
    p.add_argument("--timeframe",choices=("H1","H4"),required=True)
    p.add_argument("--programs",type=int,default=30)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if not 1<=a.programs<=100 or not 1<=a.repeats<=5:
        p.error("Use 1–100 programs, 1–5 repeats")
    output=Path(a.output)
    if output.exists():
        p.error("Refusing to overwrite existing benchmark")
    raw=CSVOHLCProvider(a.input).load("EURUSD","M1")
    validate_source_interval(raw,"M1")
    train,_,_,features=_prepare_frames(raw,timeframe=a.timeframe,source_timeframe="M1")
    families=available_strategy_families(features)
    rng=np.random.default_rng(20261224)
    rows=[]
    for i in range(a.programs):
        family=families[i%len(families)]
        program=strategy_family_program(family,features,rng)
        signal=evaluate_program(program,train)
        args=dict(stop_atr=program.stop_atr,reward_risk=program.reward_risk,
                  execution=ExecutionConfig(spread_pips=.8,slippage_pips_per_side=.1),
                  risk=RiskConfig(),settings=BacktestSettings(pip_size=.0001,
                    price_basis="bid",max_holding_bars=program.max_holding_bars))
        timings={False:[],True:[]}
        for repeat in range(a.repeats):
            current={}
            for enabled in ([False,True] if repeat%2==0 else [True,False]):
                start=time.perf_counter()
                current[enabled]=run_backtest(train,signal,**args,event_search=enabled)
                timings[enabled].append(time.perf_counter()-start)
            for reference,fast in zip(current[False],current[True]):
                pd.testing.assert_frame_equal(reference,fast,check_exact=True)
        rows.append(dict(family=family,fingerprint=program.fingerprint(),
                         signal_density=float((signal!=0).mean()),
                         scalar_seconds=statistics.median(timings[False]),
                         event_search_seconds=statistics.median(timings[True]),
                         exact_trade_equity_parity=True))
    scalar=sum(row["scalar_seconds"] for row in rows)
    event=sum(row["event_search_seconds"] for row in rows)
    result=dict(timeframe=a.timeframe,train_bars=len(train),program_count=len(rows),
                repeats=a.repeats,final_test_evaluated=False,validation_evaluated=False,
                exact_trade_equity_parity=True,scalar_seconds=scalar,
                event_search_seconds=event,speedup=scalar/event,rows=rows)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))


if __name__=="__main__":
    main()
