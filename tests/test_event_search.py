"""Differential parity with scalar CPU fills across randomized market paths."""
import numpy as np
import pandas as pd
import pytest

from edge.backtest import BacktestSettings, run_backtest
from edge.config import ExecutionConfig, RiskConfig


def synthetic(seed, n=600, density=.05, with_gaps=True, actual_ask=False):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-03-07", periods=n, freq="h", tz="UTC")
    close = 1.1 + np.cumsum(rng.normal(0, .0002, n))
    op = np.r_[close[0], close[:-1]]
    op += rng.normal(0, .00008, n)
    hi = np.maximum(op, close) + rng.uniform(0, .00035, n)
    lo = np.minimum(op, close) - rng.uniform(0, .00035, n)
    atr = rng.uniform(.0002, .0015, n)
    atr[rng.choice(n, 15, replace=False)] = np.nan
    frame = pd.DataFrame(dict(open=op, high=hi, low=lo, close=close, atr_14=atr), index=idx)
    if with_gaps:
        before, after, contaminated = [np.zeros(n, dtype=bool) for _ in range(3)]
        positions = rng.choice(np.arange(2,n-4), 12, replace=False)
        before[positions] = True
        after[positions-1] = True
        before[positions[0]] = False
        after[positions[1]-1] = False
        for k in positions[2:4]:
            contaminated[k:k+3] = True
        frame["edge_gap_execution_before"] = before
        frame["edge_gap_execution_after"] = after
        frame["edge_gap_contaminated"] = contaminated
        frame["edge_gap_seconds_before"] = before*7200
        frame["edge_gap_seconds_after"] = after*7200
        frame["edge_gap_duration_seconds"] = contaminated*10800
    spread = rng.uniform(.25, 2.5, n)
    frame["spread_pips"] = spread
    if actual_ask:
        for name in ["open","high","low","close"]:
            frame["ask_"+name]=frame[name]+spread*.0001
    sig = pd.Series(rng.choice([-1,0,1],n,p=[density/2,1-density,density/2]),index=idx)
    return frame,sig


@pytest.mark.parametrize("seed", range(24))
def test_event_search_exact_randomized(seed):
    density = [.0,.02,.15,.5,1.0][seed%5]
    frame,seq=synthetic(seed,density=density,with_gaps=seed%3!=0,actual_ask=seed%2==0)
    args=dict(stop_atr=[.75,1.,2.,3.][seed%4],reward_risk=[1.,2.,3.][seed%3],
              execution=ExecutionConfig(spread_pips=.8,slippage_pips_per_side=.1,
                  commission_round_trip_pips=.08,swap_long_pips_per_rollover=-.2,
                  swap_short_pips_per_rollover=.1,triple_swap_weekday=2),
              risk=RiskConfig(max_daily_loss=.005,max_trades_per_day=3),
              settings=BacktestSettings(max_holding_bars=[5,21,40,160][seed%4],
                                        price_basis="mid" if seed%4==1 else "bid"))
    ref=run_backtest(frame,seq,**args)
    fast=run_backtest(frame,seq,**args,event_search=True)
    for a,b in zip(ref,fast):
        pd.testing.assert_frame_equal(a,b,check_exact=True)


def test_event_search_exact_long_hold_and_gap_fill():
    f,s = synthetic(18,n=600,density=0,with_gaps=False)
    f.loc[:,["open","close"]]=1.1
    f["high"]=1.10001;f["low"]=1.09999;f["atr_14"]=.01
    s.iloc[2]=1;s.iloc[150]=-1;s.iloc[370]=1
    f["edge_gap_execution_before"]=False;f["edge_gap_execution_after"]=False
    f.loc[f.index[250],"edge_gap_execution_before"]=True
    f["edge_gap_contaminated"]=False;f.loc[f.index[400:405],"edge_gap_contaminated"]=True
    f.loc[f.index[400:405],"low"]=1.08
    kw=dict(stop_atr=1.,reward_risk=2.,execution=ExecutionConfig(),risk=RiskConfig(),
            settings=BacktestSettings(max_holding_bars=160,price_basis="bid"))
    ref=run_backtest(f,s,**kw)
    opt=run_backtest(f,s,**kw,event_search=True)
    assert set(ref[0].exit_reason) >= {"opposite_signal","data_gap_exit"}
    for a,b in zip(ref,opt): pd.testing.assert_frame_equal(a,b,check_exact=True)
