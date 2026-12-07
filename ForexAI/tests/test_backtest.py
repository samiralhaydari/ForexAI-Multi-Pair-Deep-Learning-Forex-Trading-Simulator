import pandas as pd
import numpy as np
from src.backtesting.engine import BacktestConfig,run_backtest

def _fixture():
    ts=pd.date_range("2025-01-01",periods=40,freq="h",tz="UTC")
    close=1.1+np.arange(40)*0.0002
    df=pd.DataFrame({"timestamp":ts,"pair":"EUR/USD","open":close,"high":close+0.0005,"low":close-0.0005,"close":close})
    idx=pd.DatetimeIndex(ts,name="timestamp")
    features=pd.DataFrame({"atr":np.full(40,0.0004)},index=idx)
    return df,features,ts

def test_backtest_empty_signals_returns_zero_trades():
    df,features,ts=_fixture()
    probs=np.tile(np.array([[[0.1,0.8,0.1]]]),(30,1,1))
    trades,summary=run_backtest({"EUR/USD":df},probs,ts[:30],["EUR/USD"],BacktestConfig(),{"EUR/USD":features})
    assert trades.empty
    assert summary["trades"]==0

def test_atr_exit_backtest_returns_valid_trade_schema():
    df,features,ts=_fixture()
    probs=np.tile(np.array([[[0.9,0.05,0.05]]]),(30,1,1))
    cfg=BacktestConfig(initial_capital=10000,risk_pct=0.5,confidence_threshold=0.85,exit_mode="atr",max_holding_bars=3)
    trades,summary=run_backtest({"EUR/USD":df},probs,ts[:30],["EUR/USD"],cfg,{"EUR/USD":features})
    assert summary["trades"] >= 1
    assert {"entry_time","exit_time","net_pnl","exit_reason"}.issubset(trades.columns)
