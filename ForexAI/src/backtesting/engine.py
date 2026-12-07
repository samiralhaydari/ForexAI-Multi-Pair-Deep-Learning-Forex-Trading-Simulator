from __future__ import annotations
import math
import pandas as pd
import numpy as np

class BacktestConfig:
    def __init__(self, initial_capital=10000.0, risk_pct=1.0, confidence_threshold=0.85,
                 exit_mode="next_close", spread_pips=1.2, slippage_pips=0.2,
                 commission_per_lot_side=3.5, stop_atr=1.5, target_atr=2.0,
                 max_holding_bars=24, max_open_positions=3, max_aggregate_risk_pct=3.0,
                 daily_loss_limit_pct=3.0, max_drawdown_pct=10.0, pip_value_by_pair=None):
        self.initial_capital=float(initial_capital); self.risk_pct=float(risk_pct)
        self.confidence_threshold=float(confidence_threshold); self.exit_mode=exit_mode
        self.spread_pips=float(spread_pips); self.slippage_pips=float(slippage_pips)
        self.commission_per_lot_side=float(commission_per_lot_side); self.stop_atr=float(stop_atr)
        self.target_atr=float(target_atr); self.max_holding_bars=int(max_holding_bars)
        self.max_open_positions=int(max_open_positions); self.max_aggregate_risk_pct=float(max_aggregate_risk_pct)
        self.daily_loss_limit_pct=float(daily_loss_limit_pct); self.max_drawdown_pct=float(max_drawdown_pct)
        self.pip_value_by_pair=pip_value_by_pair or {}

def pip_size(pair):
    return 0.01 if pair.endswith("JPY") else 0.0001

def _quote_to_account_rate(pair, rates, account="USD"):
    quote=pair.split("/")[1]
    if quote==account: return 1.0
    direct=f"{quote}/{account}"; inverse=f"{account}/{quote}"
    if direct in rates and rates[direct]>0: return float(rates[direct])
    if inverse in rates and rates[inverse]>0: return 1.0/float(rates[inverse])
    return None

def _execution_prices(direction, mid_entry, mid_exit, pair, cfg):
    half_spread=(cfg.spread_pips*pip_size(pair))/2
    slip=cfg.slippage_pips*pip_size(pair)
    entry=mid_entry + direction*(half_spread+slip)
    exit_=mid_exit - direction*(half_spread+slip)
    return entry,exit_

def _candidate_trade(pair, signal_time, signal_row, next_i, df, direction, confidence, atr, rates, cfg):
    if next_i>=len(df) or not np.isfinite(atr) or atr<=0: return None
    entry_bar=df.iloc[next_i]
    # The target is the next H1 candle. Skip gaps (including weekends) rather than treating
    # the next available session candle as a one-hour-ahead observation.
    if pd.Timestamp(entry_bar.timestamp)-pd.Timestamp(signal_time) != pd.Timedelta(hours=1):
        return None
    mid_entry=float(entry_bar.open)
    stop_dist=max(float(atr)*cfg.stop_atr, pip_size(pair)*2)
    target_dist=max(float(atr)*cfg.target_atr, pip_size(pair)*2)
    if cfg.exit_mode=="next_close":
        exit_i=next_i; exit_mid=float(entry_bar.close); exit_reason="H1_CLOSE"
    else:
        stop=mid_entry-direction*stop_dist
        target=mid_entry+direction*target_dist
        exit_i=min(next_i+cfg.max_holding_bars-1,len(df)-1)
        exit_mid=float(df.iloc[exit_i].close); exit_reason="MAX_HOLD"
        for j in range(next_i,exit_i+1):
            bar=df.iloc[j]; o=float(bar.open); h=float(bar.high); l=float(bar.low)
            if direction==1:
                stop_hit=l<=stop; target_hit=h>=target
                if stop_hit and target_hit:
                    exit_i=j; exit_mid=min(o,stop); exit_reason="STOP_BOTH_TOUCHED_STOP_FIRST"; break
                if stop_hit:
                    exit_i=j; exit_mid=min(o,stop); exit_reason="STOP_LOSS"; break
                if target_hit:
                    exit_i=j; exit_mid=max(o,target); exit_reason="TAKE_PROFIT"; break
            else:
                stop_hit=h>=stop; target_hit=l<=target
                if stop_hit and target_hit:
                    exit_i=j; exit_mid=max(o,stop); exit_reason="STOP_BOTH_TOUCHED_STOP_FIRST"; break
                if stop_hit:
                    exit_i=j; exit_mid=max(o,stop); exit_reason="STOP_LOSS"; break
                if target_hit:
                    exit_i=j; exit_mid=min(o,target); exit_reason="TAKE_PROFIT"; break
    exit_bar=df.iloc[exit_i]
    entry_exec,exit_exec=_execution_prices(direction,mid_entry,exit_mid,pair,cfg)
    conversion=_quote_to_account_rate(pair,rates)
    if conversion is None: return None
    risk_amount=cfg.initial_capital*(cfg.risk_pct/100.0)
    units=risk_amount/(stop_dist*conversion)
    lots=units/100000.0
    gross_quote=units*direction*(exit_exec-entry_exec)
    gross_account=gross_quote*conversion
    commission=lots*cfg.commission_per_lot_side*2
    net=gross_account-commission
    return {
        "pair":pair,"direction":"LONG" if direction==1 else "SHORT","signal_time":signal_time,
        "entry_time":entry_bar.timestamp,"exit_time":exit_bar.timestamp,
        "entry_price":entry_exec,"exit_price":exit_exec,"units":units,"lots":lots,
        "confidence":confidence,"stop_distance":stop_dist,"exit_reason":exit_reason,
        "gross_pnl":gross_account,"commission":commission,"net_pnl":net,
        "holding_bars":int(exit_i-next_i+1),"risk_budget":risk_amount,
    }

def run_backtest(data_by_pair: dict, probabilities: np.ndarray, signal_times, pairs: list[str], config: BacktestConfig, feature_frames: dict | None=None):
    """Signal at completed candle t; enter at next candle open. Class order: LONG, NEUTRAL, SHORT."""
    if probabilities.ndim!=3 or probabilities.shape[1]!=len(pairs) or probabilities.shape[2]!=3:
        raise ValueError("Probability tensor must have shape [samples, pairs, 3].")
    if len(signal_times)!=probabilities.shape[0]:
        raise ValueError("Signal timestamp count does not match prediction count.")
    threshold=config.confidence_threshold
    candidates=[]
    eligible_predictions=0
    directional_signals=0
    directional_correct=0
    indexed={p:data_by_pair[p].sort_values("timestamp").reset_index(drop=True) for p in pairs}
    feature_frames=feature_frames or {}
    for s_idx, signal_time in enumerate(signal_times):
        rates={}
        for p,df in indexed.items():
            prior=df[df.timestamp<=signal_time]
            if not prior.empty: rates[p]=float(prior.iloc[-1].close)
        for p_idx,pair in enumerate(pairs):
            probs=probabilities[s_idx,p_idx]
            cls=int(np.argmax(probs)); confidence=float(probs[cls])
            df=indexed[pair]
            positions=df.index[df.timestamp==pd.Timestamp(signal_time)].tolist()
            if not positions: continue
            i=positions[-1]
            if i+1>=len(df): continue
            if pd.Timestamp(df.iloc[i+1].timestamp)-pd.Timestamp(signal_time) != pd.Timedelta(hours=1):
                continue
            eligible_predictions += 1
            if cls in (0,2) and confidence>=threshold:
                directional_signals += 1
                actual_return=float(df.iloc[i+1].close)/float(df.iloc[i].close)-1.0
                if (cls==0 and actual_return>0) or (cls==2 and actual_return<0):
                    directional_correct += 1
            if cls not in (0,2) or confidence<threshold: continue
            fframe=feature_frames.get(pair)
            atr=float(fframe.loc[pd.Timestamp(signal_time),"atr"]) if fframe is not None and pd.Timestamp(signal_time) in fframe.index else np.nan
            direction=1 if cls==0 else -1
            candidate=_candidate_trade(pair,signal_time,df.iloc[i],i+1,df,direction,confidence,atr,rates,config)
            if candidate: candidates.append(candidate)
    candidates.sort(key=lambda x:(x["entry_time"],x["pair"]))
    # Event-driven portfolio accounting: P&L is realized only at exit time.
    equity=config.initial_capital; peak=equity; halted=False
    accepted=[]; pending=[]; daily_realized={}; day_start_equity={}
    max_dd=0.0

    def realize_until(cutoff=None, all_remaining=False):
        nonlocal equity, peak, max_dd, pending, halted
        due=[t for t in pending if all_remaining or pd.Timestamp(t["exit_time"])<=cutoff]
        due.sort(key=lambda x:x["exit_time"])
        for closed in due:
            exit_day=str(pd.Timestamp(closed["exit_time"]).date())
            day_start_equity.setdefault(exit_day,equity)
            equity += closed["net_pnl"]
            daily_realized[exit_day]=daily_realized.get(exit_day,0.0)+closed["net_pnl"]
            peak=max(peak,equity)
            if peak>0: max_dd=max(max_dd,(peak-equity)/peak)
            if peak>0 and (peak-equity)/peak >= config.max_drawdown_pct/100:
                halted=True
            pending.remove(closed)

    for trade in candidates:
        entry_time=pd.Timestamp(trade["entry_time"])
        realize_until(entry_time)
        if halted:
            continue
        active=[x for x in pending if pd.Timestamp(x["exit_time"])>entry_time]
        if len(active)>=config.max_open_positions:
            continue
        if any(x["pair"]==trade["pair"] for x in active):
            continue
        active_risk=sum(x["risk_budget"] for x in active)
        scale=equity/config.initial_capital if config.initial_capital>0 else 1.0
        scaled_risk=trade["risk_budget"]*scale
        if active_risk+scaled_risk > equity*(config.max_aggregate_risk_pct/100):
            continue
        entry_day=str(entry_time.date())
        if entry_day not in day_start_equity:
            day_start_equity[entry_day]=equity
        day_loss_limit=day_start_equity[entry_day]*(config.daily_loss_limit_pct/100)
        if daily_realized.get(entry_day,0.0) <= -day_loss_limit:
            continue
        trade["units"]*=scale; trade["lots"]*=scale; trade["risk_budget"]*=scale
        trade["gross_pnl"]*=scale; trade["commission"]*=scale; trade["net_pnl"]*=scale
        trade["equity_before_entry"]=equity
        pending.append(trade); accepted.append(trade)
    realize_until(all_remaining=True)

    if not accepted:
        summary={"initial_capital":config.initial_capital,"final_equity":config.initial_capital,"net_profit":0.0,"total_return_pct":0.0,"trades":0,"win_rate_pct":0.0,"profit_factor":0.0,"max_drawdown_pct":0.0,"signal_threshold_pct":threshold*100,
                 "eligible_predictions":eligible_predictions,"directional_signals":directional_signals,
                 "selective_accuracy_pct":(directional_correct/directional_signals*100) if directional_signals else 0.0,
                 "signal_coverage_pct":(directional_signals/eligible_predictions*100) if eligible_predictions else 0.0}
        return pd.DataFrame(),summary
    result=pd.DataFrame(accepted).sort_values("entry_time").reset_index(drop=True)
    equity_by_exit=result.sort_values("exit_time").copy()
    equity_by_exit["equity_after"]=config.initial_capital+equity_by_exit.net_pnl.cumsum()
    final_equity=config.initial_capital+result.net_pnl.sum()
    wins=result.loc[result.net_pnl>0,"net_pnl"].sum(); losses=abs(result.loc[result.net_pnl<0,"net_pnl"].sum())
    eq=pd.Series([config.initial_capital]+equity_by_exit.equity_after.tolist())
    dd=(eq.cummax()-eq)/eq.cummax().replace(0,np.nan)
    summary={"initial_capital":config.initial_capital,"final_equity":final_equity,"net_profit":final_equity-config.initial_capital,
             "total_return_pct":(final_equity/config.initial_capital-1)*100 if config.initial_capital else 0,
             "trades":int(len(result)),"win_rate_pct":float((result.net_pnl>0).mean()*100),
             "profit_factor":float(wins/losses) if losses>0 else (math.inf if wins>0 else 0.0),
             "max_drawdown_pct":float(dd.max()*100),"average_trade_pnl":float(result.net_pnl.mean()),
             "signal_threshold_pct":threshold*100,"long_trades":int((result.direction=="LONG").sum()),"short_trades":int((result.direction=="SHORT").sum()),
             "eligible_predictions":eligible_predictions,"directional_signals":directional_signals,
             "selective_accuracy_pct":(directional_correct/directional_signals*100) if directional_signals else 0.0,
             "signal_coverage_pct":(directional_signals/eligible_predictions*100) if eligible_predictions else 0.0}
    return result,summary
