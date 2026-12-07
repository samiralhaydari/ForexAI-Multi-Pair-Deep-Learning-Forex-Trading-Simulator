from __future__ import annotations
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from src.model.runtime import get_model_bundle
from src.features.indicators import build_feature_frames
from src.features.sequences import iter_sequence_batches
from src.backtesting.engine import BacktestConfig,run_backtest
from src.utils.session import initialize_session

st.set_page_config(page_title="Backtesting | ForexAI",layout="wide")
initialize_session(); st.title("Historical Backtesting"); st.caption("Model-driven walk-forward inference over loaded historical data, with next-H1-close and ATR bracket exits.")
bundle=get_model_bundle()
if not bundle.available:
    st.error("A compatible trained model is required before model-driven backtesting can run.")
    st.code(bundle.error or "Model artifacts unavailable")
    st.stop()
missing=[p for p in bundle.pairs if p not in st.session_state.data_by_pair]
if missing:
    st.warning("The universal model requires all seven configured pairs. Missing: "+", ".join(missing)); st.stop()
model_data={p:st.session_state.data_by_pair[p] for p in bundle.pairs}
all_timestamps=pd.concat([df.timestamp for df in model_data.values()],ignore_index=True)
data_min=pd.to_datetime(all_timestamps.min(),utc=True).date()
data_max=pd.to_datetime(all_timestamps.max(),utc=True).date()
cutoff_text=bundle.metadata.get("training_cutoff")
cutoff_ts=pd.to_datetime(cutoff_text,utc=True) if cutoff_text else None
if cutoff_ts is None:
    st.warning("The model metadata has no training_cutoff. Results cannot be certified as out-of-sample until this metadata is supplied.")
else:
    st.info(f"Model training cutoff: {cutoff_ts}. The strict out-of-sample option excludes prediction timestamps at or before this cutoff.")

with st.expander("Backtest configuration",expanded=True):
    d1,d2=st.columns(2)
    eval_start=d1.date_input("Evaluation start date",value=data_min,min_value=data_min,max_value=data_max)
    eval_end=d2.date_input("Evaluation end date",value=data_max,min_value=data_min,max_value=data_max)
    strict_oos=st.checkbox("Only evaluate after model training cutoff",value=bool(cutoff_ts),disabled=(cutoff_ts is None))
    c1,c2,c3=st.columns(3)
    capital=c1.number_input("Initial capital (USD)",100.0,10000000.0,10000.0,500.0)
    risk=c2.slider("Risk per trade (%)",0.25,3.0,1.0,0.25)
    threshold=c3.slider("Confidence threshold (%)",50,99,85)/100
    c4,c5,c6=st.columns(3)
    exit_mode=c4.selectbox("Exit strategy",["both","next_close","atr"],format_func=lambda x:{"both":"Compare both exit strategies","next_close":"Next H1 close","atr":"ATR stop-loss / take-profit"}[x])
    spread=c5.number_input("Full spread (pips)",0.0,20.0,1.2,0.1)
    slippage=c6.number_input("Slippage per side (pips)",0.0,10.0,0.2,0.1)
    c7,c8,c9=st.columns(3)
    stop_atr=c7.number_input("Stop distance (ATR)",0.25,10.0,1.5,0.25)
    target_atr=c8.number_input("Target distance (ATR)",0.25,20.0,2.0,0.25)
    max_hold=c9.number_input("Maximum holding bars",1,168,24)
    max_samples=st.number_input("Maximum prediction timestamps",100,10000,3000,100)
if st.button("Run historical backtest",type="primary"):
    try:
        with st.spinner("Calculating features and running CPU inference in batches..."):
            if eval_start>eval_end:
                raise ValueError("Evaluation start date must be on or before evaluation end date.")
            feature_frames=build_feature_frames(model_data,bundle.feature_names)
            prob_batches=[]; time_list=[]
            for x,times in iter_sequence_batches(feature_frames,bundle.pairs,bundle.feature_names,bundle.sequence_length,batch_size=32,max_samples=int(max_samples)):
                mask=np.array([(pd.Timestamp(t).date()>=eval_start and pd.Timestamp(t).date()<=eval_end and (not strict_oos or pd.Timestamp(t)>cutoff_ts)) for t in times],dtype=bool)
                if mask.any():
                    prob_batches.append(bundle.predict_batch(x[mask])); time_list.extend([t for t,m in zip(times,mask) if m])
            if not prob_batches: raise ValueError("No eligible prediction timestamps in the selected date range. Check the date range, training cutoff and aligned H1 data coverage.")
            probabilities=np.concatenate(prob_batches,axis=0)
            modes=["next_close","atr"] if exit_mode=="both" else [exit_mode]
            comparisons={}
            for mode in modes:
                cfg=BacktestConfig(initial_capital=capital,risk_pct=risk,confidence_threshold=threshold,exit_mode=mode,
                    spread_pips=spread,slippage_pips=slippage,stop_atr=stop_atr,target_atr=target_atr,max_holding_bars=max_hold)
                comparisons[mode]=run_backtest(model_data,probabilities,time_list,bundle.pairs,cfg,feature_frames)
            primary_mode="next_close" if "next_close" in comparisons else modes[0]
            trades,summary=comparisons[primary_mode]
            st.session_state.backtest_comparisons={k:v[1] for k,v in comparisons.items()}
            st.session_state.backtest_trades=trades
            st.session_state.backtest_summary=summary
            st.session_state.trade_history=trades.to_dict("records") if not trades.empty else []
            st.session_state.backtest_predictions=probabilities
            st.session_state.backtest_times=time_list
        st.success(f"Backtest completed over {len(time_list):,} prediction timestamps.")
    except Exception as exc: st.error(f"Backtest failed: {exc}")

if st.session_state.get("backtest_summary"):
    s=st.session_state.backtest_summary
    comparisons=st.session_state.get("backtest_comparisons",{})
    if len(comparisons)>1:
        st.subheader("Exit strategy comparison")
        comp_rows=[{"Strategy":k,"Trades":v["trades"],"Net profit":v["net_profit"],"Return %":v["total_return_pct"],"Win rate %":v["win_rate_pct"],"Max drawdown %":v["max_drawdown_pct"]} for k,v in comparisons.items()]
        st.dataframe(pd.DataFrame(comp_rows),use_container_width=True,hide_index=True)
        st.caption("The trade journal and detailed trade table below use the next-H1-close strategy as the primary benchmark.")
    a,b,c,d=st.columns(4); a.metric("Net profit",f"${s['net_profit']:,.2f}"); b.metric("Return",f"{s['total_return_pct']:.2f}%"); c.metric("Win rate",f"{s['win_rate_pct']:.1f}%"); d.metric("Trades",s["trades"])
    e,f,g=st.columns(3); e.metric("Profit factor",f"{s['profit_factor']:.2f}" if np.isfinite(s['profit_factor']) else "∞"); f.metric("Max drawdown",f"{s['max_drawdown_pct']:.2f}%"); g.metric("Final equity",f"${s['final_equity']:,.2f}")
    h,i=st.columns(2); h.metric("Selective directional accuracy",f"{s.get('selective_accuracy_pct',0):.1f}%"); i.metric("Directional signal coverage",f"{s.get('signal_coverage_pct',0):.1f}%")
    st.caption("Selective accuracy compares high-confidence LONG/SHORT calls with the next H1 close direction. It is a diagnostic metric, not necessarily the same target definition used to train the model.")
    trades=st.session_state.backtest_trades
    if not trades.empty:
        curve=trades.sort_values("exit_time").copy(); curve["equity"]=capital+curve.net_pnl.cumsum()
        st.subheader("Equity curve")
        st.plotly_chart(px.line(curve,x="exit_time",y="equity",title="Simulated portfolio equity"),use_container_width=True)
        st.subheader("Trade results")
        st.dataframe(trades,use_container_width=True,hide_index=True)
        st.download_button("Download trade history CSV",trades.to_csv(index=False).encode(),"forexai_backtest_trades.csv","text/csv")
    else: st.info("No trades passed the selected confidence, risk and data filters.")
