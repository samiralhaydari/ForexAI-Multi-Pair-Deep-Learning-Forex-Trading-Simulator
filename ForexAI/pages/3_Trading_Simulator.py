from __future__ import annotations
import streamlit as st
import pandas as pd
from src.utils.session import initialize_session

st.set_page_config(page_title="Trading Simulator | ForexAI",layout="wide")
initialize_session(); st.title("Trading Simulator"); st.caption("Session-only paper simulation. This page does not transmit orders to a broker.")
left,right=st.columns([1,1.4])
with left:
    st.subheader("Simulation settings")
    capital=st.number_input("Initial capital (USD)",min_value=100.0,value=10000.0,step=500.0)
    risk=st.slider("Risk per trade (%)",0.25,3.0,1.0,0.25)
    threshold=st.slider("Signal confidence threshold (%)",50,99,85)
    max_positions=st.number_input("Maximum concurrent positions",1,7,3)
    st.session_state.simulator_config={"capital":capital,"risk_pct":risk,"threshold":threshold,"max_positions":max_positions}
    st.info("To generate a model-driven simulation, install the trained model and run a historical backtest. Backtest trades can be reviewed in Trade Journal.")
with right:
    st.subheader("Paper portfolio")
    trades=pd.DataFrame(st.session_state.trade_history)
    if trades.empty:
        st.metric("Balance",f"${capital:,.2f}"); st.metric("Recorded trades",0); st.info("No completed simulated trades in this session.")
    else:
        pnl=float(trades.net_pnl.sum()); st.metric("Net simulated P&L",f"${pnl:,.2f}",delta=f"{pnl/capital:.2%}")
        st.metric("Completed trades",len(trades))
        st.dataframe(trades.tail(20),use_container_width=True,hide_index=True)
