from __future__ import annotations
import streamlit as st
import pandas as pd
import plotly.express as px
from src.utils.session import initialize_session
from src.model.runtime import get_model_bundle
from src.config import APP_NAME, SUPPORTED_PAIRS

st.set_page_config(page_title=APP_NAME, page_icon="📈", layout="wide", initial_sidebar_state="expanded")
initialize_session()

st.sidebar.title("FOREXAI")
st.sidebar.caption("INTELLIGENT FOREX TRADING SIMULATOR")
st.sidebar.markdown("---")
st.sidebar.markdown("**Workspace**")
st.sidebar.markdown("Use the pages in the left navigation to import data, scan markets and run backtests.")
st.sidebar.markdown("---")
st.sidebar.caption("H1 · Multi-pair · CPU inference")

st.title("ForexAI Trading Overview")
st.caption("A standalone research and simulation environment. No live orders are sent by this application.")

bundle = get_model_bundle()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Loaded currency pairs", len(st.session_state.data_by_pair))
col2.metric("Available model", "YES" if bundle.available else "NO")
col3.metric("Data source", st.session_state.get("data_source", "Not selected"))
col4.metric("Saved simulated trades", len(st.session_state.trade_history))

if not bundle.available:
    st.warning("No compatible trained model is installed. Add the Colab-exported files to `artifacts/` before using AI predictions or model-driven backtesting.")
else:
    st.success(f"Model loaded: {bundle.metadata.get('model_version', 'version not specified')}")

left, right = st.columns([1.4, 1])
with left:
    st.subheader("Market data status")
    if st.session_state.data_by_pair:
        summary=[]
        for pair, df in sorted(st.session_state.data_by_pair.items()):
            summary.append({"Pair":pair,"Candles":len(df),"Start":df.timestamp.min(),"End":df.timestamp.max()})
        st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)
    else:
        st.info("No market data loaded. Open **Data Center** to upload CSV files or retrieve historical candles.")
with right:
    st.subheader("Supported instruments")
    st.write(" · ".join(SUPPORTED_PAIRS))
    st.subheader("Safety mode")
    st.info("Historical simulation only. MT5/live execution is intentionally not included in this MVP.")

st.subheader("Quick navigation")
c1,c2,c3=st.columns(3)
with c1:
    st.markdown("**01 · Data Center**")
    st.write("Upload CSVs or retrieve historical H1 candles.")
with c2:
    st.markdown("**02 · AI Market Scanner**")
    st.write("Generate predictions using the installed model.")
with c3:
    st.markdown("**03 · Backtesting**")
    st.write("Evaluate predictions with spread, slippage and commissions.")
