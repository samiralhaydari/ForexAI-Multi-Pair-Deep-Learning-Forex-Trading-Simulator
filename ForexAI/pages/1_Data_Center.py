from __future__ import annotations
import streamlit as st
import pandas as pd
from datetime import date, timedelta
from src.config import SUPPORTED_PAIRS
from src.data.csv_provider import CSVProvider
from src.data.oanda_provider import OANDAProvider
from src.data.alpha_vantage_provider import AlphaVantageProvider
from src.data.processor import combine_frames
from src.utils.secrets import get_secret
from src.utils.session import initialize_session

st.set_page_config(page_title="Data Center | ForexAI", layout="wide")
initialize_session()
st.title("Data Center")
st.caption("Import historical H1 Forex candles through CSV upload or a configured market-data API.")

csv_tab, api_tab = st.tabs(["CSV Upload", "Automatic Retrieval"])
with csv_tab:
    st.subheader("Upload historical data")
    st.write("Upload one or more CSV files. Each file should contain timestamp, open, high, low and close. A pair column is preferred; otherwise identify the pair using the filename or selector.")
    uploads=st.file_uploader("Choose CSV files", type=["csv"], accept_multiple_files=True)
    if uploads:
        loaded=[]; reports=[]
        for i, file in enumerate(uploads):
            default=next((p for p in SUPPORTED_PAIRS if p.replace("/","") in file.name.upper().replace("_","").replace("-","")), SUPPORTED_PAIRS[0])
            pair=st.selectbox(f"Default pair for {file.name} (used only if no pair column exists)",SUPPORTED_PAIRS,index=SUPPORTED_PAIRS.index(default),key=f"pair_{i}")
            try:
                df,report=CSVProvider().load_bytes(file.getvalue(),file.name,pair)
                loaded.append(df); reports.append(report)
                st.caption(f"{file.name}: {len(df):,} valid rows")
            except Exception as exc:
                st.error(f"{file.name}: {exc}")
        if loaded and st.button("Validate and load uploaded data", type="primary"):
            try:
                by_pair,report=combine_frames(loaded,"CSV upload")
                st.session_state.data_by_pair=by_pair
                st.session_state.data_source="CSV upload"
                st.session_state.last_data_quality=report
                st.success(f"Loaded {report['valid_rows']:,} rows across {len(by_pair)} pair(s).")
                st.rerun()
            except Exception as exc: st.error(str(exc))

with api_tab:
    st.subheader("Retrieve historical H1 candles")
    provider_name=st.radio("Data provider",["OANDA","Alpha Vantage"],horizontal=True)
    pairs=st.multiselect("Currency pairs",SUPPORTED_PAIRS,default=["EUR/USD"])
    c1,c2=st.columns(2)
    with c1: start=st.date_input("Start date",value=date.today()-timedelta(days=365))
    with c2: end=st.date_input("End date",value=date.today()-timedelta(days=1))
    if provider_name=="OANDA":
        env=st.selectbox("OANDA environment",["practice","live"],index=0)
        st.caption("Requires an eligible OANDA v20 account and API token. The practice environment is selected by default.")
        token=get_secret("OANDA_API_TOKEN","")
    else:
        env="practice"; token=get_secret("ALPHA_VANTAGE_API_KEY","")
        st.caption("Alpha Vantage FX_INTRADAY 60-minute access may require a premium entitlement. This endpoint does not provide tick volume.")
    if st.button("Retrieve historical data",type="primary",disabled=(not pairs or start>=end)):
        try:
            provider=OANDAProvider(token,env) if provider_name=="OANDA" else AlphaVantageProvider(token)
            frames=[]; progress=st.progress(0)
            for i,pair in enumerate(pairs):
                with st.spinner(f"Retrieving {pair}..."):
                    frames.append(provider.fetch(pair,pd.Timestamp(start,tz="UTC"),pd.Timestamp(end,tz="UTC")+pd.Timedelta(days=1)-pd.Timedelta(seconds=1)))
                progress.progress((i+1)/len(pairs))
            by_pair,report=combine_frames(frames,provider_name)
            st.session_state.data_by_pair=by_pair; st.session_state.data_source=provider_name
            st.session_state.last_data_quality=report
            st.success(f"Retrieved {report['valid_rows']:,} valid candles across {len(by_pair)} pair(s).")
            st.rerun()
        except Exception as exc: st.error(f"Data retrieval failed: {exc}")

st.divider()
st.subheader("Loaded dataset")
if st.session_state.data_by_pair:
    report=st.session_state.last_data_quality
    a,b,c,d=st.columns(4); a.metric("Currency pairs",len(st.session_state.data_by_pair)); b.metric("Valid candles",sum(len(x) for x in st.session_state.data_by_pair.values())); c.metric("Missing volume rows",report.get("missing_tick_volume_rows","—")); d.metric("Timestamp gaps",report.get("timestamp_gaps_over_1h_including_market_closures","—"))
    st.caption("Timestamp gaps include normal Forex market closures (such as weekends); inspect the underlying dates before treating them as missing-data faults.")
    for pair,df in sorted(st.session_state.data_by_pair.items()):
        with st.expander(f"{pair} · {len(df):,} candles"):
            st.dataframe(df.tail(20),use_container_width=True,hide_index=True)
    if st.button("Clear session data"):
        st.session_state.data_by_pair={}; st.session_state.data_source="Not selected"; st.session_state.last_data_quality={}; st.rerun()
else: st.info("No data loaded yet.")
