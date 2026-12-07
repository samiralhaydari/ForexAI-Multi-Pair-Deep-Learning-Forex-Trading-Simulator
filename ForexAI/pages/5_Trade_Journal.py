import streamlit as st
import pandas as pd
from src.utils.session import initialize_session
st.set_page_config(page_title="Trade Journal | ForexAI",layout="wide")
initialize_session(); st.title("Trade Journal"); st.caption("Session-only record of completed historical simulations.")
trades=pd.DataFrame(st.session_state.trade_history)
if trades.empty: st.info("No trades have been recorded in this session.")
else:
    pair_options=sorted(trades.pair.dropna().unique()) if "pair" in trades else []
    selected=st.multiselect("Filter currency pairs",pair_options,default=pair_options)
    view=trades[trades.pair.isin(selected)] if selected and "pair" in trades else trades
    st.metric("Displayed trades",len(view))
    st.dataframe(view,use_container_width=True,hide_index=True)
    st.download_button("Export journal CSV",view.to_csv(index=False).encode(),"forexai_trade_journal.csv","text/csv")
