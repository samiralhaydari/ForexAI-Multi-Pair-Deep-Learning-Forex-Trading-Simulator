from __future__ import annotations
import streamlit as st
import pandas as pd
from src.model.runtime import get_model_bundle
from src.features.indicators import build_feature_frames
from src.features.sequences import latest_sequence
from src.trading.signals import probabilities_to_signals
from src.utils.session import initialize_session

st.set_page_config(page_title="AI Market Scanner | ForexAI",layout="wide")
initialize_session(); st.title("AI Market Scanner"); st.caption("Generate predictions using the installed Colab-trained model. Only completed H1 candles are eligible.")
bundle=get_model_bundle()
if not bundle.available:
    st.error("AI model is not installed or is incompatible.")
    st.code(bundle.error or "Unknown model loading error")
    st.info("Export the trained model, scaler, feature schema and metadata from Google Colab into the artifacts/ directory. See README.md.")
    st.stop()
missing=[p for p in bundle.pairs if p not in st.session_state.data_by_pair]
if missing:
    st.warning("The universal model requires all configured pairs. Missing: " + ", ".join(missing))
    st.stop()
threshold=st.slider("Minimum class probability",50,99,int(bundle.thresholds.get("default_confidence_threshold",0.85)*100),1)/100
if st.button("Run latest market scan",type="primary"):
    try:
        model_data={p:st.session_state.data_by_pair[p] for p in bundle.pairs}
        frames=build_feature_frames(model_data,bundle.feature_names)
        seq,timestamp=latest_sequence(frames,bundle.pairs,bundle.feature_names,bundle.sequence_length)
        probs=bundle.predict_latest(seq)
        signals=probabilities_to_signals(probs,threshold)
        rows=[]
        for pair,p,s in zip(bundle.pairs,probs,signals):
            rows.append({"Pair":pair,"Signal":s["signal"],"Confidence":s["confidence"],"P(LONG)":p[0],"P(NEUTRAL)":p[1],"P(SHORT)":p[2]})
        st.session_state.last_predictions=probs; st.session_state.last_prediction_times=[timestamp]; st.session_state.last_prediction_pairs=bundle.pairs
        st.session_state.last_scan_rows=rows
        st.success(f"Inference completed using the candle timestamp {timestamp} UTC.")
    except Exception as exc: st.error(f"Inference failed: {exc}")
if st.session_state.get("last_scan_rows"):
    df=pd.DataFrame(st.session_state.last_scan_rows)
    st.dataframe(df.style.format({"Confidence":"{:.1%}","P(LONG)":"{:.1%}","P(NEUTRAL)":"{:.1%}","P(SHORT)":"{:.1%}"}),use_container_width=True,hide_index=True)
    st.caption("Probabilities are model outputs. They are not verified accuracy estimates. A threshold is a trade filter, not a guarantee.")
