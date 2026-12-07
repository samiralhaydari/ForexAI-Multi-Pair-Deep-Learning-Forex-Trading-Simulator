import streamlit as st
import json
from src.model.runtime import get_model_bundle
from src.config import ARTIFACT_DIR
st.set_page_config(page_title="Model Settings | ForexAI",layout="wide")
st.title("Model & Settings"); st.caption("Inspect the deployed model contract. Training and fine-tuning are performed outside Streamlit in Google Colab.")
bundle=get_model_bundle()
if not bundle.available:
    st.error("Model unavailable"); st.write(bundle.error)
    st.markdown("Required artifacts:")
    st.code("model_state.pt\nmodel_config.json\nfeature_schema.json\nscaler.npz\nmodel_metadata.json")
else:
    st.success("Model loaded successfully on CPU.")
    a,b,c=st.columns(3); a.metric("Architecture",bundle.config.get("architecture","CNNBiGRUAttention")); b.metric("Sequence length",bundle.sequence_length); c.metric("Features",len(bundle.feature_names))
    st.json(bundle.metadata)
    with st.expander("Model configuration"): st.json(bundle.config)
    with st.expander("Feature schema"): st.write(bundle.feature_names)
    with st.expander("Signal thresholds"): st.json(bundle.thresholds)
