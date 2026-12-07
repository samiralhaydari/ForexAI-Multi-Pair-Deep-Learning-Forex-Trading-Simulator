import streamlit as st
from .loader import ModelBundle

@st.cache_resource(show_spinner="Loading the pre-trained Forex model...")
def get_model_bundle():
    """Cache one CPU model bundle per Streamlit process."""
    return ModelBundle.load_default()
