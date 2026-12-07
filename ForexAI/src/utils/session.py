import streamlit as st

def initialize_session():
    defaults = {
        "data_by_pair": {},
        "data_source": "Not selected",
        "trade_history": [],
        "last_predictions": None,
        "last_prediction_times": None,
        "last_prediction_pairs": None,
        "last_data_quality": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
