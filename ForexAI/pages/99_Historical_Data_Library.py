from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import SUPPORTED_PAIRS
from src.utils.session import initialize_session
from src.historical_data import (
    load_release_dataset,
    build_supported_pair_frames,
)

initialize_session()

st.title("Historical H1 Data Library")
st.caption(
    "Load the published Dukascopy H1 BID/ASK dataset and its "
    "time-aligned BNM reference features from the GitHub Release."
)

st.info(
    "This page loads historical data into the current Streamlit session. "
    "It does not install trained model weights or guarantee that the "
    "dataset matches the model's seven-pair training contract."
)

if st.button("Download / refresh historical dataset", type="primary"):
    try:
        with st.spinner("Downloading and validating the GitHub Release dataset..."):
            st.cache_data.clear()
            dataset = load_release_dataset()
            st.session_state["forexai_release_dataset"] = dataset
        st.success("Historical dataset downloaded and validated.")
    except Exception as exc:
        st.error(f"Dataset loading failed: {exc}")

dataset = st.session_state.get("forexai_release_dataset")

if dataset is None:
    st.warning(
        "The historical dataset has not been loaded in this session. "
        "Click the button above to retrieve it."
    )
    st.stop()

st.subheader("Dataset overview")

c1, c2, c3 = st.columns(3)
c1.metric("H1 observations", f"{len(dataset):,}")
c2.metric("Market pair labels", f"{dataset['pair'].nunique():,}")
c3.metric(
    "CNH proxy observations",
    f"{int(dataset['is_cnh_proxy'].sum()):,}"
)

coverage = (
    dataset.groupby("pair")
    .agg(
        Candles=("timestamp", "count"),
        First=("timestamp", "min"),
        Last=("timestamp", "max"),
        CNH_Proxy=("is_cnh_proxy", "max"),
        BNM_Observations=("bnm_middle", "count")
        if "bnm_middle" in dataset.columns
        else ("timestamp", "count"),
    )
    .reset_index()
)

st.dataframe(coverage, use_container_width=True, hide_index=True)

st.subheader("Application model compatibility")

configured_pairs = list(SUPPORTED_PAIRS)
frames, unmatched = build_supported_pair_frames(
    dataset,
    configured_pairs,
)

matched_names = list(frames.keys())

c1, c2 = st.columns(2)
c1.metric("Configured model pairs", len(configured_pairs))
c2.metric("Exact pair matches", len(matched_names))

st.write("Configured pairs:", ", ".join(map(str, configured_pairs)))
st.write("Matched pairs:", ", ".join(map(str, matched_names)) or "None")

if unmatched:
    st.caption(
        "Dataset pairs not in the current app configuration: "
        + ", ".join(unmatched)
    )

if len(matched_names) != len(configured_pairs):
    st.warning(
        "The dataset does not currently contain every configured model pair "
        "in the exact orientation. The model README requires all seven "
        "configured pairs aligned at each timestamp. You can inspect the "
        "available data, but do not treat this as a complete model-ready "
        "dataset."
    )

if st.button(
    "Load matching pairs into this session",
    disabled=(len(matched_names) == 0),
):
    st.session_state["data_by_pair"] = frames
    st.session_state["data_source"] = (
        "GitHub Release: Dukascopy H1 + BNM daily features"
    )
    st.success(
        f"Loaded {len(frames)} matching pair(s) into the current session."
    )
    if len(matched_names) != len(configured_pairs):
        st.warning(
            "Only matching pairs were loaded. Universal-model scanning "
            "may remain unavailable until all configured pairs and "
            "the model's training feature contract are satisfied."
        )

if st.session_state.get("data_by_pair"):
    st.subheader("Currently loaded session data")
    session_summary = []
    for pair, frame in sorted(st.session_state.data_by_pair.items()):
        session_summary.append({
            "Pair": pair,
            "Candles": len(frame),
            "First": frame["timestamp"].min(),
            "Last": frame["timestamp"].max(),
        })
    st.dataframe(
        pd.DataFrame(session_summary),
        use_container_width=True,
        hide_index=True,
    )

st.caption(
    "Price convention: BID OHLC is used for the app's canonical OHLC "
    "features; ASK OHLC and spread are retained as additional columns. "
    "CNY-labelled Dukascopy proxy rows are relabelled CNH and are not "
    "joined to onshore CNY BNM reference rates."
)
