from __future__ import annotations

from io import BytesIO
from zipfile import ZipFile

import pandas as pd
import requests
import streamlit as st


# Public GitHub Release asset. The tag and asset filename must match
# the release you create in GitHub.
DATASET_URL = (
    "https://github.com/samiralhaydari/"
    "ForexAI-Multi-Pair-Deep-Learning-Forex-Trading-Simulator/"
    "releases/download/forexai-h1-v1/"
    "ForexAI_H1_Dukascopy_BNM.zip"
)

COMBINED_CSV = "COMBINED_H1/FOREXAI_H1_DUKASCOPY_BNM.csv"

# The source CSV labels these rows as CNY pairs, but their underlying
# Dukascopy instruments are CNH. Keep the distinction explicit.
CNH_PROXY_MAP = {
    "CNY/JPY": "CNH/JPY",
    "CNY/SGD": "CNH/SGD",
    "CNY/THB": "CNH/THB",
    "CNY/USD": "CNH/USD",
}

USE_COLUMNS = {
    "Date", "Pair", "BID_Open", "BID_High", "BID_Low", "BID_Close",
    "BID_Volume", "ASK_Open", "ASK_High", "ASK_Low", "ASK_Close",
    "ASK_Volume", "InstrumentUsed", "IsCNHProxy", "Spread_Open",
    "Spread_High", "Spread_Low", "Spread_Close", "BNM_Middle",
    "BNM_Buying", "BNM_Selling", "BNM_Session",
    "BNM_AvailableAtUTC", "BNM_ReferenceTimeUTC", "BNM_AgeHours",
    "BNM_MatchStatus",
}


@st.cache_data(ttl=86400, show_spinner=False)
def load_release_dataset() -> pd.DataFrame:
    """Download the public release ZIP and read the combined H1 CSV."""
    response = requests.get(DATASET_URL, timeout=(20, 300))
    response.raise_for_status()

    with ZipFile(BytesIO(response.content)) as archive:
        if COMBINED_CSV not in archive.namelist():
            raise FileNotFoundError(
                f"{COMBINED_CSV} was not found inside the release ZIP. "
                "Check the release asset and ZIP folder structure."
            )

        with archive.open(COMBINED_CSV) as csv_file:
            df = pd.read_csv(
                csv_file,
                usecols=lambda column: column in USE_COLUMNS,
                low_memory=False,
            )

    required = {
        "Date", "Pair", "BID_Open", "BID_High",
        "BID_Low", "BID_Close", "ASK_Close"
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            "The combined CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )

    df["Date"] = pd.to_datetime(df["Date"], utc=True, errors="coerce")
    df = df.dropna(subset=["Date", "Pair"]).copy()

    for column in USE_COLUMNS:
        if column in df.columns and column not in {
            "Date", "Pair", "InstrumentUsed", "IsCNHProxy",
            "BNM_Session", "BNM_MatchStatus",
            "BNM_AvailableAtUTC", "BNM_ReferenceTimeUTC"
        }:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "IsCNHProxy" in df.columns:
        df["is_cnh_proxy"] = (
            df["IsCNHProxy"].astype(str).str.strip().str.lower()
            .isin({"true", "1", "yes"})
        )
    else:
        df["is_cnh_proxy"] = False

    df["source_pair"] = df["Pair"].astype(str)
    df["pair"] = df["source_pair"]

    proxy_mask = df["is_cnh_proxy"]
    df.loc[proxy_mask, "pair"] = (
        df.loc[proxy_mask, "source_pair"].replace(CNH_PROXY_MAP)
    )

    # The Streamlit MVP's documented input contract is timestamp/open/high/
    # low/close plus pair and tick_volume. Use BID candles as the canonical
    # OHLC series; preserve ASK and spread columns for cost-aware simulation.
    df["timestamp"] = df["Date"]
    df["open"] = df["BID_Open"]
    df["high"] = df["BID_High"]
    df["low"] = df["BID_Low"]
    df["close"] = df["BID_Close"]
    df["tick_volume"] = df.get("BID_Volume", pd.Series(index=df.index, dtype=float))
    df["volume_available"] = df["tick_volume"].notna().astype("int8")
    df["spread"] = df.get("Spread_Close", pd.Series(index=df.index, dtype=float))

    # Preserve bid/ask columns in lowercase for downstream backtest adapters.
    for side in ("BID", "ASK"):
        for field in ("Open", "High", "Low", "Close", "Volume"):
            source = f"{side}_{field}"
            if source in df.columns:
                df[f"{side.lower()}_{field.lower()}"] = df[source]

    for source, target in {
        "BNM_Middle": "bnm_middle",
        "BNM_Buying": "bnm_buying",
        "BNM_Selling": "bnm_selling",
        "BNM_Session": "bnm_session",
        "BNM_AgeHours": "bnm_age_hours",
        "BNM_MatchStatus": "bnm_match_status",
        "BNM_AvailableAtUTC": "bnm_available_at_utc",
        "BNM_ReferenceTimeUTC": "bnm_reference_time_utc",
    }.items():
        if source in df.columns:
            df[target] = df[source]

    # Never attach BNM's onshore CNY reference rates to offshore CNH prices.
    bnm_columns = [
        "bnm_middle", "bnm_buying", "bnm_selling",
        "bnm_session", "bnm_age_hours",
        "bnm_match_status", "bnm_available_at_utc",
        "bnm_reference_time_utc",
    ]
    for column in bnm_columns:
        if column in df.columns:
            df.loc[proxy_mask, column] = pd.NA

    df = df.sort_values(["pair", "timestamp"]).reset_index(drop=True)
    return df


def normalize_pair_name(value: str) -> str:
    """Make EUR/USD, EUR_USD and EURUSD comparable."""
    return "".join(character for character in str(value).upper() if character.isalnum())


def build_supported_pair_frames(
    dataset: pd.DataFrame,
    supported_pairs,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """
    Return dataframes only for exact-orientation pairs configured by the app.
    Does not silently reverse a pair or treat CNH as CNY.
    """
    supported_lookup = {
        normalize_pair_name(pair): str(pair)
        for pair in supported_pairs
    }

    frames: dict[str, pd.DataFrame] = {}
    unmatched: list[str] = []

    for market_pair, group in dataset.groupby("pair", sort=True):
        normalized = normalize_pair_name(market_pair)

        if normalized not in supported_lookup:
            unmatched.append(str(market_pair))
            continue

        app_pair_name = supported_lookup[normalized]
        pair_df = group.copy()
        pair_df["pair"] = app_pair_name

        # Keep the canonical columns required by the app, together with
        # BID/ASK and BNM columns for later spread-aware use.
        frames[app_pair_name] = (
            pair_df.sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"])
            .reset_index(drop=True)
        )

    # Preserve the exact configured model-pair order. The model README
    # explicitly requires the training pair order to remain unchanged.
    ordered_frames = {
        str(pair): frames[str(pair)]
        for pair in supported_pairs
        if str(pair) in frames
    }

    return ordered_frames, unmatched
