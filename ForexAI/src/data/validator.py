from __future__ import annotations
import pandas as pd
import numpy as np

REQUIRED = ["timestamp", "pair", "open", "high", "low", "close"]

def normalize_pair(value: str) -> str:
    text = str(value).upper().replace("_", "/").replace("-", "/").replace(" ", "")
    if "/" not in text and len(text) == 6:
        text = text[:3] + "/" + text[3:]
    return text

def validate_ohlcv(df: pd.DataFrame, source: str = "unknown"):
    if df is None or df.empty:
        raise ValueError("The selected data source returned no candles.")
    data = df.copy()
    missing = [c for c in REQUIRED if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    for col in ["open", "high", "low", "close"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if "tick_volume" not in data:
        data["tick_volume"] = np.nan
    data["tick_volume"] = pd.to_numeric(data["tick_volume"], errors="coerce")
    completion_flag_available = "complete" in data.columns
    if completion_flag_available:
        complete = data["complete"].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])
    else:
        # CSV files without an explicit flag are assumed complete, except a currently forming H1 candle.
        complete = pd.Series(True, index=data.index)
    data["pair"] = data["pair"].map(normalize_pair)
    data = data.dropna(subset=["timestamp", "pair", "open", "high", "low", "close"])
    complete = complete.reindex(data.index).fillna(False)
    now = pd.Timestamp.now(tz="UTC")
    complete = complete & ((data["timestamp"] + pd.Timedelta(hours=1)) <= now)
    incomplete_removed = int((~complete).sum())
    data = data.loc[complete].copy()
    if data.empty:
        raise ValueError("No valid rows remain after parsing timestamps and OHLC values.")
    invalid_price = (data[["open", "high", "low", "close"]] <= 0).any(axis=1)
    invalid_ohlc = (data["high"] < data[["open", "close", "low"]].max(axis=1)) | (data["low"] > data[["open", "close", "high"]].min(axis=1))
    invalid = invalid_price | invalid_ohlc
    rejected = int(invalid.sum())
    data = data.loc[~invalid].copy()
    duplicates = int(data.duplicated(["pair", "timestamp"]).sum())
    data = data.drop_duplicates(["pair", "timestamp"], keep="last")
    data = data.sort_values(["pair", "timestamp"]).reset_index(drop=True)
    if data.empty:
        raise ValueError("All rows failed OHLC validation.")
    gap_count=0
    for _, group in data.groupby("pair"):
        diffs=group["timestamp"].sort_values().diff()
        gap_count += int((diffs > pd.Timedelta(hours=1)).sum())
    report = {
        "source": source,
        "valid_rows": int(len(data)),
        "rejected_ohlc_rows": rejected,
        "duplicate_rows_removed": duplicates,
        "pairs": sorted(data.pair.unique().tolist()),
        "start_utc": str(data.timestamp.min()),
        "end_utc": str(data.timestamp.max()),
        "missing_tick_volume_rows": int(data.tick_volume.isna().sum()),
        "completion_flag_available": bool(completion_flag_available),
        "incomplete_rows_removed": incomplete_removed,
        "timestamp_gaps_over_1h_including_market_closures": gap_count,
    }
    return data, report
