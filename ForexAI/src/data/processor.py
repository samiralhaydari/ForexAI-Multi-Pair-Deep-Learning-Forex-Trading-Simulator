from __future__ import annotations
import pandas as pd
from .validator import validate_ohlcv

def combine_frames(frames: list[pd.DataFrame], source: str):
    if not frames:
        raise ValueError("No datasets were provided.")
    combined=pd.concat(frames, ignore_index=True)
    clean, report=validate_ohlcv(combined, source=source)
    by_pair={pair: part.sort_values("timestamp").reset_index(drop=True) for pair, part in clean.groupby("pair")}
    return by_pair, report
