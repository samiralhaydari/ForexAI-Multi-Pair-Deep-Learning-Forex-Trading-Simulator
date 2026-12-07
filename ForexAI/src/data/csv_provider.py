from __future__ import annotations
import io
import pandas as pd
from .validator import validate_ohlcv, normalize_pair

ALIASES = {
    "time":"timestamp", "datetime":"timestamp", "date":"timestamp", "gmt time":"timestamp",
    "vol":"tick_volume", "volume":"tick_volume", "tickvol":"tick_volume",
    "o":"open", "h":"high", "l":"low", "c":"close",
}

class CSVProvider:
    def load_bytes(self, content: bytes, filename: str, default_pair: str | None = None):
        df = pd.read_csv(io.BytesIO(content))
        df.columns = [str(c).strip().lower() for c in df.columns]
        df = df.rename(columns={c: ALIASES.get(c, c) for c in df.columns})
        if "pair" not in df.columns:
            if default_pair:
                df["pair"] = normalize_pair(default_pair)
            else:
                stem = filename.rsplit(".", 1)[0].upper().replace("_", "").replace("-", "")
                found = None
                for candidate in ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"]:
                    if candidate in stem:
                        found = candidate[:3] + "/" + candidate[3:]
                        break
                if not found:
                    raise ValueError("CSV has no 'pair' column and its filename does not identify a supported pair. Select a default pair in the upload form.")
                df["pair"] = found
        clean, report = validate_ohlcv(df, source=f"CSV: {filename}")
        return clean, report
