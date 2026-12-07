from __future__ import annotations
import requests
import pandas as pd
from .base import DataProvider
from .validator import validate_ohlcv

class AlphaVantageProvider(DataProvider):
    URL = "https://www.alphavantage.co/query"
    def __init__(self, api_key: str, timeout: int = 40):
        if not api_key:
            raise ValueError("Alpha Vantage API key is missing.")
        self.api_key=api_key
        self.timeout=timeout

    def fetch(self, pair: str, start, end) -> pd.DataFrame:
        base, quote = pair.split("/")
        params={"function":"FX_INTRADAY", "from_symbol":base, "to_symbol":quote, "interval":"60min", "outputsize":"full", "apikey":self.api_key}
        response=requests.get(self.URL, params=params, timeout=self.timeout)
        response.raise_for_status()
        payload=response.json()
        if "Error Message" in payload:
            raise RuntimeError(payload["Error Message"])
        if "Note" in payload or "Information" in payload:
            raise RuntimeError("Alpha Vantage rate limit or entitlement notice: " + str(payload.get("Note") or payload.get("Information")))
        key=next((k for k in payload if "Time Series FX" in k), None)
        if not key:
            raise RuntimeError("Alpha Vantage response did not contain an FX 60-minute time series. Check API entitlement and request limits.")
        start_ts=pd.Timestamp(start)
        if start_ts.tzinfo is None: start_ts=start_ts.tz_localize("UTC")
        else: start_ts=start_ts.tz_convert("UTC")
        end_ts=pd.Timestamp(end)
        if end_ts.tzinfo is None: end_ts=end_ts.tz_localize("UTC")
        else: end_ts=end_ts.tz_convert("UTC")
        meta=payload.get("Meta Data", {})
        timezone_name=next((v for k,v in meta.items() if "time zone" in str(k).lower()), "UTC")
        rows=[]
        for timestamp, values in payload[key].items():
            raw_ts=pd.to_datetime(timestamp, errors="coerce")
            if pd.isna(raw_ts):
                continue
            if raw_ts.tzinfo is None:
                try: ts=raw_ts.tz_localize(timezone_name).tz_convert("UTC")
                except Exception: ts=raw_ts.tz_localize("UTC")
            else:
                ts=raw_ts.tz_convert("UTC")
            if pd.isna(ts) or ts < start_ts or ts > end_ts:
                continue
            rows.append({"timestamp":ts,"pair":pair,"open":values.get("1. open"),"high":values.get("2. high"),"low":values.get("3. low"),"close":values.get("4. close"),"tick_volume":None,"complete":True})
        if not rows:
            raise ValueError(f"Alpha Vantage returned no H1 candles for {pair} in the selected date range.")
        clean,_=validate_ohlcv(pd.DataFrame(rows), source="Alpha Vantage")
        return clean
