from __future__ import annotations
import requests
import pandas as pd
from datetime import datetime, timezone
from .base import DataProvider
from .validator import validate_ohlcv

class OANDAProvider(DataProvider):
    def __init__(self, token: str, environment: str = "practice", timeout: int = 30):
        if not token:
            raise ValueError("OANDA API token is missing.")
        self.token = token
        self.base_url = "https://api-fxtrade.oanda.com" if environment.lower() == "live" else "https://api-fxpractice.oanda.com"
        self.timeout = timeout

    @staticmethod
    def _iso(value):
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts.isoformat().replace("+00:00", "Z")

    def fetch(self, pair: str, start, end) -> pd.DataFrame:
        instrument = pair.replace("/", "_")
        url = f"{self.base_url}/v3/instruments/{instrument}/candles"
        headers = {"Authorization": f"Bearer {self.token}"}
        start_ts=pd.Timestamp(start)
        if start_ts.tzinfo is None: start_ts=start_ts.tz_localize("UTC")
        else: start_ts=start_ts.tz_convert("UTC")
        end_ts=pd.Timestamp(end)
        if end_ts.tzinfo is None: end_ts=end_ts.tz_localize("UTC")
        else: end_ts=end_ts.tz_convert("UTC")
        rows=[]
        # Keep each request below the provider's candle-count ceiling.
        cursor=start_ts
        while cursor < end_ts:
            chunk_end=min(cursor+pd.Timedelta(hours=4000),end_ts)
            params = {"granularity":"H1", "from":self._iso(cursor), "to":self._iso(chunk_end), "price":"BA", "smooth":"false"}
            response = requests.get(url, headers=headers, params=params, timeout=self.timeout)
            if response.status_code == 401:
                raise RuntimeError("OANDA rejected the API token. Check the token and practice/live environment.")
            if response.status_code == 403:
                raise RuntimeError("OANDA access is not permitted for this account or endpoint.")
            response.raise_for_status()
            payload = response.json()
            for candle in payload.get("candles", []):
                if not candle.get("complete", False):
                    continue
                bid, ask = candle.get("bid"), candle.get("ask")
                if not bid or not ask:
                    continue
                row={"timestamp":candle["time"], "pair":pair, "tick_volume":candle.get("volume"), "complete":True}
                for field in ["o","h","l","c"]:
                    b=float(bid[field]); a=float(ask[field])
                    name={"o":"open","h":"high","l":"low","c":"close"}[field]
                    row[name]=(a+b)/2
                    row[f"bid_{name}"]=b
                    row[f"ask_{name}"]=a
                rows.append(row)
            cursor=chunk_end
        if not rows:
            raise ValueError(f"OANDA returned no completed H1 candles for {pair} in the selected date range.")
        clean, _ = validate_ohlcv(pd.DataFrame(rows), source="OANDA")
        return clean
