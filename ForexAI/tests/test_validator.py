import pandas as pd
from src.data.validator import validate_ohlcv

def test_validator_deduplicates_and_normalizes():
    df=pd.DataFrame({"timestamp":["2025-01-01 00:00","2025-01-01 00:00"],"pair":["EURUSD","EUR/USD"],"open":[1.1,1.1],"high":[1.2,1.2],"low":[1.0,1.0],"close":[1.15,1.16]})
    clean,report=validate_ohlcv(df)
    assert len(clean)==1
    assert clean.iloc[0].pair=="EUR/USD"
    assert report["duplicate_rows_removed"]==1
