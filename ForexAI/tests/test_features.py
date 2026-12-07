import pandas as pd
import numpy as np
from src.features.indicators import calculate_pair_features, build_feature_frames
from src.config import DEFAULT_FEATURES, SUPPORTED_PAIRS

def test_feature_schema_is_generated():
    n=300; ts=pd.date_range("2025-01-01",periods=n,freq="h",tz="UTC")
    close=1.1+np.cumsum(np.random.default_rng(7).normal(0,0.0002,n))
    df=pd.DataFrame({"timestamp":ts,"open":close,"high":close+0.0003,"low":close-0.0003,"close":close,"tick_volume":1000})
    out=calculate_pair_features(df)
    non_cross=[c for c in DEFAULT_FEATURES if not c.startswith("cross_") and c != "corr_to_basket_24"]
    assert all(c in out.columns for c in non_cross)

def test_cross_pair_features_are_created():
    n=300; ts=pd.date_range("2025-01-01",periods=n,freq="h",tz="UTC"); data={}
    for i,pair in enumerate(SUPPORTED_PAIRS):
        close=1.1+i*.01+np.cumsum(np.random.default_rng(i).normal(0,0.0002,n))
        data[pair]=pd.DataFrame({"timestamp":ts,"pair":pair,"open":close,"high":close+0.0003,"low":close-0.0003,"close":close,"tick_volume":1000})
    frames=build_feature_frames(data,DEFAULT_FEATURES)
    assert all(c in frames[SUPPORTED_PAIRS[0]].columns for c in DEFAULT_FEATURES)
