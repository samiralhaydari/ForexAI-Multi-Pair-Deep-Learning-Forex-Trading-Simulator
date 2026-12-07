from __future__ import annotations
import numpy as np
import pandas as pd

def _rsi(close, period=14):
    delta=close.diff(); gain=delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean(); loss=(-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs=gain/loss.replace(0, np.nan)
    result=100-(100/(1+rs))
    result=result.where(loss!=0,100.0)
    result=result.where(~((gain==0)&(loss==0)),50.0)
    return result

def _atr(df, period=14):
    prev=df.close.shift(1)
    tr=pd.concat([(df.high-df.low),(df.high-prev).abs(),(df.low-prev).abs()],axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()

def _adx(df, period=14):
    up=df.high.diff(); down=-df.low.diff()
    plus=pd.Series(np.where((up>down)&(up>0),up,0.0),index=df.index)
    minus=pd.Series(np.where((down>up)&(down>0),down,0.0),index=df.index)
    atr=_atr(df,period).replace(0,np.nan)
    pdi=100*plus.ewm(alpha=1/period,adjust=False).mean()/atr
    mdi=100*minus.ewm(alpha=1/period,adjust=False).mean()/atr
    dx=100*(pdi-mdi).abs()/(pdi+mdi).replace(0,np.nan)
    return dx.ewm(alpha=1/period,adjust=False).mean()

def calculate_pair_features(df: pd.DataFrame) -> pd.DataFrame:
    x=df.copy().sort_values("timestamp").reset_index(drop=True)
    close=x.close.astype(float); high=x.high.astype(float); low=x.low.astype(float); open_=x.open.astype(float)
    out=pd.DataFrame(index=pd.DatetimeIndex(pd.to_datetime(x.timestamp,utc=True),name="timestamp"))
    for n in [1,3,6,12]: out[f"ret_{n}"]=close.pct_change(n)
    rng=(high-low).replace(0,np.nan)
    out["body_pct"]=(close-open_)/open_.replace(0,np.nan)
    out["upper_wick_pct"]=(high-pd.concat([open_,close],axis=1).max(axis=1))/open_.replace(0,np.nan)
    out["lower_wick_pct"]=(pd.concat([open_,close],axis=1).min(axis=1)-low)/open_.replace(0,np.nan)
    for n in [10,20,50,100,200]:
        ema=close.ewm(span=n,adjust=False).mean()
        out[f"ema_{n}_dist"]=(close-ema)/ema.replace(0,np.nan)
    out["rsi_14"]=_rsi(close,14)/100.0
    ema12=close.ewm(span=12,adjust=False).mean(); ema26=close.ewm(span=26,adjust=False).mean()
    macd=ema12-ema26; signal=macd.ewm(span=9,adjust=False).mean()
    atr=_atr(x,14)
    out["macd_norm"]=macd/atr.replace(0,np.nan)
    out["macd_signal_norm"]=signal/atr.replace(0,np.nan)
    out["macd_hist_norm"]=(macd-signal)/atr.replace(0,np.nan)
    lowest=low.rolling(14).min(); highest=high.rolling(14).max()
    stoch=100*(close-lowest)/(highest-lowest).replace(0,np.nan)
    out["stoch_k"]=stoch/100.0; out["stoch_d"]=stoch.rolling(3).mean()/100.0
    out["atr_pct"]=atr/close.replace(0,np.nan)
    mid=close.rolling(20).mean(); std=close.rolling(20).std()
    out["bb_width"]=(4*std)/mid.replace(0,np.nan)
    out["adx_14"]=_adx(x,14)/100.0
    typical=(high+low+close)/3; mean=typical.rolling(20).mean(); mad=typical.rolling(20).apply(lambda a: np.mean(np.abs(a-np.mean(a))),raw=True)
    out["cci_20"]=(typical-mean)/(0.015*mad.replace(0,np.nan))
    if "tick_volume" in x and x.tick_volume.notna().any():
        vol=pd.to_numeric(x.tick_volume,errors="coerce")
        vol_mean=vol.rolling(24,min_periods=8).mean(); vol_std=vol.rolling(24,min_periods=8).std()
        out["volume_zscore"]=(vol-vol_mean)/vol_std.replace(0,np.nan)
        out["rel_volume_24"]=vol/vol_mean.replace(0,np.nan)
        out["volume_available"]=(vol.notna()).astype(float).values
    else:
        out["volume_zscore"]=np.nan; out["rel_volume_24"]=np.nan; out["volume_available"]=0.0
    hours=out.index.hour; weekdays=out.index.dayofweek
    out["hour_sin"]=np.sin(2*np.pi*hours/24); out["hour_cos"]=np.cos(2*np.pi*hours/24)
    out["weekday_sin"]=np.sin(2*np.pi*weekdays/7); out["weekday_cos"]=np.cos(2*np.pi*weekdays/7)
    out["atr"]=atr.values
    return out.replace([np.inf,-np.inf],np.nan)

def build_feature_frames(data_by_pair: dict[str,pd.DataFrame], feature_names: list[str]):
    if not data_by_pair:
        raise ValueError("No market data is loaded.")
    base={pair:calculate_pair_features(df) for pair,df in data_by_pair.items()}
    returns=pd.concat({p:f["ret_1"] for p,f in base.items()},axis=1).sort_index()
    basket=returns.mean(axis=1)
    basket6=pd.concat({p:f["ret_6"] for p,f in base.items()},axis=1).mean(axis=1)
    basket_vol=basket.rolling(24,min_periods=12).std()
    result={}
    for pair, frame in base.items():
        frame["cross_mean_ret_1"]=basket.reindex(frame.index)
        frame["cross_mean_ret_6"]=basket6.reindex(frame.index)
        frame["cross_volatility_24"]=basket_vol.reindex(frame.index)
        pair_ret=returns[pair].reindex(frame.index)
        frame["corr_to_basket_24"]=pair_ret.rolling(24,min_periods=12).corr(basket.reindex(frame.index))
        missing=[f for f in feature_names if f not in frame.columns]
        if missing:
            raise ValueError(f"Feature implementation is missing required columns: {missing}")
        result[pair]=frame
    return result
