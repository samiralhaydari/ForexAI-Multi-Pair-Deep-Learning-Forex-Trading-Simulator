import numpy as np
import pandas as pd

def classification_metrics(probabilities, labels):
    probs=np.asarray(probabilities); y=np.asarray(labels)
    pred=probs.argmax(axis=-1)
    return {"accuracy_pct":float((pred==y).mean()*100),"samples":int(len(y))}

def equity_curve(trades: pd.DataFrame, initial_capital: float):
    if trades.empty:
        return pd.DataFrame({"time":[],"equity":[]})
    ordered=trades.sort_values("exit_time").copy()
    ordered["equity"]=initial_capital+ordered.net_pnl.cumsum()
    return pd.DataFrame({"time":ordered.exit_time,"equity":ordered.equity})
