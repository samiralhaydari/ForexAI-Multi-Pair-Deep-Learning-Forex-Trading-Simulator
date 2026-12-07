from __future__ import annotations
import numpy as np
LABELS=["LONG","NEUTRAL","SHORT"]

def probabilities_to_signals(probabilities, threshold=0.85, neutral_margin=0.0):
    arr=np.asarray(probabilities)
    if arr.shape[-1]!=3:
        raise ValueError("Expected class probabilities ordered [LONG, NEUTRAL, SHORT].")
    signals=[]
    for row in arr.reshape(-1,3):
        cls=int(np.argmax(row)); confidence=float(row[cls])
        if cls in (0,2) and confidence>=threshold and confidence-row[1]>=neutral_margin:
            signals.append({"signal":LABELS[cls],"confidence":confidence,"p_long":float(row[0]),"p_neutral":float(row[1]),"p_short":float(row[2])})
        else:
            signals.append({"signal":"WAIT","confidence":confidence,"p_long":float(row[0]),"p_neutral":float(row[1]),"p_short":float(row[2])})
    return signals
