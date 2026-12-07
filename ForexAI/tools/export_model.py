"""Export a trained CNNBiGRUAttention model and preprocessing contract from Colab.

Import this helper in the training notebook after the final model has been selected.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch


def export_artifacts(
    model,
    model_config: dict,
    feature_names: list[str],
    pairs: list[str],
    scaler_mean,
    scaler_scale,
    metadata: dict,
    output_dir="artifacts",
    thresholds=None,
    calibration=None,
):
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    if len(feature_names)!=int(model_config["feature_dim"]):
        raise ValueError("feature_names length must equal model_config.feature_dim")
    if len(pairs)!=int(model_config["num_pairs"]):
        raise ValueError("pairs length must equal model_config.num_pairs")
    mean=np.asarray(scaler_mean,dtype=np.float32).reshape(-1)
    scale=np.asarray(scaler_scale,dtype=np.float32).reshape(-1)
    if len(mean)!=len(feature_names) or len(scale)!=len(feature_names):
        raise ValueError("Scaler arrays must have one value per feature.")
    scale=np.where(scale==0,1.0,scale)
    torch.save(model.cpu().eval().state_dict(),out/"model_state.pt")
    (out/"model_config.json").write_text(json.dumps(model_config,indent=2))
    (out/"feature_schema.json").write_text(json.dumps({"timeframe":"H1","features":feature_names},indent=2))
    np.savez(out/"scaler.npz",mean=mean,scale=scale)
    meta=dict(metadata)
    meta.update({"pairs":pairs,"timeframe":"H1","sequence_length":int(model_config.get("sequence_length",128)),"class_order":["LONG","NEUTRAL","SHORT"]})
    (out/"model_metadata.json").write_text(json.dumps(meta,indent=2,default=str))
    (out/"thresholds.json").write_text(json.dumps(thresholds or {"default_confidence_threshold":0.85},indent=2))
    (out/"calibration.json").write_text(json.dumps(calibration or {"temperature":1.0},indent=2))
    return out
