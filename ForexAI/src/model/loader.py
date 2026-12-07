from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from src.config import ARTIFACT_DIR, SUPPORTED_PAIRS, DEFAULT_SEQUENCE_LENGTH, DEFAULT_FEATURES
from .architecture import CNNBiGRUAttention

class ModelBundle:
    def __init__(self, model=None, config=None, feature_schema=None, scaler=None, metadata=None, thresholds=None, calibration=None, available=False, error=None):
        self.model=model; self.config=config or {}; self.feature_schema=feature_schema or {}; self.scaler=scaler
        self.metadata=metadata or {}; self.thresholds=thresholds or {}; self.calibration=calibration or {}
        self.available=available; self.error=error
        self.pairs=self.metadata.get("pairs", SUPPORTED_PAIRS)
        self.feature_names=self.feature_schema.get("features", DEFAULT_FEATURES)
        self.sequence_length=int(self.config.get("sequence_length", DEFAULT_SEQUENCE_LENGTH))

    @classmethod
    def load_default(cls, artifact_dir: Path=ARTIFACT_DIR):
        try:
            required=["model_state.pt","model_config.json","feature_schema.json","scaler.npz","model_metadata.json"]
            missing=[name for name in required if not (artifact_dir/name).exists()]
            if missing:
                return cls(error="Missing model artifacts: " + ", ".join(missing))
            config=json.loads((artifact_dir/"model_config.json").read_text())
            schema=json.loads((artifact_dir/"feature_schema.json").read_text())
            metadata=json.loads((artifact_dir/"model_metadata.json").read_text())
            thresholds=json.loads((artifact_dir/"thresholds.json").read_text()) if (artifact_dir/"thresholds.json").exists() else {}
            calibration=json.loads((artifact_dir/"calibration.json").read_text()) if (artifact_dir/"calibration.json").exists() else {}
            features=schema.get("features",[])
            if schema.get("timeframe", "H1") != "H1":
                raise ValueError("This deployment supports H1 artifacts only.")
            if metadata.get("class_order", ["LONG","NEUTRAL","SHORT"]) != ["LONG","NEUTRAL","SHORT"]:
                raise ValueError("Model class order must be [LONG, NEUTRAL, SHORT].")
            if config.get("architecture", "CNNBiGRUAttention") != "CNNBiGRUAttention":
                raise ValueError("Unsupported architecture identifier. Update the loader for the exported model architecture.")
            if not features or len(features)!=int(config.get("feature_dim",-1)):
                raise ValueError("Feature schema length does not match model_config.feature_dim.")
            if len(metadata.get("pairs",SUPPORTED_PAIRS))!=int(config.get("num_pairs",-1)):
                raise ValueError("Model pair count does not match model_config.num_pairs.")
            model=CNNBiGRUAttention(config)
            state=torch.load(artifact_dir/"model_state.pt",map_location="cpu",weights_only=True)
            model.load_state_dict(state,strict=True); model.eval()
            scaler=np.load(artifact_dir/"scaler.npz")
            if "mean" not in scaler or "scale" not in scaler:
                raise ValueError("scaler.npz must contain arrays named 'mean' and 'scale'.")
            if len(scaler["mean"])!=len(features) or len(scaler["scale"])!=len(features):
                raise ValueError("Scaler dimensions do not match the feature schema.")
            return cls(model,config,schema,scaler,metadata,thresholds,calibration,True,None)
        except Exception as exc:
            return cls(error=f"Model artifact loading failed: {exc}")

    def transform(self, x):
        arr=np.asarray(x,dtype=np.float32)
        mean=np.asarray(self.scaler["mean"],dtype=np.float32)
        scale=np.asarray(self.scaler["scale"],dtype=np.float32)
        # Missing values are imputed to the training mean, therefore standardized to zero.
        arr=np.where(np.isfinite(arr),arr,mean.reshape(1,1,1,-1))
        scale=np.where(scale==0,1.0,scale)
        return (arr-mean.reshape(1,1,1,-1))/scale.reshape(1,1,1,-1)

    @torch.inference_mode()
    def predict_batch(self, x):
        if not self.available:
            raise RuntimeError(self.error or "Model is not available.")
        arr=self.transform(x)
        tensor=torch.from_numpy(arr)
        logits=self.model(tensor)
        probs=torch.softmax(logits,dim=-1).cpu().numpy()
        temp=float(self.calibration.get("temperature",1.0))
        if temp>0 and temp!=1.0:
            logits2=torch.from_numpy(np.log(np.clip(probs,1e-8,1.0))/temp)
            probs=torch.softmax(logits2,dim=-1).numpy()
        return probs

    def predict_latest(self, x):
        return self.predict_batch(np.asarray(x,dtype=np.float32)[None,...])[0]
