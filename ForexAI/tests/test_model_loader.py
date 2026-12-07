import json
import numpy as np
import torch
from src.config import DEFAULT_FEATURES, SUPPORTED_PAIRS
from src.model.architecture import CNNBiGRUAttention
from src.model.loader import ModelBundle

def test_model_bundle_load_and_predict(tmp_path):
    config={"architecture":"CNNBiGRUAttention","feature_dim":len(DEFAULT_FEATURES),"num_pairs":7,"sequence_length":16,"cnn_channels":8,"hidden_dim":16,"pair_embedding_dim":8,"attention_heads":4,"dropout":0.1,"num_classes":3}
    model=CNNBiGRUAttention(config).eval()
    torch.save(model.state_dict(),tmp_path/"model_state.pt")
    (tmp_path/"model_config.json").write_text(json.dumps(config))
    (tmp_path/"feature_schema.json").write_text(json.dumps({"timeframe":"H1","features":DEFAULT_FEATURES}))
    (tmp_path/"model_metadata.json").write_text(json.dumps({"pairs":SUPPORTED_PAIRS,"class_order":["LONG","NEUTRAL","SHORT"],"model_version":"test"}))
    np.savez(tmp_path/"scaler.npz",mean=np.zeros(len(DEFAULT_FEATURES)),scale=np.ones(len(DEFAULT_FEATURES)))
    bundle=ModelBundle.load_default(tmp_path)
    assert bundle.available, bundle.error
    probs=bundle.predict_latest(np.random.randn(7,16,len(DEFAULT_FEATURES)).astype("float32"))
    assert probs.shape==(7,3)
    assert np.allclose(probs.sum(axis=-1),1.0,atol=1e-5)
