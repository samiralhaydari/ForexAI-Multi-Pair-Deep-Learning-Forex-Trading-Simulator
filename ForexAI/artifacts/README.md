# Model artifacts

This folder is intentionally shipped without trained weights. Export the artifacts from Google Colab before enabling AI inference.

Required files:
- `model_state.pt`: PyTorch state dictionary for `src/model/architecture.py::CNNBiGRUAttention`.
- `model_config.json`: architecture dimensions.
- `feature_schema.json`: ordered feature list.
- `scaler.npz`: NumPy archive containing `mean` and `scale` arrays, one value per feature. Missing feature values are imputed to the training mean before scaling.
- `model_metadata.json`: includes `pairs` in the exact training order, training cutoff and model version.

Optional:
- `thresholds.json`: `{"default_confidence_threshold": 0.85}`
- `calibration.json`: `{"temperature": 1.0}`

The model must have been trained with the same feature order, missing-volume handling, pair order, sequence length and architecture. Do not use a checkpoint from a different architecture just because the filename matches.
