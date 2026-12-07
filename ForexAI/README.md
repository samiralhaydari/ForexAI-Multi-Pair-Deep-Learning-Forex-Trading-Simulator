# ForexAI – Intelligent Forex Trading Simulator

A Streamlit MVP for multi-pair H1 Forex data ingestion, pre-trained PyTorch inference and cost-aware historical simulation.

## Locked architecture
- Data: CSV upload, OANDA v20 candles, Alpha Vantage FX 60-minute candles.
- Storage: Streamlit session state only; no account database.
- Model: shared multi-pair CNN-BiGRU-Attention, loaded from Colab-exported artifacts.
- Backtesting: next-H1-close and ATR stop-loss/take-profit exits.
- UI: dark Streamlit theme.
- Execution: simulated only. No broker orders are transmitted.

## 1. Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app can open without model weights. Data import and validation are available, but AI scanning and model-driven backtesting remain disabled until a compatible model is installed.

## 2. Configure API keys

Create `.streamlit/secrets.toml` locally (do not commit it):

```toml
OANDA_API_TOKEN = "your-token"
OANDA_ENV = "practice"
ALPHA_VANTAGE_API_KEY = "your-key"
```

OANDA uses a practice or live REST host. The MVP defaults to practice. Alpha Vantage FX_INTRADAY at 60 minutes may require a premium plan and does not provide tick volume. The model feature contract therefore includes `volume_available`; training must include the same missing-volume treatment for Alpha Vantage data to be valid.

## 3. CSV format

Required: `timestamp,open,high,low,close`. Recommended: `pair,tick_volume`. `volume` is accepted as an alias for `tick_volume`. Timestamps are normalized to UTC. A file without a `pair` column must either have a recognizable pair in its filename (e.g. `EURUSD_H1.csv`) or use the pair selector during upload.

## 4. Model artifacts from Google Colab

The Streamlit model loader expects these files in `artifacts/`:

- `model_state.pt`
- `model_config.json`
- `feature_schema.json`
- `scaler.npz` containing `mean` and `scale` arrays
- `model_metadata.json`

Optional `thresholds.json` and `calibration.json` are supported. Example JSON contracts are supplied with `.example.json` suffixes. Copy and adapt them; do not simply rename examples and assume a trained model exists.

The checkpoint must be a `state_dict` from the exact `CNNBiGRUAttention` implementation in `src/model/architecture.py`. It must use 7 pairs in the configured order, 33 features in the configured order, class order `[LONG, NEUTRAL, SHORT]`, and the matching lookback. If your Colab architecture differs, update the Streamlit architecture and contract together.

Example scaler export in Colab:

```python
import numpy as np
np.savez("scaler.npz", mean=scaler_mean, scale=scaler_scale)
```

Example model export:

```python
torch.save(model.state_dict(), "model_state.pt")
```

Or use the included helper from Colab after making the `tools/` directory available:

```python
from tools.export_model import export_artifacts
export_artifacts(
    model=model,
    model_config=model_config,
    feature_names=feature_names,
    pairs=pair_order,
    scaler_mean=scaler.mean_,
    scaler_scale=scaler.scale_,
    metadata={"model_version": "cnn-bigru-v1", "training_cutoff": "2025-12-31T23:00:00Z"},
    output_dir="/content/forexai_artifacts",
)
```

Export the JSON files using the exact feature and pair order used during training. Include the model's training cutoff in metadata. Copy the artifacts into this repository before deployment.

## 5. Important modelling contract

- All model inputs must be completed H1 candles.
- Features are calculated by `src/features/indicators.py`; keep this implementation identical to the Colab pipeline.
- The model's scaler is fitted on training data only. Missing feature values are imputed to the training mean (which standardizes to zero); training must use the same rule.
- Alpha Vantage does not return tick volume. Its rows have `volume_available=0`; only use this provider if the model was trained with this missing-volume policy. Do not fabricate tick volume.
- The universal model requires all seven configured pairs aligned at each timestamp. Missing pairs or insufficient aligned lookback blocks inference.
- Predictions at time t enter no earlier than the next candle open. The backtester applies spread, slippage and commission. When both ATR stop and target are touched in the same candle, it assumes the stop is hit first (conservative OHLC-only assumption).
- The initial ATR bracket engine uses OHLC bars, not tick-level intrabar paths. Results are simulations, not broker fills.
- Accuracy is not hardcoded. A probability threshold is not a guarantee of directional accuracy.

## 6. Deployment

1. Push source code to GitHub.
2. Add the actual model artifacts (use Git LFS or external storage for large checkpoints).
3. Create a Streamlit Community Cloud app with `app.py` as the entry point.
4. Add API keys under Streamlit app Secrets.
5. Confirm CPU memory and inference latency using the deployed artifact.

Session-only storage means uploaded datasets, trades and results are not guaranteed to persist after a session ends or an app restarts. Export results to CSV. No live MT5 integration is included in this MVP.

## 7. Testing

```bash
python -m compileall app.py pages src
pytest -q
```

## Limitations / next steps

- No authentication or persistent database.
- No live execution or MT5 bridge.
- No automatic retraining.
- Alpha Vantage FX intraday availability depends on API plan and rate limits.
- The example architecture is an implementation contract, not evidence of 85% accuracy. Train, calibrate and validate it using strict walk-forward procedures before trading decisions.
