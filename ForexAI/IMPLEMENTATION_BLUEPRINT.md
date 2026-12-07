# ForexAI – Implementation Blueprint

## 1. Locked decisions

| Decision | Locked value |
|---|---|
| Application | Standalone Streamlit web app |
| Training | Google Colab, separate from deployment |
| Data sources | CSV upload, OANDA v20, Alpha Vantage FX 60-minute |
| Storage | Streamlit session state only |
| Model | Shared multi-pair CNN-BiGRU-Attention |
| Instruments | EUR/USD, GBP/USD, USD/JPY, AUD/USD, USD/CAD, USD/CHF, NZD/USD |
| Timeframe | H1 |
| Inference | CPU, pre-trained artifacts only |
| Backtest exits | Next H1 close and ATR stop/target, with side-by-side comparison |
| Theme | Premium dark quantitative dashboard |
| Execution | Simulated only; no broker order placement in MVP |

## 2. Runtime architecture

1. `pages/1_Data_Center.py` accepts CSV files or calls a provider adapter.
2. Provider adapters return the canonical candle schema.
3. `src/data/validator.py` normalizes timestamps to UTC, checks OHLC, removes duplicates and excludes incomplete/current candles.
4. `src/features/indicators.py` computes the model's features; `src/features/sequences.py` constructs aligned windows.
5. `src/model/loader.py` loads the Colab-exported state dictionary, model config, feature schema and scaler once per Streamlit process.
6. `pages/2_AI_Market_Scanner.py` runs the latest completed H1 inference.
7. `pages/4_Backtesting.py` runs batched historical inference, then passes probabilities and OHLC data to `src/backtesting/engine.py`.
8. Results are kept in Streamlit session state and can be exported to CSV. They are not durable across session expiry or app restart.

## 3. Canonical data contract

Required fields:

- `timestamp`: candle opening time; normalized to UTC.
- `pair`: normalized symbol such as `EUR/USD`.
- `open`, `high`, `low`, `close`: positive numeric midpoint OHLC.

Optional fields:

- `tick_volume`: provider-defined tick count/volume; never assume it is centralized traded volume.
- `bid_open/high/low/close`, `ask_open/high/low/close`: optional quote-side OHLC.
- `spread`, `complete`.

The CSV adapter accepts `time`, `datetime`, `date`, `vol`, `volume`, `o`, `h`, `l`, and `c` aliases. If a CSV lacks a pair column, the filename should identify the pair (e.g. `EURUSD_H1.csv`) or the uploader's pair selector supplies it.

### Provider notes

- OANDA: uses the v20 instruments candles endpoint with H1 granularity and bid/ask pricing. The adapter computes midpoint OHLC and retains bid/ask OHLC and candle volume. Long date ranges are split into requests below the candle limit. Requires a valid token and eligible account; practice/live host is configurable.
- Alpha Vantage: uses `FX_INTRADAY`, `interval=60min`, `outputsize=full`. Availability may require a paid entitlement and is subject to rate limits. Its FX intraday endpoint does not supply tick volume. The adapter reads the provider timezone from metadata where available and converts timestamps to UTC.
- CSV: timestamps without timezone are interpreted as UTC. Include `complete` where possible. A currently forming H1 candle is excluded based on its timestamp and UTC clock.

## 4. Model input contract

The example feature schema contains 33 features:

1. `ret_1`, `ret_3`, `ret_6`, `ret_12`
2. `body_pct`, `upper_wick_pct`, `lower_wick_pct`
3. `ema_10_dist`, `ema_20_dist`, `ema_50_dist`, `ema_100_dist`, `ema_200_dist`
4. `rsi_14`, `macd_norm`, `macd_signal_norm`, `macd_hist_norm`
5. `stoch_k`, `stoch_d`, `atr_pct`, `bb_width`, `adx_14`, `cci_20`
6. `volume_zscore`, `rel_volume_24`, `volume_available`
7. `hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`
8. `cross_mean_ret_1`, `cross_mean_ret_6`, `cross_volatility_24`, `corr_to_basket_24`

The tensor shape is `[batch, 7 pairs, 128 H1 candles, 33 features]` for the supplied example contract. The model's actual config and feature schema are authoritative; update them together if training uses different dimensions.

`volume_available` is 1 where tick volume exists and 0 where it does not. Missing volume-derived feature values are imputed to the training mean by the inference scaler, which standardizes them to zero. The Colab training pipeline MUST use the same imputation and availability-flag policy, including examples without volume, before Alpha Vantage data can be used with that model. Do not invent or backfill fake volume values.

The universal model expects all seven configured pairs at aligned timestamps. The application blocks inference when a required pair or the 128-candle lookback is missing. Extra uploaded pairs are excluded from the model's cross-pair feature basket.

## 5. Artifact contract

Required `artifacts/` files:

- `model_state.pt`: state dictionary from `CNNBiGRUAttention` in `src/model/architecture.py`.
- `model_config.json`: layer dimensions, `feature_dim`, `num_pairs`, `sequence_length` and architecture identifier.
- `feature_schema.json`: ordered feature list and timeframe.
- `scaler.npz`: arrays named `mean` and `scale`, one value per feature.
- `model_metadata.json`: pair order, model version, training period/cutoff, class order and validation metadata.

Optional files:

- `thresholds.json`: default confidence threshold.
- `calibration.json`: probability temperature. If a non-unit temperature is used, it must be fitted on validation data and frozen before final test.

`tools/export_model.py` provides `export_artifacts(...)` for use from Colab. The checkpoint must match the supplied architecture exactly. The loader uses CPU mapping, strict state-dict loading and schema/scaler dimension checks. The repository intentionally contains examples but no fabricated trained weights.

## 6. Backtesting semantics

### Prediction and execution timing

- A model input is built only from candles completed at timestamp `t`.
- A prediction made at `t` enters no earlier than the next H1 candle open.
- The MVP skips a signal if the next observed candle is not exactly one hour later. This avoids treating a weekend/session gap as a one-hour target.
- Next-close mode exits at that entry candle's close.
- ATR mode uses ATR known at signal time, checks future OHLC bars up to `max_holding_bars`, and exits at stop, target or maximum holding time.
- If both stop and target are touched in one OHLC candle, stop is assumed first. This is conservative because OHLC data cannot reveal intrabar path.

### Costs and sizing

- The initial MVP applies configured full spread, per-side slippage and round-trip commission. The adapter retains OANDA bid/ask fields, but this version's simulator uses the configured spread assumption consistently for both providers.
- Position size is based on account equity, risk percentage and an ATR-derived sizing distance. Quote-currency P&L is converted to USD using available cross rates from the seven-pair universe.
- Risk controls include maximum simultaneous positions, aggregate open risk, daily realized loss and maximum realized drawdown.
- This is a bar-based simulation, not a claim of actual broker fills. Tick-level execution, financing/swap, market impact and partial fills are outside MVP scope.

### Accuracy diagnostics

The engine reports selective directional accuracy for high-confidence LONG/SHORT signals against the next H1 close direction, plus directional signal coverage. This is explicitly a diagnostic and may differ from the model's training label (especially if training labels include cost/neutral bands). It must not be represented as proof of 85% accuracy.

## 7. UI pages

- Dashboard: session data/model status, loaded instruments and app navigation.
- Data Center: multi-file CSV import, pair mapping, OANDA/Alpha Vantage retrieval, previews and quality report.
- AI Market Scanner: latest prediction probabilities per pair.
- Trading Simulator: paper-simulation settings and session summary.
- Backtesting: model inference in batches, exit-mode comparison, performance metrics, equity curve and CSV export.
- Trade Journal: session trade history and export.
- Model Settings: artifact health, model metadata, schema and thresholds.

## 8. Session storage

No user database is provisioned. `st.session_state` holds the currently loaded data, scan results, backtest results and trade journal. Users should export data/results they need to retain. A browser refresh, session expiry, server restart or redeployment may clear session state.

## 9. Deployment

1. Install dependencies from `requirements.txt`.
2. Add actual Colab artifacts to `artifacts/` (Git LFS or object storage if large).
3. Add `OANDA_API_TOKEN` and `ALPHA_VANTAGE_API_KEY` to Streamlit Secrets.
4. Push to GitHub and deploy `app.py` on Streamlit Community Cloud.
5. Test CPU memory, inference latency and API quotas using the real artifact and provider account.
6. Keep the app in simulation mode; MT5 live execution is a separate later integration.

## 10. Verification

Run:

```bash
python -m compileall -q app.py pages src tools tests
python -m pytest -q
```

The included tests cover OHLC validation, feature generation, cross-pair features and basic backtest paths. Provider API integration requires real credentials and is not exercised by offline unit tests.
