from pathlib import Path
APP_NAME = "ForexAI – Intelligent Forex Trading Simulator"
ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT_DIR / "artifacts"
SUPPORTED_PAIRS = ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD", "USD/CHF", "NZD/USD"]
DEFAULT_SEQUENCE_LENGTH = 128
DEFAULT_FEATURES = [
    "ret_1", "ret_3", "ret_6", "ret_12", "body_pct", "upper_wick_pct", "lower_wick_pct",
    "ema_10_dist", "ema_20_dist", "ema_50_dist", "ema_100_dist", "ema_200_dist",
    "rsi_14", "macd_norm", "macd_signal_norm", "macd_hist_norm", "stoch_k", "stoch_d",
    "atr_pct", "bb_width", "adx_14", "cci_20", "volume_zscore", "rel_volume_24",
    "volume_available", "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
    "cross_mean_ret_1", "cross_mean_ret_6", "cross_volatility_24", "corr_to_basket_24"
]
