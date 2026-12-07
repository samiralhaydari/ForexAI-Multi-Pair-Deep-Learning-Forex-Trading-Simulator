from dataclasses import dataclass

@dataclass
class RiskConfig:
    initial_capital: float = 10000.0
    risk_pct: float = 1.0
    max_open_positions: int = 3
    max_aggregate_risk_pct: float = 3.0
    daily_loss_limit_pct: float = 3.0
    max_drawdown_pct: float = 10.0
