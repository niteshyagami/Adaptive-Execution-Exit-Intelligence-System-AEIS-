"""
AEIS Configuration Module
All system hyperparameters, API credentials, and constants are centralized here.
"""

import os
from typing import Dict, List
from pathlib import Path

# ============================================================================
# API CREDENTIALS
# ============================================================================
# NOTE: In production, use environment variables or a secrets manager.
# For paper trading, Alpaca provides free API access.

ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "YOUR_ALPACA_API_KEY_HERE")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "YOUR_ALPACA_SECRET_KEY_HERE")
ALPACA_BASE_URL = "https://paper-trading-api.alpaca.markets"  # Paper trading
# ALPACA_BASE_URL = "https://api.alpaca.markets"  # Live trading (requires approval)

# ============================================================================
# PROJECT PATHS
# ============================================================================

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "results"
MODULES_DIR = PROJECT_ROOT / "modules"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
MODULES_DIR.mkdir(exist_ok=True)

# ============================================================================
# DATA FEED CONFIGURATION
# ============================================================================

# Default symbols to track
SYMBOLS: List[str] = ["AAPL", "MSFT", "SPY", "QQQ"]

# Data source: 'alpaca' or 'yfinance'
DATA_SOURCE: str = "alpaca"  # Change to 'yfinance' for backtesting without API

# Rolling window size for maintaining bars in memory
DATA_WINDOW_SIZE: int = 500

# Minimum bars required before trading
MIN_BARS_REQUIRED: int = 50

# ============================================================================
# REGIME DETECTOR CONFIGURATION (HMM)
# ============================================================================

HMM_N_STATES: int = 3  # 0=mean-reverting, 1=trending, 2=high-vol/crisis
HMM_COVARIANCE_TYPE: str = "full"
HMM_N_ITER: int = 100
HMM_RANDOM_STATE: int = 42

# Feature lookback periods
REGIME_LOOKBACK_RETURN: int = 20  # For rolling return mean and std
REGIME_ATR_PERIOD: int = 14       # For ATR calculation
REGIME_ACF_LAG: int = 1           # For autocorrelation

# ============================================================================
# SIGNAL GENERATOR CONFIGURATION (XGBoost)
# ============================================================================

SIGNAL_RSI_PERIOD: int = 14
SIGNAL_MACD_FAST: int = 12
SIGNAL_MACD_SLOW: int = 26
SIGNAL_MACD_SIGNAL: int = 9
SIGNAL_BB_PERIOD: int = 20
SIGNAL_BB_STD_DEV: float = 2.0

SIGNAL_VOLUME_LOOKBACK: int = 20
SIGNAL_MOM_PERIODS: List[int] = [5, 10, 20]

# Label: 1 if next 10-bar return > 0.3%, else 0
SIGNAL_LOOKAHEAD_BARS: int = 10
SIGNAL_POSITIVE_RETURN_THRESHOLD: float = 0.003  # 0.3%

# XGBoost hyperparameters
XGBOOST_PARAMS: Dict = {
    "objective": "binary:logistic",
    "max_depth": 5,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "n_estimators": 100,
    "random_state": 42,
}

# Walk-forward training split
SIGNAL_TRAIN_SIZE: int = 400      # Train on first 400 bars
SIGNAL_TEST_SIZE: int = 1          # Test on 1 bar at a time
SIGNAL_STEP_SIZE: int = 1          # Roll forward by 1 bar

# ============================================================================
# ADAPTIVE EXIT ENGINE CONFIGURATION
# ============================================================================

# Initial risk ATR multiple (defines R = entry_atr × this value)
EXIT_INITIAL_RISK_ATR_MULTIPLE: float = 1.0

# Trailing stop multipliers by regime
EXIT_TRAILING_STOP_ATR_MULTIPLE: Dict[int, float] = {
    0: 1.0,    # Mean-reverting: tighter stop
    1: 2.5,    # Trending: allow room to run
    2: 0.5,    # Crisis: preserve capital
}

# Partial profit ladder (in multiples of R)
EXIT_PROFIT_TARGETS: Dict[str, Dict] = {
    "target_1": {"r_multiple": 1.5, "exit_fraction": 0.25},
    "target_2": {"r_multiple": 2.5, "exit_fraction": 0.25},
}

# Order flow exit thresholds
EXIT_SPREAD_MULTIPLIER: float = 2.0  # Spread > 2× mean = liquidity warning
EXIT_BID_SIZE_THRESHOLD: float = 0.3  # If bid < 30% of average on long, reduce 50%
EXIT_SPREAD_LOOKBACK: int = 20

# Time-based stop (no progress in PnL)
EXIT_TIME_STOP_ENABLED: bool = True
EXIT_TIME_STOP_BARS: Dict[int, int] = {
    0: 8,      # Mean-reverting: exit after 8 bars with no progress
    1: 20,     # Trending: give it 20 bars
    2: 4,      # Crisis: tight 4-bar stop
}
EXIT_PNL_PROGRESS_BAND: float = 0.5  # Exit if PnL is between -0.5R and +0.5R

# ============================================================================
# POSITION SIZER CONFIGURATION (Fractional Kelly)
# ============================================================================

POSITION_SIZER_KELLY_MULTIPLIER: Dict[int, float] = {
    0: 0.25,   # Mean-reverting: 25% Kelly (conservative)
    1: 0.5,    # Trending: 50% Kelly
    2: 0.1,    # Crisis: 10% Kelly (survival mode)
}

# Hard cap on risk per trade
MAX_RISK_PER_TRADE_PCT: float = 0.02  # Never risk more than 2% per trade

# Rolling window for Kelly calculation
POSITION_SIZER_LOOKBACK_TRADES: int = 50

# ============================================================================
# ALPHA MONITOR CONFIGURATION
# ============================================================================

ALPHA_MONITOR_WINDOW: int = 100  # Rolling window of last 100 trades

# CUSUM change detection thresholds
ALPHA_MONITOR_SHARPE_THRESHOLD: float = 0.5
ALPHA_MONITOR_SHARPE_DEGRADATION_BARS: int = 10
ALPHA_MONITOR_WIN_RATE_THRESHOLD: float = 0.40  # 40%

# Alert thresholds
ALPHA_MONITOR_PROFIT_FACTOR_THRESHOLD: float = 1.0  # Should be > 1.0
ALPHA_MONITOR_MAX_DRAWDOWN_PCT: float = -0.15  # -15% drawdown alert

# ============================================================================
# BACKTEST CONFIGURATION
# ============================================================================

# Slippage assumption (% of price)
BACKTEST_SLIPPAGE_PCT: float = 0.0005  # 0.05% = 0.5 bps

# Fixed baseline stop-loss and take-profit (for comparison)
BACKTEST_FIXED_SL_PCT: float = -0.02    # -2%
BACKTEST_FIXED_TP_PCT: float = 0.04     # +4%

# Premature exit detection window
BACKTEST_PREMATURE_EXIT_BARS: int = 2
BACKTEST_REGRET_WINDOW_BARS: int = 5

# ============================================================================
# DASHBOARD CONFIGURATION
# ============================================================================

DASHBOARD_REFRESH_INTERVAL_SEC: int = 5  # Live dashboard refresh rate
DASHBOARD_PORT: int = 8050
DASHBOARD_DEBUG: bool = True

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

LOG_LEVEL: str = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_FILE: str = str(LOGS_DIR / "aeis.log")
LOG_FORMAT: str = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message}"
)

# ============================================================================
# RUNTIME CONFIGURATION
# ============================================================================

# Default portfolio value for position sizing
PORTFOLIO_VALUE: float = 100_000.0  # $100k starting capital

# Timezone
TIMEZONE: str = "US/Eastern"

# Backtest parameters (default)
BACKTEST_START_DATE: str = "2022-01-01"
BACKTEST_END_DATE: str = "2024-12-31"
BACKTEST_SYMBOLS: List[str] = ["AAPL"]

# Live trading parameters
LIVE_TRADING_ENABLED: bool = False  # Set to True only if ready for live execution
LIVE_CHECK_MARKET_HOURS: bool = True  # Only trade during market hours

# ============================================================================
# ADVANCED PARAMETERS
# ============================================================================

# Minimum data quality before trading
MIN_VOLUME_PER_BAR: int = 1  # Minimum 1 share/contract per bar
MAX_MISSING_BARS_TOLERATED: int = 5  # Alert if missing > 5 consecutive bars

# Feature engineering
USE_TECHNICAL_INDICATORS: bool = True
NORMALIZE_FEATURES: bool = True  # MinMaxScaler for XGBoost input

# Model validation
CROSS_VALIDATION_FOLDS: int = 5
TRAIN_TEST_RATIO: float = 0.8

print("✓ Configuration loaded successfully")
