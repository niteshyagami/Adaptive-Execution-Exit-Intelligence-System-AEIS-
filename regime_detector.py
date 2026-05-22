"""
MODULE 2: Regime Detector
Hidden Markov Model (HMM) for detecting market regime:
0 = Mean-Reverting (choppy, low momentum)
1 = Trending (strong directional move)
2 = High Volatility/Crisis (wide spreads, erratic)

Input features:
- 20-period rolling return mean
- 20-period rolling return std (realized volatility)
- ATR(14) normalized by price
- Autocorrelation of returns (lag-1)
"""

from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from loguru import logger
import sys
sys.path.insert(0, r"C:\Users\nites\Desktop\Adaptive Execution & Exit Intelligence System (AEIS)")
import config

try:
    from hmmlearn.gaussian_hmm import GaussianHMM
    HMMLEARN_AVAILABLE = True
except ImportError:
    HMMLEARN_AVAILABLE = False
    logger.error("hmmlearn not installed. Install with: pip install hmmlearn")

from scipy import stats


class RegimeDetector:
    """
    Hidden Markov Model for market regime detection.
    
    States:
        0 = Mean-Reverting (choppy, low momentum, good for mean-reversion strategies)
        1 = Trending (strong directional move, good for trend-following)
        2 = High Volatility/Crisis (wide spreads, erratic, risk-off mode)
    
    Features computed per bar:
        - Return mean (20-bar rolling)
        - Realized volatility (20-bar rolling return std)
        - ATR normalized by price
        - Autocorrelation of returns (lag-1)
    
    Attributes:
        n_states: Number of HMM states (default 3)
        model: Fitted GaussianHMM instance
        is_trained: Whether model has been fitted on historical data
        current_regime: Current detected regime (0/1/2)
        current_confidence: Confidence in current regime (0-1)
    """
    
    def __init__(self, n_states: int = 3):
        """
        Initialize RegimeDetector.
        
        Args:
            n_states: Number of hidden states for HMM (default 3)
            
        Raises:
            RuntimeError: If hmmlearn not available
        """
        if not HMMLEARN_AVAILABLE:
            raise RuntimeError("hmmlearn required. Install with: pip install hmmlearn")
        
        self.n_states = n_states
        self.model: Optional[GaussianHMM] = None
        self.is_trained = False
        self.current_regime = 0
        self.current_confidence = 0.0
        
        # Feature parameters
        self.return_lookback = config.REGIME_LOOKBACK_RETURN  # 20
        self.atr_period = config.REGIME_ATR_PERIOD  # 14
        self.acf_lag = config.REGIME_ACF_LAG  # 1
        
        logger.info(f"RegimeDetector initialized: n_states={n_states}")
    
    def _compute_returns(self, close_prices: np.ndarray) -> np.ndarray:
        """
        Compute log returns from close prices.
        
        Args:
            close_prices: Array of close prices
            
        Returns:
            Array of log returns
        """
        close_prices = np.asarray(close_prices)
        returns = np.diff(np.log(close_prices))
        return returns
    
    def _compute_atr(self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
        """
        Compute Average True Range (ATR).
        
        Args:
            highs: Array of high prices
            lows: Array of low prices
            closes: Array of close prices
            period: ATR period (default 14)
            
        Returns:
            Array of ATR values
        """
        highs = np.asarray(highs)
        lows = np.asarray(lows)
        closes = np.asarray(closes)
        
        # True Range = max(high - low, abs(high - prev_close), abs(low - prev_close))
        tr1 = highs - lows
        tr2 = np.abs(highs - np.roll(closes, 1))
        tr3 = np.abs(lows - np.roll(closes, 1))
        tr = np.max([tr1, tr2, tr3], axis=0)
        
        # Simple Moving Average of True Range
        atr = pd.Series(tr).rolling(window=period).mean().values
        return atr
    
    def _compute_rolling_stats(self, returns: np.ndarray, window: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute rolling mean and std of returns.
        
        Args:
            returns: Array of log returns
            window: Rolling window size (default 20)
            
        Returns:
            Tuple of (rolling_mean, rolling_std) arrays
        """
        returns_series = pd.Series(returns)
        rolling_mean = returns_series.rolling(window=window).mean().values
        rolling_std = returns_series.rolling(window=window).std().values
        return rolling_mean, rolling_std
    
    def _compute_autocorrelation(self, returns: np.ndarray, lag: int = 1) -> np.ndarray:
        """
        Compute autocorrelation of returns at specified lag.
        
        Args:
            returns: Array of log returns
            lag: Lag for autocorrelation (default 1)
            
        Returns:
            Array of autocorrelation values
        """
        acf_values = np.zeros(len(returns))
        
        for i in range(lag, len(returns)):
            # Correlation between returns[i] and returns[i-lag]
            correlation = np.corrcoef(returns[:i+1], np.roll(returns[:i+1], lag)[:i+1])[0, 1]
            acf_values[i] = correlation if not np.isnan(correlation) else 0.0
        
        return acf_values
    
    def compute_features(self, bars_df: pd.DataFrame) -> np.ndarray:
        """
        Compute HMM features from OHLCV bars.
        
        Args:
            bars_df: DataFrame with columns [open, high, low, close, volume]
            
        Returns:
            Array of shape (n_bars, 4) with features:
            - Col 0: Rolling 20-bar return mean
            - Col 1: Rolling 20-bar return std (realized vol)
            - Col 2: Normalized ATR (ATR / close price)
            - Col 3: Autocorrelation of returns (lag-1)
        
        Raises:
            ValueError: If insufficient bars or missing columns
        """
        if len(bars_df) < 50:
            raise ValueError(f"Need at least 50 bars, got {len(bars_df)}")
        
        required_cols = {"open", "high", "low", "close", "volume"}
        available_cols = set(bars_df.columns.str.lower())
        if not required_cols.issubset(available_cols):
            raise ValueError(f"Missing columns. Need {required_cols}, got {available_cols}")
        
        close = bars_df["close"].values
        high = bars_df["high"].values
        low = bars_df["low"].values
        
        # Feature 1-2: Rolling return mean and std
        returns = self._compute_returns(close)
        rolling_mean, rolling_std = self._compute_rolling_stats(returns, window=self.return_lookback)
        
        # Feature 3: Normalized ATR
        atr = self._compute_atr(high, low, close, period=self.atr_period)
        normalized_atr = atr / close
        
        # Feature 4: Autocorrelation
        autocorr = self._compute_autocorrelation(returns, lag=self.acf_lag)
        
        # Stack features: shape (n_bars, 4)
        features = np.column_stack([rolling_mean, rolling_std, normalized_atr, autocorr])
        
        # Replace NaNs with 0 (for first few bars)
        features = np.nan_to_num(features, 0.0)
        
        logger.debug(f"Computed features for {len(features)} bars")
        return features
    
    def fit(self, bars_df: pd.DataFrame, n_iter: int = 100) -> None:
        """
        Fit HMM model on historical bars.
        
        Args:
            bars_df: DataFrame with OHLCV bars
            n_iter: Maximum iterations for HMM training (default 100)
            
        Raises:
            ValueError: If bars_df invalid or fitting fails
        """
        logger.info(f"Fitting HMM regime detector on {len(bars_df)} bars...")
        
        # Compute features
        features = self.compute_features(bars_df)
        
        try:
            # Create and fit HMM
            self.model = GaussianHMM(
                n_components=self.n_states,
                covariance_type=config.HMM_COVARIANCE_TYPE,
                n_iter=n_iter,
                random_state=config.HMM_RANDOM_STATE,
            )
            
            self.model.fit(features)
            self.is_trained = True
            
            logger.info(f"HMM fitted successfully. Converged: {self.model.monitor_.converged}")
            logger.info(f"Model parameters:")
            logger.info(f"  Transition matrix:\n{self.model.transmat_}")
            logger.info(f"  Means: {self.model.means_}")
            logger.info(f"  Variances: {self.model.covars_}")
            
        except Exception as e:
            logger.error(f"Failed to fit HMM: {e}")
            raise
    
    def predict(self, bars_df: pd.DataFrame) -> np.ndarray:
        """
        Predict regime sequence for a series of bars.
        
        Args:
            bars_df: DataFrame with OHLCV bars
            
        Returns:
            Array of predicted regimes [0, 1, 2, ...]
            
        Raises:
            RuntimeError: If model not trained
        """
        if not self.is_trained or self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        
        features = self.compute_features(bars_df)
        regimes = self.model.predict(features)
        
        logger.debug(f"Predicted regimes for {len(regimes)} bars")
        return regimes
    
    def predict_proba(self, bars_df: pd.DataFrame) -> np.ndarray:
        """
        Predict regime probabilities (soft labels) for bars.
        
        Args:
            bars_df: DataFrame with OHLCV bars
            
        Returns:
            Array of shape (n_bars, n_states) with state probabilities
            
        Raises:
            RuntimeError: If model not trained
        """
        if not self.is_trained or self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        
        features = self.compute_features(bars_df)
        proba = self.model.predict_proba(features)
        
        logger.debug(f"Computed regime probabilities for {len(proba)} bars")
        return proba
    
    def compute(self, bars_df: pd.DataFrame) -> Dict:
        """
        Compute current regime on the latest bar.
        
        Per-bar inference method. Uses bars_df but returns regime for the most recent bar.
        
        Args:
            bars_df: DataFrame with OHLCV bars (typically last N bars with N >= 50)
            
        Returns:
            Dict with:
                - regime: Current regime (0/1/2)
                - confidence: Confidence in regime (0-1)
                - probabilities: List of probabilities for each state
                
        Raises:
            RuntimeError: If model not trained
            ValueError: If insufficient bars
        """
        if not self.is_trained or self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        
        if len(bars_df) < self.return_lookback + self.atr_period:
            raise ValueError(
                f"Need at least {self.return_lookback + self.atr_period} bars, got {len(bars_df)}"
            )
        
        # Get probabilities for all bars
        proba = self.predict_proba(bars_df)
        
        # Get regime and confidence for the latest bar
        latest_proba = proba[-1]
        current_regime = np.argmax(latest_proba)
        current_confidence = float(np.max(latest_proba))
        
        # Update state
        self.current_regime = current_regime
        self.current_confidence = current_confidence
        
        regime_names = {0: "Mean-Reverting", 1: "Trending", 2: "Crisis"}
        logger.debug(
            f"Regime: {regime_names[current_regime]} "
            f"(confidence: {current_confidence:.2%})"
        )
        
        return {
            "regime": current_regime,
            "confidence": current_confidence,
            "probabilities": latest_proba.tolist(),
            "regime_name": regime_names[current_regime],
        }
    
    def get_regime_name(self, regime: int) -> str:
        """
        Get human-readable name for regime.
        
        Args:
            regime: Regime number (0/1/2)
            
        Returns:
            Regime name string
        """
        names = {0: "Mean-Reverting", 1: "Trending", 2: "Crisis"}
        return names.get(regime, "Unknown")


if __name__ == "__main__":
    # Quick test
    logger.info("Testing RegimeDetector with yfinance data...")
    
    try:
        from data_feed import DataFeed
        
        # Fetch data
        feed = DataFeed(symbols=["SPY"], source="yfinance", window=500)
        bars_df = feed.fetch_historical_data(
            "SPY",
            start_date="2023-01-01",
            end_date="2024-12-31",
            timeframe="1d",
        )
        
        # Split into train/test
        train_df = bars_df.iloc[:400]
        test_df = bars_df.iloc[400:]
        
        # Initialize and fit
        detector = RegimeDetector(n_states=3)
        detector.fit(train_df)
        
        # Predict on test set
        test_regimes = detector.predict(test_df)
        print(f"\nTest set regimes: {test_regimes[:10]}...")
        
        # Compute on latest bar
        result = detector.compute(test_df)
        print(f"\nLatest regime: {result['regime_name']} (confidence: {result['confidence']:.2%})")
        print(f"Probabilities: {result['probabilities']}")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
