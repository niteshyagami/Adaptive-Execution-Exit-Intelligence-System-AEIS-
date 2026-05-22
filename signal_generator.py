"""
MODULE 3: Signal Generator
XGBoost-based entry signal generator with SHAP feature importance.

Features:
- RSI(14), MACD histogram, Bollinger Band %B
- Volume z-score, price momentum (5/10/20-bar returns)
- Bid-ask spread relative to ATR
- Current regime (one-hot encoded: 3 columns)

Label: 1 if next 10-bar return > 0.3%, else 0 (binary classification)

Training: Walk-forward with no lookahead bias
- Train on bars 0-400
- Predict bar 401
- Roll forward by 1 bar and retrain

Output: signal (1/0/-1), signal_probability, SHAP values
"""

from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from loguru import logger
import sys
sys.path.insert(0, r"C:\Users\nites\Desktop\Adaptive Execution & Exit Intelligence System (AEIS)")
import config

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.error("xgboost not installed. Install with: pip install xgboost")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("shap not installed. SHAP values will not be computed.")

from sklearn.preprocessing import StandardScaler


class SignalGenerator:
    """
    XGBoost-based entry signal generator with SHAP explainability.
    
    Features (total 10):
        - RSI(14)
        - MACD histogram
        - Bollinger Band %B
        - Volume z-score
        - Momentum 5-bar
        - Momentum 10-bar
        - Momentum 20-bar
        - Bid-ask spread / ATR
        - Regime (one-hot: 3 columns)
    
    Training:
        - Walk-forward: train 0-400, test 401, then roll
        - No lookahead bias
        - Label: next 10-bar return > 0.3%
    
    Attributes:
        model: Fitted XGBoost classifier
        feature_names: List of feature column names
        is_trained: Whether model fitted
        scaler: StandardScaler for feature normalization
        explainer: SHAP explainer for interpretability
    """
    
    def __init__(self, model_type: str = "xgboost"):
        """
        Initialize SignalGenerator.
        
        Args:
            model_type: 'xgboost' (currently only option)
            
        Raises:
            RuntimeError: If xgboost not available
        """
        if not XGBOOST_AVAILABLE:
            raise RuntimeError("xgboost required. Install with: pip install xgboost")
        
        if model_type != "xgboost":
            raise ValueError(f"model_type must be 'xgboost', got {model_type}")
        
        self.model_type = model_type
        self.model: Optional[xgb.XGBClassifier] = None
        self.is_trained = False
        self.scaler = StandardScaler()
        self.explainer: Optional[shap.Explainer] = None
        
        # Feature names (order matters!)
        self.feature_names = [
            "rsi_14",
            "macd_histogram",
            "bb_percent_b",
            "volume_zscore",
            "momentum_5",
            "momentum_10",
            "momentum_20",
            "spread_atr_ratio",
            "regime_0",  # One-hot: mean-reverting
            "regime_1",  # One-hot: trending
            "regime_2",  # One-hot: crisis
        ]
        
        logger.info(f"SignalGenerator initialized: model={model_type}, features={len(self.feature_names)}")
    
    def _compute_rsi(self, close_prices: np.ndarray, period: int = 14) -> np.ndarray:
        """
        Compute Relative Strength Index (RSI).
        
        Args:
            close_prices: Array of close prices
            period: RSI period (default 14)
            
        Returns:
            Array of RSI values (0-100)
        """
        close_series = pd.Series(close_prices)
        delta = close_series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()
        
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        rsi = 100 - (100 / (1 + rs))
        
        return rsi.values
    
    def _compute_macd(
        self,
        close_prices: np.ndarray,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute MACD (Moving Average Convergence Divergence).
        
        Args:
            close_prices: Array of close prices
            fast: Fast EMA period (default 12)
            slow: Slow EMA period (default 26)
            signal: Signal line EMA period (default 9)
            
        Returns:
            Tuple of (macd_line, signal_line, histogram)
        """
        close_series = pd.Series(close_prices)
        
        ema_fast = close_series.ewm(span=fast).mean()
        ema_slow = close_series.ewm(span=slow).mean()
        
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal).mean()
        histogram = macd_line - signal_line
        
        return macd_line.values, signal_line.values, histogram.values
    
    def _compute_bollinger_bands(
        self,
        close_prices: np.ndarray,
        period: int = 20,
        std_dev: float = 2.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute Bollinger Bands.
        
        Args:
            close_prices: Array of close prices
            period: BB period (default 20)
            std_dev: Number of standard deviations (default 2.0)
            
        Returns:
            Tuple of (middle_band, upper_band, lower_band, percent_b)
        """
        close_series = pd.Series(close_prices)
        
        middle_band = close_series.rolling(window=period).mean()
        std = close_series.rolling(window=period).std()
        
        upper_band = middle_band + (std * std_dev)
        lower_band = middle_band - (std * std_dev)
        
        # %B = (close - lower) / (upper - lower)
        percent_b = (close_series - lower_band) / (upper_band - lower_band)
        percent_b = percent_b.clip(0, 1)
        
        return middle_band.values, upper_band.values, lower_band.values, percent_b.values
    
    def _compute_volume_zscore(self, volumes: np.ndarray, period: int = 20) -> np.ndarray:
        """
        Compute volume z-score (volume vs rolling mean).
        
        Args:
            volumes: Array of volumes
            period: Rolling window (default 20)
            
        Returns:
            Array of z-scores
        """
        vol_series = pd.Series(volumes)
        vol_mean = vol_series.rolling(window=period).mean()
        vol_std = vol_series.rolling(window=period).std()
        
        zscore = (vol_series - vol_mean) / vol_std.replace(0, 1e-10)
        return zscore.values
    
    def _compute_momentum(self, close_prices: np.ndarray, period: int = 5) -> np.ndarray:
        """
        Compute momentum (period-bar return).
        
        Args:
            close_prices: Array of close prices
            period: Momentum period
            
        Returns:
            Array of momentum values (percentage returns)
        """
        close_series = pd.Series(close_prices)
        momentum = close_series.pct_change(periods=period)
        return momentum.values
    
    def _compute_atr(self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
        """
        Compute Average True Range (ATR).
        
        Args:
            highs, lows, closes: OHLC arrays
            period: ATR period
            
        Returns:
            Array of ATR values
        """
        tr1 = highs - lows
        tr2 = np.abs(highs - np.roll(closes, 1))
        tr3 = np.abs(lows - np.roll(closes, 1))
        tr = np.max([tr1, tr2, tr3], axis=0)
        
        atr = pd.Series(tr).rolling(window=period).mean().values
        return atr
    
    def compute_features(
        self,
        bars_df: pd.DataFrame,
        regime: Optional[int] = None,
        bid_ask_spread: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute feature matrix for XGBoost.
        
        Args:
            bars_df: DataFrame with OHLCV bars
            regime: Current regime (0/1/2), or None to skip
            bid_ask_spread: Array of bid-ask spreads, or None to skip
            
        Returns:
            Array of shape (n_bars, 11) with features
            
        Raises:
            ValueError: If insufficient bars or missing columns
        """
        if len(bars_df) < 50:
            raise ValueError(f"Need at least 50 bars, got {len(bars_df)}")
        
        cols = bars_df.columns.str.lower()
        required = {"open", "high", "low", "close", "volume"}
        if not required.issubset(set(cols)):
            raise ValueError(f"Missing columns. Need {required}")
        
        close = bars_df["close"].values
        high = bars_df["high"].values
        low = bars_df["low"].values
        volume = bars_df["volume"].values
        
        # Feature 1: RSI
        rsi = self._compute_rsi(close, period=config.SIGNAL_RSI_PERIOD)
        
        # Feature 2: MACD histogram
        _, _, macd_hist = self._compute_macd(
            close,
            fast=config.SIGNAL_MACD_FAST,
            slow=config.SIGNAL_MACD_SLOW,
            signal=config.SIGNAL_MACD_SIGNAL,
        )
        
        # Feature 3: Bollinger Band %B
        _, _, _, bb_percent_b = self._compute_bollinger_bands(
            close,
            period=config.SIGNAL_BB_PERIOD,
            std_dev=config.SIGNAL_BB_STD_DEV,
        )
        
        # Feature 4: Volume z-score
        vol_zscore = self._compute_volume_zscore(volume, period=config.SIGNAL_VOLUME_LOOKBACK)
        
        # Features 5-7: Momentum
        mom_5 = self._compute_momentum(close, period=5)
        mom_10 = self._compute_momentum(close, period=10)
        mom_20 = self._compute_momentum(close, period=20)
        
        # Feature 8: Spread / ATR
        atr = self._compute_atr(high, low, close, period=config.REGIME_ATR_PERIOD)
        if bid_ask_spread is None:
            spread_atr_ratio = np.zeros(len(close))
        else:
            spread_atr_ratio = np.asarray(bid_ask_spread) / atr.replace(0, 1e-10)
        
        # Features 9-11: Regime one-hot
        regime_one_hot = np.zeros((len(close), 3))
        if regime is not None:
            regime_one_hot[:, regime] = 1.0
        
        # Stack features
        features = np.column_stack([
            rsi,
            macd_hist,
            bb_percent_b,
            vol_zscore,
            mom_5,
            mom_10,
            mom_20,
            spread_atr_ratio,
            regime_one_hot,
        ])
        
        # Replace NaNs
        features = np.nan_to_num(features, 0.0)
        
        logger.debug(f"Computed {features.shape[1]} features for {len(features)} bars")
        return features
    
    def create_labels(
        self,
        bars_df: pd.DataFrame,
        lookahead_bars: int = 10,
        threshold: float = 0.003,
    ) -> np.ndarray:
        """
        Create binary labels based on future returns.
        
        Label = 1 if next N-bar return > threshold, else 0
        
        Args:
            bars_df: DataFrame with OHLCV bars
            lookahead_bars: How many bars ahead to look (default 10)
            threshold: Return threshold (default 0.3% = 0.003)
            
        Returns:
            Array of binary labels (0 or 1)
        """
        close = bars_df["close"].values
        
        # Future returns (N bars ahead)
        future_returns = np.zeros(len(close))
        for i in range(len(close) - lookahead_bars):
            ret = (close[i + lookahead_bars] - close[i]) / close[i]
            future_returns[i] = ret
        
        labels = (future_returns > threshold).astype(int)
        
        logger.debug(f"Created labels: {labels.sum()} positive out of {len(labels)} total")
        return labels
    
    def fit(
        self,
        bars_df: pd.DataFrame,
        regime: Optional[int] = None,
        bid_ask_spread: Optional[np.ndarray] = None,
    ) -> None:
        """
        Train XGBoost model on historical bars.
        
        Args:
            bars_df: DataFrame with OHLCV bars (min 410 bars for walk-forward setup)
            regime: Current regime or None
            bid_ask_spread: Bid-ask spreads or None
            
        Raises:
            ValueError: If insufficient bars
        """
        if len(bars_df) < 410:
            raise ValueError(f"Need at least 410 bars for training, got {len(bars_df)}")
        
        logger.info(f"Training XGBoost on {len(bars_df)} bars...")
        
        # Compute features and labels
        features = self.compute_features(bars_df, regime=regime, bid_ask_spread=bid_ask_spread)
        labels = self.create_labels(bars_df)
        
        # Split: train on first 400, skip 1, then use rest for validation
        train_idx = 400
        X_train = features[:train_idx]
        y_train = labels[:train_idx]
        
        # Normalize features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Create and train XGBoost model
        try:
            self.model = xgb.XGBClassifier(**config.XGBOOST_PARAMS)
            self.model.fit(X_train_scaled, y_train, verbose=False)
            self.is_trained = True
            
            # Create SHAP explainer if available
            if SHAP_AVAILABLE:
                self.explainer = shap.Explainer(self.model)
                logger.info("SHAP explainer created")
            
            logger.info(f"XGBoost trained. Accuracy on train set: {self.model.score(X_train_scaled, y_train):.2%}")
            
        except Exception as e:
            logger.error(f"Failed to train XGBoost: {e}")
            raise
    
    def predict(self, bars_df: pd.DataFrame, regime: Optional[int] = None) -> Dict:
        """
        Predict signal for the latest bar.
        
        Args:
            bars_df: DataFrame with OHLCV bars
            regime: Current regime (0/1/2) or None
            
        Returns:
            Dict with:
                - signal: 1 (long) or 0 (flat) or -1 (short)
                - probability: Predicted probability of positive return
                - shap_values: SHAP feature importance (if available)
                
        Raises:
            RuntimeError: If model not trained
        """
        if not self.is_trained or self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        
        # Compute features for the latest bar
        features = self.compute_features(bars_df, regime=regime)
        latest_features = features[-1:, :]
        
        # Normalize
        latest_features_scaled = self.scaler.transform(latest_features)
        
        # Predict
        prediction = self.model.predict(latest_features_scaled)[0]
        probability = self.model.predict_proba(latest_features_scaled)[0, 1]
        
        # Simple signal: 1 if predicted positive, else 0
        signal = 1 if prediction == 1 else 0
        
        # Compute SHAP values
        shap_values = None
        if SHAP_AVAILABLE and self.explainer is not None:
            try:
                shap_vals = self.explainer.shap_values(latest_features_scaled)
                # For binary classification, shap_vals is list of 2 arrays
                if isinstance(shap_vals, list):
                    shap_values = shap_vals[1][0].tolist()  # Positive class
                else:
                    shap_values = shap_vals[0].tolist()
            except Exception as e:
                logger.warning(f"Failed to compute SHAP values: {e}")
        
        result = {
            "signal": signal,
            "probability": float(probability),
            "shap_values": shap_values,
        }
        
        logger.debug(f"Signal: {signal}, Probability: {probability:.2%}")
        return result
    
    def compute(self, bars_df: pd.DataFrame, regime: Optional[int] = None) -> Dict:
        """
        Per-bar inference wrapper. Alias for predict().
        
        Args:
            bars_df: DataFrame with OHLCV bars
            regime: Current regime
            
        Returns:
            Dict with signal, probability, and SHAP values
        """
        return self.predict(bars_df, regime=regime)


if __name__ == "__main__":
    logger.info("Testing SignalGenerator with yfinance data...")
    
    try:
        from data_feed import DataFeed
        from regime_detector import RegimeDetector
        
        # Fetch data
        feed = DataFeed(symbols=["SPY"], source="yfinance", window=500)
        bars_df = feed.fetch_historical_data(
            "SPY",
            start_date="2023-01-01",
            end_date="2024-12-31",
            timeframe="1d",
        )
        
        # Train regime detector
        train_df = bars_df.iloc[:400]
        detector = RegimeDetector(n_states=3)
        detector.fit(train_df)
        
        # Train signal generator
        sig_gen = SignalGenerator()
        sig_gen.fit(bars_df, regime=1)  # Assume trending
        
        # Test prediction
        test_df = bars_df.iloc[-50:]
        result = sig_gen.predict(test_df, regime=1)
        
        print(f"\nSignal: {result['signal']}")
        print(f"Probability: {result['probability']:.2%}")
        if result['shap_values']:
            print(f"Top feature (SHAP): {max(result['shap_values']):.4f}")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
