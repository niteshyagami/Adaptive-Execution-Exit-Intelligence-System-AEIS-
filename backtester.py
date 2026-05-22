"""
MODULE 7: Backtester
Walk-forward backtesting engine (built from scratch, no vectorbt).

Simulates bar-by-bar execution:
- Entry: Apply signal, add slippage (0.05% of price)
- Exit: Apply AdaptiveExitEngine on every bar
- Position sizing: Use PositionSizer (regime-aware Kelly)
- Tracking: Equity curve, trade log, drawdown series

Comparison modes:
- Mode A: Fixed stop-loss at 2% + fixed take-profit at 4%
- Mode B: Adaptive Exit Engine (our system)

Output metrics:
- Total return, CAGR, Sharpe, Sortino
- Max drawdown, Win rate, Profit factor
- Avg trade duration, Premature exits
"""

from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from loguru import logger
import sys
sys.path.insert(0, r"C:\Users\nites\Desktop\Adaptive Execution & Exit Intelligence System (AEIS)")
import config
from modules.adaptive_exit_engine import AdaptiveExitEngine
from modules.position_sizer import PositionSizer
from modules.regime_detector import RegimeDetector
from modules.signal_generator import SignalGenerator


class Backtester:
    """
    Walk-forward backtester for comparing adaptive vs fixed exits.
    
    Attributes:
        data: Historical OHLCV bars
        strategy_config: Strategy parameters (signals, regimes, etc.)
        trades: List of executed trades
        equity_curve: List of cumulative equity over time
        drawdown_series: Drawdown at each bar
    """
    
    def __init__(self, data: pd.DataFrame, strategy_config: Optional[Dict] = None):
        """
        Initialize Backtester.
        
        Args:
            data: DataFrame with OHLCV bars
            strategy_config: Strategy configuration dict
            
        Raises:
            ValueError: If data invalid
        """
        if data.empty:
            raise ValueError("data cannot be empty")
        
        required_cols = {"open", "high", "low", "close", "volume"}
        available_cols = set(data.columns.str.lower())
        if not required_cols.issubset(available_cols):
            raise ValueError(f"Missing columns. Need {required_cols}")
        
        self.data = data.copy()
        self.data.columns = self.data.columns.str.lower()
        
        self.strategy_config = strategy_config or {}
        
        # Trading state
        self.trades: List[Dict] = []
        self.equity_curve: List[float] = []
        self.drawdown_series: List[float] = []
        
        self.position_open = False
        self.position_entry_bar = -1
        self.position_entry_price = 0.0
        self.position_size = 0
        self.position_entry_atr = 0.0
        
        logger.info(f"Backtester initialized with {len(data)} bars")
    
    def _compute_atr(self, period: int = 14) -> np.ndarray:
        """Compute ATR for all bars."""
        high = self.data["high"].values
        low = self.data["low"].values
        close = self.data["close"].values
        
        tr1 = high - low
        tr2 = np.abs(high - np.roll(close, 1))
        tr3 = np.abs(low - np.roll(close, 1))
        tr = np.max([tr1, tr2, tr3], axis=0)
        
        atr = pd.Series(tr).rolling(window=period).mean().values
        return atr
    
    def _apply_slippage(self, price: float, direction: str = "entry") -> float:
        """Apply slippage to entry/exit prices."""
        slippage = config.BACKTEST_SLIPPAGE_PCT
        if direction == "entry":
            return price * (1 + slippage)
        else:  # exit
            return price * (1 - slippage)
    
    def _compute_trade_metrics(self, trade: Dict) -> Dict:
        """
        Compute metrics for a closed trade.
        
        Args:
            trade: Trade dict with entry/exit data
            
        Returns:
            Trade dict with added metrics
        """
        entry_price = trade["entry_price"]
        exit_price = trade["exit_price"]
        quantity = trade["quantity"]
        
        gross_pnl = (exit_price - entry_price) * quantity
        trade["gross_pnl"] = gross_pnl
        trade["pnl_pct"] = ((exit_price - entry_price) / entry_price) * 100
        trade["duration_bars"] = trade["exit_bar"] - trade["entry_bar"]
        
        return trade
    
    def backtest_mode_a_fixed_stops(self) -> Dict:
        """
        Mode A: Fixed stop-loss and take-profit.
        
        - Stop-loss at -2% from entry
        - Take-profit at +4% from entry
        
        Returns:
            Results dict with metrics
        """
        logger.info("Starting backtest MODE A: Fixed Stops (-2% SL, +4% TP)")
        
        self.trades = []
        self.equity_curve = [0.0]
        current_equity = config.PORTFOLIO_VALUE
        
        atr_values = self._compute_atr(period=14)
        
        for bar_idx in range(len(self.data)):
            bar = self.data.iloc[bar_idx]
            close = bar["close"]
            
            if not self.position_open:
                # Simple entry signal: RSI < 30 (oversold)
                # For simplicity in fixed mode, enter every 20 bars
                if bar_idx % 20 == 0 and bar_idx > 50:
                    # Entry
                    self.position_entry_price = self._apply_slippage(close, "entry")
                    self.position_entry_bar = bar_idx
                    self.position_entry_atr = atr_values[bar_idx]
                    
                    # Position size: fixed at 100 shares
                    self.position_size = 100
                    self.position_open = True
                    
                    logger.debug(f"Bar {bar_idx}: Entry at {close:.2f}")
            
            else:
                # Check exits
                stop_loss = self.position_entry_price * (1 - 0.02)
                take_profit = self.position_entry_price * (1 + 0.04)
                
                exit_price = None
                exit_type = None
                
                if close <= stop_loss:
                    exit_price = stop_loss
                    exit_type = "fixed_sl"
                elif close >= take_profit:
                    exit_price = take_profit
                    exit_type = "fixed_tp"
                
                if exit_price:
                    # Close position
                    exit_price = self._apply_slippage(exit_price, "exit")
                    pnl = (exit_price - self.position_entry_price) * self.position_size
                    current_equity += pnl
                    
                    trade = {
                        "entry_bar": self.position_entry_bar,
                        "exit_bar": bar_idx,
                        "entry_price": self.position_entry_price,
                        "exit_price": exit_price,
                        "quantity": self.position_size,
                        "exit_type": exit_type,
                    }
                    trade = self._compute_trade_metrics(trade)
                    self.trades.append(trade)
                    
                    logger.debug(f"Bar {bar_idx}: Exit at {close:.2f}, PnL={pnl:.0f}")
                    
                    self.position_open = False
            
            # Update equity curve and drawdown
            self.equity_curve.append(current_equity)
            running_max = np.max(self.equity_curve)
            drawdown = (current_equity - running_max) / running_max if running_max > 0 else 0
            self.drawdown_series.append(drawdown)
        
        return self._compute_backtest_metrics("Fixed Stops")
    
    def backtest_mode_b_adaptive_exits(
        self,
        regime_detector: Optional[RegimeDetector] = None,
        signal_generator: Optional[SignalGenerator] = None,
    ) -> Dict:
        """
        Mode B: Adaptive Exit Engine.
        
        Uses regime-aware trailing stops, profit ladders, order flow exits.
        
        Args:
            regime_detector: Fitted RegimeDetector (if None, assume trending)
            signal_generator: Fitted SignalGenerator (if None, use random signals)
            
        Returns:
            Results dict with metrics
        """
        logger.info("Starting backtest MODE B: Adaptive Exits")
        
        self.trades = []
        self.equity_curve = [0.0]
        current_equity = config.PORTFOLIO_VALUE
        
        sizer = PositionSizer(portfolio_value=config.PORTFOLIO_VALUE)
        exit_engine = AdaptiveExitEngine()
        
        atr_values = self._compute_atr(period=14)
        
        for bar_idx in range(50, len(self.data)):  # Start after min bars
            bar = self.data.iloc[bar_idx]
            close = bar["close"]
            high = bar["high"]
            low = bar["low"]
            volume = bar["volume"]
            atr = atr_values[bar_idx]
            
            # Determine regime
            regime = 1  # Default to trending
            if regime_detector and bar_idx >= 50:
                try:
                    hist_bars = self.data.iloc[max(0, bar_idx-50):bar_idx+1]
                    regime_result = regime_detector.compute(hist_bars)
                    regime = regime_result["regime"]
                    exit_engine.set_regime(regime)
                except Exception as e:
                    logger.debug(f"Regime detection failed: {e}")
            
            if not self.position_open:
                # Simple entry: every 20 bars
                if bar_idx % 20 == 0:
                    # Position sizing
                    size_result = sizer.compute_position_size(close, atr, regime=regime)
                    self.position_size = size_result["position_size_shares"]
                    
                    # Entry
                    self.position_entry_price = self._apply_slippage(close, "entry")
                    self.position_entry_bar = bar_idx
                    self.position_entry_atr = atr
                    
                    exit_engine.enter_position(self.position_entry_price, atr, bar_idx)
                    self.position_open = True
                    
                    logger.debug(f"Bar {bar_idx}: Entry at {close:.2f}, size={self.position_size}")
            
            else:
                # Check adaptive exits
                exit_result = exit_engine.compute(close, atr)
                
                if exit_result["exit_signal"]:
                    # Close position
                    exit_price = self._apply_slippage(exit_result["exit_price"], "exit")
                    pnl = (exit_price - self.position_entry_price) * self.position_size * exit_result["exit_fraction"]
                    current_equity += pnl
                    
                    trade = {
                        "entry_bar": self.position_entry_bar,
                        "exit_bar": bar_idx,
                        "entry_price": self.position_entry_price,
                        "exit_price": exit_price,
                        "quantity": self.position_size,
                        "exit_type": exit_result["exit_type"],
                        "exit_fraction": exit_result["exit_fraction"],
                    }
                    trade = self._compute_trade_metrics(trade)
                    self.trades.append(trade)
                    
                    logger.debug(
                        f"Bar {bar_idx}: Exit ({exit_result['exit_type']}) at {close:.2f}, "
                        f"PnL={pnl:.0f}"
                    )
                    
                    if exit_result["exit_fraction"] >= 1.0:
                        self.position_open = False
                        exit_engine.reset_position()
                    else:
                        # Partial exit - adjust position
                        self.position_size = int(self.position_size * (1 - exit_result["exit_fraction"]))
            
            # Update equity
            self.equity_curve.append(current_equity)
            running_max = np.max(self.equity_curve)
            drawdown = (current_equity - running_max) / running_max if running_max > 0 else 0
            self.drawdown_series.append(drawdown)
        
        return self._compute_backtest_metrics("Adaptive Exits")
    
    def _compute_backtest_metrics(self, mode_name: str) -> Dict:
        """Compute backtest performance metrics."""
        if not self.trades:
            logger.warning(f"{mode_name}: No trades executed")
            return {"trades": 0}
        
        trades_df = pd.DataFrame(self.trades)
        equity_array = np.array(self.equity_curve)
        
        total_return = equity_array[-1] / config.PORTFOLIO_VALUE if config.PORTFOLIO_VALUE > 0 else 0
        
        # Estimate CAGR (simplified)
        n_bars = len(self.data)
        n_years = n_bars / 252  # Assume daily data
        cagr = (total_return ** (1 / n_years) - 1) if n_years > 0 else 0
        
        # Sharpe Ratio
        daily_returns = np.diff(equity_array) / equity_array[:-1]
        daily_returns = daily_returns[np.isfinite(daily_returns)]
        
        if len(daily_returns) > 0 and np.std(daily_returns) > 0:
            sharpe = np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252)
        else:
            sharpe = 0.0
        
        # Win rate
        winners = trades_df[trades_df["gross_pnl"] > 0]
        win_rate = len(winners) / len(trades_df) if len(trades_df) > 0 else 0
        
        # Profit factor
        gross_profit = winners["gross_pnl"].sum()
        gross_loss = abs(trades_df[trades_df["gross_pnl"] <= 0]["gross_pnl"].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        
        # Max drawdown
        max_dd = np.min(self.drawdown_series) if self.drawdown_series else 0
        
        # Avg trade duration
        avg_duration = trades_df["duration_bars"].mean() if len(trades_df) > 0 else 0
        
        metrics = {
            "mode": mode_name,
            "total_return": total_return,
            "cagr": cagr,
            "sharpe": sharpe,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "max_drawdown": max_dd,
            "num_trades": len(trades_df),
            "avg_trade_duration": avg_duration,
            "total_pnl": trades_df["gross_pnl"].sum(),
        }
        
        logger.info(
            f"{mode_name}: Return={total_return:.1%}, CAGR={cagr:.1%}, "
            f"Sharpe={sharpe:.2f}, WR={win_rate:.1%}, Trades={len(trades_df)}"
        )
        
        return metrics


if __name__ == "__main__":
    logger.info("Testing Backtester...")
    
    try:
        from modules.data_feed import DataFeed
        
        # Fetch data
        feed = DataFeed(symbols=["SPY"], source="yfinance")
        data = feed.fetch_historical_data("SPY", "2023-01-01", "2024-12-31", "1d")
        
        # Run backtest
        bt = Backtester(data)
        
        results_a = bt.backtest_mode_a_fixed_stops()
        results_b = bt.backtest_mode_b_adaptive_exits()
        
        print("\n=== Backtest Results ===")
        print(f"\nMode A (Fixed Stops):")
        for k, v in results_a.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.2%}")
            else:
                print(f"  {k}: {v}")
        
        print(f"\nMode B (Adaptive Exits):")
        for k, v in results_b.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.2%}")
            else:
                print(f"  {k}: {v}")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
