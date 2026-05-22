"""
MODULE 6: Alpha Monitor
Real-time strategy health monitoring using rolling metrics.

Metrics (rolling window of last 100 trades):
- Rolling Sharpe Ratio (annualized)
- Rolling Win Rate
- Rolling Profit Factor (gross profit / gross loss)
- Maximum Drawdown

CUSUM change detection:
- Alert when Sharpe drops below 0.5 for 10 consecutive periods
- Alert when win rate drops below 40%

Status levels: HEALTHY (green) | DEGRADING (yellow) | STOP_TRADING (red)
"""

from typing import Dict, List, Optional
from collections import deque
import pandas as pd
import numpy as np
from loguru import logger
import sys
sys.path.insert(0, r"C:\Users\nites\Desktop\Adaptive Execution & Exit Intelligence System (AEIS)")
import config


class AlphaMonitor:
    """
    Strategy health monitor with CUSUM change detection.
    
    Tracks:
    - Rolling Sharpe ratio
    - Rolling win rate
    - Rolling profit factor
    - Maximum drawdown
    - Equity curve
    
    Attributes:
        window_size: Rolling window of trades (default 100)
        trade_pnls: Deque of recent trade P&Ls
        equity_curve: List of cumulative equity
        current_status: Health status (HEALTHY/DEGRADING/STOP_TRADING)
        sharpe_degradation_count: Consecutive bars with low Sharpe
    """
    
    def __init__(self, window: int = 100):
        """
        Initialize AlphaMonitor.
        
        Args:
            window: Rolling window size for metrics (default 100 trades)
        """
        if window < 10:
            raise ValueError(f"window must be >= 10, got {window}")
        
        self.window_size = window
        self.trade_pnls: deque = deque(maxlen=window)
        self.equity_curve: List[float] = [0.0]  # Cumulative equity starting at 0
        
        self.current_status = "HEALTHY"
        self.sharpe_degradation_count = 0
        
        logger.info(f"AlphaMonitor initialized: window={window}")
    
    def add_trade(self, pnl: float) -> None:
        """
        Add a closed trade to the monitor.
        
        Args:
            pnl: Trade profit/loss in dollars
        """
        self.trade_pnls.append(pnl)
        
        # Update equity curve
        cumulative_pnl = sum(self.trade_pnls)
        self.equity_curve.append(cumulative_pnl)
        
        logger.debug(f"Trade added: PnL={pnl:.0f}, Cumulative={cumulative_pnl:.0f}")
    
    def _compute_sharpe_ratio(self, returns: np.ndarray, trading_days: int = 252) -> float:
        """
        Compute Sharpe ratio (annualized).
        
        Args:
            returns: Array of period returns (decimal, e.g., 0.01 = 1%)
            trading_days: Periods per year (default 252 for daily)
            
        Returns:
            Annualized Sharpe ratio
        """
        if len(returns) < 2:
            return 0.0
        
        mean_ret = np.mean(returns)
        std_ret = np.std(returns)
        
        if std_ret == 0:
            return 0.0
        
        # Annualized Sharpe = mean / std * sqrt(periods_per_year)
        sharpe = (mean_ret / std_ret) * np.sqrt(trading_days)
        return sharpe
    
    def _compute_win_rate(self) -> float:
        """
        Compute win rate (% of trades that are profitable).
        
        Returns:
            Win rate as decimal (0-1)
        """
        if len(self.trade_pnls) == 0:
            return 0.0
        
        pnls = np.array(list(self.trade_pnls))
        win_rate = np.sum(pnls > 0) / len(pnls)
        return win_rate
    
    def _compute_profit_factor(self) -> float:
        """
        Compute profit factor (gross wins / abs(gross losses)).
        
        Returns:
            Profit factor (>1 is good)
        """
        if len(self.trade_pnls) == 0:
            return 0.0
        
        pnls = np.array(list(self.trade_pnls))
        gross_wins = np.sum(pnls[pnls > 0])
        gross_loss = np.sum(np.abs(pnls[pnls <= 0]))
        
        if gross_loss == 0:
            return 1.0 if gross_wins > 0 else 0.0
        
        profit_factor = gross_wins / gross_loss
        return profit_factor
    
    def _compute_max_drawdown(self) -> float:
        """
        Compute maximum drawdown.
        
        Returns:
            Max drawdown as decimal (e.g., -0.15 = -15%)
        """
        if len(self.equity_curve) < 2:
            return 0.0
        
        equity = np.array(self.equity_curve)
        running_max = np.maximum.accumulate(equity)
        drawdown = (equity - running_max) / np.maximum(running_max, 1)  # Avoid division by zero
        
        max_dd = np.min(drawdown)
        return max_dd
    
    def compute_metrics(self) -> Dict:
        """
        Compute all health metrics.
        
        Returns:
            Dict with:
                - sharpe_ratio: Annualized Sharpe
                - win_rate: Win rate (0-1)
                - profit_factor: Gross wins / abs(losses)
                - max_drawdown: Maximum drawdown
                - num_trades: Number of trades in window
        """
        if len(self.trade_pnls) == 0:
            return {
                "sharpe_ratio": 0.0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "max_drawdown": 0.0,
                "num_trades": 0,
            }
        
        # Convert P&Ls to returns (assuming starting equity of 1)
        pnls = np.array(list(self.trade_pnls))
        
        # Estimate returns (P&L / avg position size ~ 1000)
        # This is a simplified approach; ideally would track position sizes
        avg_pnl = np.mean(np.abs(pnls[pnls != 0])) if np.any(pnls != 0) else 1.0
        returns = pnls / avg_pnl if avg_pnl > 0 else pnls
        
        metrics = {
            "sharpe_ratio": self._compute_sharpe_ratio(returns),
            "win_rate": self._compute_win_rate(),
            "profit_factor": self._compute_profit_factor(),
            "max_drawdown": self._compute_max_drawdown(),
            "num_trades": len(self.trade_pnls),
        }
        
        logger.debug(
            f"Metrics: Sharpe={metrics['sharpe_ratio']:.2f}, "
            f"WR={metrics['win_rate']:.1%}, PF={metrics['profit_factor']:.2f}, "
            f"MDD={metrics['max_drawdown']:.1%}"
        )
        
        return metrics
    
    def _check_sharpe_degradation(self, sharpe_ratio: float) -> bool:
        """
        Check for Sharpe degradation using CUSUM.
        
        Args:
            sharpe_ratio: Current Sharpe ratio
            
        Returns:
            True if Sharpe below threshold for N consecutive periods
        """
        threshold = config.ALPHA_MONITOR_SHARPE_THRESHOLD
        
        if sharpe_ratio < threshold:
            self.sharpe_degradation_count += 1
        else:
            self.sharpe_degradation_count = 0
        
        degraded = self.sharpe_degradation_count >= config.ALPHA_MONITOR_SHARPE_DEGRADATION_BARS
        
        if degraded:
            logger.warning(
                f"CUSUM Alert: Sharpe {sharpe_ratio:.2f} < {threshold} "
                f"for {self.sharpe_degradation_count} bars"
            )
        
        return degraded
    
    def _check_win_rate_degradation(self, win_rate: float) -> bool:
        """
        Check for win rate degradation.
        
        Args:
            win_rate: Current win rate (0-1)
            
        Returns:
            True if win rate below threshold
        """
        threshold = config.ALPHA_MONITOR_WIN_RATE_THRESHOLD
        degraded = win_rate < threshold
        
        if degraded:
            logger.warning(f"Win Rate Alert: {win_rate:.1%} < {threshold:.1%}")
        
        return degraded
    
    def _check_profit_factor(self, profit_factor: float) -> bool:
        """
        Check profit factor threshold.
        
        Args:
            profit_factor: Profit factor (gross wins / losses)
            
        Returns:
            True if below threshold
        """
        threshold = config.ALPHA_MONITOR_PROFIT_FACTOR_THRESHOLD
        degraded = profit_factor < threshold
        
        if degraded:
            logger.warning(f"Profit Factor Alert: {profit_factor:.2f} < {threshold:.2f}")
        
        return degraded
    
    def _check_max_drawdown(self, max_dd: float) -> bool:
        """
        Check maximum drawdown threshold.
        
        Args:
            max_dd: Maximum drawdown (e.g., -0.15)
            
        Returns:
            True if exceeds threshold (more negative)
        """
        threshold = config.ALPHA_MONITOR_MAX_DRAWDOWN_PCT
        degraded = max_dd < threshold
        
        if degraded:
            logger.warning(f"Drawdown Alert: {max_dd:.1%} < {threshold:.1%}")
        
        return degraded
    
    def update_status(self) -> Dict:
        """
        Update strategy status based on current metrics.
        
        Returns:
            Dict with:
                - status: HEALTHY / DEGRADING / STOP_TRADING
                - metrics: Current metrics dict
                - alerts: List of triggered alerts
        """
        metrics = self.compute_metrics()
        alerts = []
        
        # Check various conditions
        if metrics["num_trades"] < 5:
            self.current_status = "HEALTHY"
            logger.info("Insufficient trade history for meaningful metrics")
            return {
                "status": self.current_status,
                "metrics": metrics,
                "alerts": ["Insufficient trade history"],
            }
        
        # Check Sharpe degradation
        if self._check_sharpe_degradation(metrics["sharpe_ratio"]):
            alerts.append("Sharpe ratio degradation (CUSUM)")
        
        # Check win rate
        if self._check_win_rate_degradation(metrics["win_rate"]):
            alerts.append("Win rate below 40%")
        
        # Check profit factor
        if self._check_profit_factor(metrics["profit_factor"]):
            alerts.append("Profit factor below 1.0")
        
        # Check drawdown
        if self._check_max_drawdown(metrics["max_drawdown"]):
            alerts.append("Max drawdown exceeded")
        
        # Determine status based on alert count
        if len(alerts) >= 3:
            self.current_status = "STOP_TRADING"
        elif len(alerts) >= 1:
            self.current_status = "DEGRADING"
        else:
            self.current_status = "HEALTHY"
        
        logger.info(f"Status update: {self.current_status} ({len(alerts)} alerts)")
        
        return {
            "status": self.current_status,
            "metrics": metrics,
            "alerts": alerts,
        }
    
    def get_status_color(self) -> str:
        """
        Get status color for visualization.
        
        Returns:
            Color name: 'green' / 'yellow' / 'red'
        """
        status_colors = {
            "HEALTHY": "green",
            "DEGRADING": "yellow",
            "STOP_TRADING": "red",
        }
        return status_colors.get(self.current_status, "gray")
    
    def reset(self) -> None:
        """Reset monitor state."""
        self.trade_pnls.clear()
        self.equity_curve = [0.0]
        self.current_status = "HEALTHY"
        self.sharpe_degradation_count = 0
        
        logger.info("Alpha monitor reset")


if __name__ == "__main__":
    logger.info("Testing AlphaMonitor...")
    
    monitor = AlphaMonitor(window=100)
    
    # Simulate trades
    np.random.seed(42)
    for i in range(50):
        # Win rate ~55%, avg win $500, avg loss $400
        if np.random.random() < 0.55:
            pnl = np.random.normal(500, 100)
        else:
            pnl = -np.random.normal(400, 100)
        
        monitor.add_trade(pnl)
    
    # Get status
    status = monitor.update_status()
    
    print(f"\nStatus: {status['status']}")
    print(f"Metrics:")
    for key, val in status['metrics'].items():
        if 'rate' in key or 'factor' in key or 'drawdown' in key:
            print(f"  {key}: {val:.1%}" if val != int(val) else f"  {key}: {val}")
        else:
            print(f"  {key}: {val:.2f}" if isinstance(val, float) else f"  {key}: {val}")
    
    if status['alerts']:
        print(f"Alerts: {', '.join(status['alerts'])}")
