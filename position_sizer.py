"""
MODULE 5: Position Sizer
Regime-conditional fractional Kelly criterion for position sizing.

Formula:
- Kelly Fraction: f* = edge / variance
  where edge = win_rate × avg_win - loss_rate × avg_loss
        variance = std dev of returns over rolling window

- Kelly Multiplier by regime:
  Trending: 0.5 × Kelly (half Kelly, conservative)
  Mean-reverting: 0.25 × Kelly
  Crisis: 0.1 × Kelly (survival mode)

- Hard caps: Never risk more than 2% of portfolio per trade
"""

from typing import Dict, Optional
import pandas as pd
import numpy as np
from loguru import logger
import sys
sys.path.insert(0, r"C:\Users\nites\Desktop\Adaptive Execution & Exit Intelligence System (AEIS)")
import config


class PositionSizer:
    """
    Fractional Kelly criterion for position sizing.
    
    Computes position size based on:
    - Rolling win rate and profit factor (last 50 trades)
    - Market regime
    - Portfolio risk limit
    
    Attributes:
        portfolio_value: Current portfolio equity
        max_risk_pct: Maximum risk per trade as % of portfolio (hard cap)
        trade_history: List of recent trade returns
        kelly_multiplier: Regime-based multiplier for Kelly fraction
    """
    
    def __init__(self, portfolio_value: float, max_risk_per_trade: float = 0.02):
        """
        Initialize PositionSizer.
        
        Args:
            portfolio_value: Current portfolio value in dollars
            max_risk_per_trade: Hard cap on risk per trade (default 0.02 = 2%)
            
        Raises:
            ValueError: If portfolio_value <= 0 or max_risk_per_trade not in (0, 1)
        """
        if portfolio_value <= 0:
            raise ValueError(f"portfolio_value must be > 0, got {portfolio_value}")
        if not 0 < max_risk_per_trade < 1:
            raise ValueError(f"max_risk_per_trade must be in (0, 1), got {max_risk_per_trade}")
        
        self.portfolio_value = portfolio_value
        self.max_risk_pct = max_risk_per_trade
        self.trade_history: List[float] = []  # Returns from recent closed trades
        
        logger.info(
            f"PositionSizer initialized: portfolio={portfolio_value:.0f}, "
            f"max_risk_pct={max_risk_per_trade:.1%}"
        )
    
    def update_portfolio_value(self, new_value: float) -> None:
        """
        Update portfolio value (after trade close).
        
        Args:
            new_value: New portfolio equity
        """
        self.portfolio_value = new_value
        logger.debug(f"Portfolio value updated: {new_value:.0f}")
    
    def add_trade_result(self, pnl_dollars: float, initial_risk_dollars: float) -> None:
        """
        Record a closed trade result.
        
        Args:
            pnl_dollars: Profit/loss in dollars
            initial_risk_dollars: Initial risk for the trade (ATR × position_size)
        """
        if initial_risk_dollars <= 0:
            logger.warning(f"Invalid initial_risk_dollars: {initial_risk_dollars}")
            return
        
        # Store return as ratio: PnL / Initial Risk
        trade_return = pnl_dollars / initial_risk_dollars
        self.trade_history.append(trade_return)
        
        # Keep rolling window of last N trades
        lookback = config.POSITION_SIZER_LOOKBACK_TRADES
        if len(self.trade_history) > lookback:
            self.trade_history = self.trade_history[-lookback:]
        
        logger.debug(f"Trade recorded: PnL={pnl_dollars:.0f}, Return={trade_return:.2f}R")
    
    def _compute_kelly_fraction(self) -> float:
        """
        Compute Kelly fraction from trade history.
        
        Formula: f* = (p × b - q) / b
        where:
            p = win rate
            q = loss rate (1 - p)
            b = avg win / avg loss
        
        Alternative (used here):
            f* = edge / variance
        
        Returns:
            Kelly fraction (typically 0-0.5), or 0.0 if insufficient history
        """
        if len(self.trade_history) < 10:
            logger.debug(f"Insufficient trade history ({len(self.trade_history)} trades)")
            return 0.0
        
        trade_array = np.array(self.trade_history)
        
        # Wins: returns > 0
        wins = trade_array[trade_array > 0]
        losses = trade_array[trade_array <= 0]
        
        if len(wins) == 0 or len(losses) == 0:
            logger.debug("No wins or no losses in history")
            return 0.0
        
        win_rate = len(wins) / len(trade_array)
        loss_rate = 1 - win_rate
        
        avg_win = np.mean(wins)
        avg_loss = np.mean(losses)
        
        # Kelly: f* = (p × b - q) / b
        # where b = avg_win / abs(avg_loss)
        if avg_loss == 0:
            return 0.0
        
        b = avg_win / abs(avg_loss)
        kelly = (win_rate * b - loss_rate) / b
        
        # Clamp to reasonable range
        kelly = np.clip(kelly, 0.0, 0.25)
        
        logger.debug(
            f"Kelly calculation: win_rate={win_rate:.1%}, "
            f"avg_win={avg_win:.2f}R, avg_loss={avg_loss:.2f}R, "
            f"kelly_fraction={kelly:.4f}"
        )
        
        return kelly
    
    def compute_position_size(
        self,
        entry_price: float,
        initial_risk_atr: float,
        regime: int = 1,
    ) -> Dict:
        """
        Compute position size for a new trade.
        
        Args:
            entry_price: Entry price per share/contract
            initial_risk_atr: ATR value at entry (defines R = initial_risk_multiple × ATR)
            regime: Current regime (0=mean-rev, 1=trending, 2=crisis)
            
        Returns:
            Dict with:
                - position_size_shares: Number of shares to buy (int)
                - risk_amount_dollars: Dollar risk for this trade
                - kelly_fraction: Raw Kelly fraction used
                - kelly_multiplier: Regime-based multiplier applied
                - position_size_pct_portfolio: Position size as % of portfolio
        
        Raises:
            ValueError: If inputs invalid
        """
        if entry_price <= 0:
            raise ValueError(f"entry_price must be > 0, got {entry_price}")
        if initial_risk_atr <= 0:
            raise ValueError(f"initial_risk_atr must be > 0, got {initial_risk_atr}")
        if regime not in [0, 1, 2]:
            raise ValueError(f"regime must be 0/1/2, got {regime}")
        
        # Compute Kelly fraction
        kelly_fraction = self._compute_kelly_fraction()
        
        # Apply regime-based multiplier
        regime_multiplier = config.POSITION_SIZER_KELLY_MULTIPLIER[regime]
        adjusted_kelly = kelly_fraction * regime_multiplier
        
        # Maximum position size from Kelly
        # Position_size = (adjusted_kelly × portfolio) / risk_per_share
        risk_per_share = config.EXIT_INITIAL_RISK_ATR_MULTIPLE * initial_risk_atr
        
        if risk_per_share == 0:
            risk_per_share = 1e-10
        
        position_from_kelly = (adjusted_kelly * self.portfolio_value) / risk_per_share
        
        # Apply hard cap: max risk is 2% of portfolio
        max_risk_dollars = self.max_risk_pct * self.portfolio_value
        max_position_size = max_risk_dollars / risk_per_share
        
        # Take minimum of Kelly and hard cap
        position_size = int(np.minimum(position_from_kelly, max_position_size))
        
        # Ensure minimum position size
        position_size = max(position_size, 1)
        
        # Compute actual risk
        risk_amount = position_size * risk_per_share
        position_pct = (position_size * entry_price) / self.portfolio_value
        
        result = {
            "position_size_shares": position_size,
            "risk_amount_dollars": risk_amount,
            "kelly_fraction": kelly_fraction,
            "kelly_multiplier": regime_multiplier,
            "position_size_pct_portfolio": position_pct,
        }
        
        regime_names = {0: "Mean-Reverting", 1: "Trending", 2: "Crisis"}
        logger.info(
            f"Position sizing ({regime_names[regime]}): "
            f"shares={position_size}, risk=${risk_amount:.0f}, "
            f"kelly={kelly_fraction:.4f} × {regime_multiplier} = {adjusted_kelly:.4f}"
        )
        
        return result
    
    def estimate_position_size(
        self,
        entry_price: float,
        portfolio_value: Optional[float] = None,
        risk_pct: float = 0.02,
    ) -> int:
        """
        Quick estimate of position size (without Kelly).
        
        Uses simple: position_size = (risk_pct × portfolio) / (ATR multiple × price)
        
        Args:
            entry_price: Entry price
            portfolio_value: Portfolio value (uses self.portfolio_value if None)
            risk_pct: Risk as % of portfolio (default 2%)
            
        Returns:
            Estimated position size in shares
        """
        pv = portfolio_value if portfolio_value else self.portfolio_value
        risk_dollars = risk_pct * pv
        
        # Assume 1 ATR risk per trade
        avg_atr = 0.02 * entry_price  # Rough estimate: 2% of price
        position = int(risk_dollars / avg_atr / entry_price)
        
        return max(position, 1)


if __name__ == "__main__":
    logger.info("Testing PositionSizer...")
    
    sizer = PositionSizer(portfolio_value=100_000, max_risk_per_trade=0.02)
    
    # Simulate trade history
    trades = [0.5, 1.0, -0.3, 0.8, -0.5, 0.6, 1.2, 0.9, -0.2, 0.7]
    for i, pnl_r in enumerate(trades):
        pnl_dollars = pnl_r * 1000  # Assuming 1000 initial risk
        sizer.add_trade_result(pnl_dollars, 1000)
    
    # Compute position size
    entry_price = 150.0
    atr = 2.5
    
    for regime in [0, 1, 2]:
        result = sizer.compute_position_size(entry_price, atr, regime)
        regime_names = {0: "Mean-Rev", 1: "Trending", 2: "Crisis"}
        print(f"\n{regime_names[regime]}:")
        print(f"  Position size: {result['position_size_shares']} shares")
        print(f"  Risk amount: ${result['risk_amount_dollars']:.0f}")
        print(f"  Kelly: {result['kelly_fraction']:.4f} × {result['kelly_multiplier']} "
              f"= {result['kelly_fraction'] * result['kelly_multiplier']:.4f}")
