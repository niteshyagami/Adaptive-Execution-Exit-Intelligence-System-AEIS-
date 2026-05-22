"""
MODULE 4: Adaptive Exit Engine
Core module replacing fixed stop-loss with regime-aware adaptive exits.

Implements 4 exit mechanisms:
1. Regime-Adaptive Trailing Stop (trailing ATR multiples by regime)
2. Partial Profit Ladder (scale out at +1.5R and +2.5R)
3. Order Flow Exit (liquidity deterioration signals)
4. Time-Based Stop (opportunity cost exit for directionless trades)

Output per bar: exit_signal (bool), exit_type (str), exit_fraction (float)
"""

from typing import Dict, List, Optional
from datetime import datetime
import pandas as pd
import numpy as np
from loguru import logger
import sys
sys.path.insert(0, r"C:\Users\nites\Desktop\Adaptive Execution & Exit Intelligence System (AEIS)")
import config


class AdaptiveExitEngine:
    """
    Multi-mechanism adaptive exit system.
    
    Replaces fixed stop-loss/take-profit with:
    - Regime-conditional trailing stops
    - Profit ladders for partial exits
    - Order flow exits (bid/ask deterioration)
    - Time-based stops (opportunity cost)
    
    Attributes:
        initial_risk_multiple: ATR multiple for defining R (initial risk)
        current_regime: Current market regime (0/1/2)
        position_entry_price: Entry price of current position
        position_entry_time: Bar index when position entered
        position_entry_atr: ATR value at entry (defines R)
        position_highest_high: Highest high since entry
        position_bars_held: Number of bars since entry
        pnl_at_last_target: PnL when last profit target was hit
    """
    
    def __init__(self, initial_risk_atr_multiple: float = 1.0):
        """
        Initialize AdaptiveExitEngine.
        
        Args:
            initial_risk_atr_multiple: ATR multiple for initial risk (default 1.0)
        """
        self.initial_risk_multiple = initial_risk_atr_multiple
        self.current_regime = 1  # Assume trending by default
        
        # Position tracking
        self.position_entry_price: Optional[float] = None
        self.position_entry_time: Optional[int] = None
        self.position_entry_atr: Optional[float] = None
        self.position_highest_high: Optional[float] = None
        self.position_bars_held: int = 0
        self.pnl_at_last_target: float = 0.0
        
        logger.info(f"AdaptiveExitEngine initialized: initial_risk_multiple={initial_risk_atr_multiple}")
    
    def enter_position(self, entry_price: float, current_atr: float, entry_time: int = 0) -> None:
        """
        Register a new position entry.
        
        Args:
            entry_price: Price at which position entered
            current_atr: ATR value at entry (defines R)
            entry_time: Bar index at entry (default 0)
        """
        self.position_entry_price = entry_price
        self.position_entry_atr = current_atr
        self.position_entry_time = entry_time
        self.position_highest_high = entry_price
        self.position_bars_held = 0
        self.pnl_at_last_target = 0.0
        
        logger.info(
            f"Position entered: price={entry_price:.2f}, ATR={current_atr:.4f}, "
            f"R={self.initial_risk_multiple * current_atr:.4f}"
        )
    
    def set_regime(self, regime: int) -> None:
        """
        Set current market regime.
        
        Args:
            regime: Regime code (0=mean-reverting, 1=trending, 2=crisis)
            
        Raises:
            ValueError: If regime not in [0, 1, 2]
        """
        if regime not in [0, 1, 2]:
            raise ValueError(f"regime must be 0/1/2, got {regime}")
        self.current_regime = regime
    
    def _mechanism_1_trailing_stop(
        self,
        current_price: float,
        current_atr: float,
    ) -> Optional[float]:
        """
        MECHANISM 1: Regime-Adaptive Trailing Stop
        
        - Trending: trail at 2.5 × ATR below highest high
        - Mean-reverting: trail at 1.0 × ATR
        - Crisis: trail at 0.5 × ATR
        
        Args:
            current_price: Current price
            current_atr: Current ATR value
            
        Returns:
            Stop loss price if should exit, else None
        """
        if self.position_highest_high is None or self.position_entry_atr is None:
            return None
        
        # Update highest high
        self.position_highest_high = max(self.position_highest_high, current_price)
        
        # Get trailing stop multiple based on regime
        trailing_multiple = config.EXIT_TRAILING_STOP_ATR_MULTIPLE[self.current_regime]
        
        # Calculate stop: highest high - (trailing_multiple × current ATR)
        stop_loss = self.position_highest_high - (trailing_multiple * current_atr)
        
        # Check if stopped
        if current_price < stop_loss:
            logger.debug(
                f"Mechanism 1 (Trailing Stop) triggered. "
                f"Price {current_price:.2f} < Stop {stop_loss:.2f}"
            )
            return stop_loss
        
        return None
    
    def _mechanism_2_profit_ladder(
        self,
        current_price: float,
    ) -> Optional[Tuple[float, float]]:
        """
        MECHANISM 2: Partial Profit Ladder
        
        - At +1.5R, exit 25% of position
        - At +2.5R, exit another 25%
        - Trail remaining 50% with mechanism 1
        
        Args:
            current_price: Current price
            
        Returns:
            Tuple of (profit_target, exit_fraction) if target hit, else None
        """
        if self.position_entry_price is None or self.position_entry_atr is None:
            return None
        
        R = self.initial_risk_multiple * self.position_entry_atr
        profit_pct = (current_price - self.position_entry_price) / self.position_entry_price
        
        # Check each profit target
        for target_key, target_config in config.EXIT_PROFIT_TARGETS.items():
            r_multiple = target_config["r_multiple"]
            exit_fraction = target_config["exit_fraction"]
            
            target_pnl = r_multiple * R
            target_price = self.position_entry_price + target_pnl
            
            # If profit target reached and we haven't already exited at this level
            if current_price >= target_price and profit_pct > (r_multiple - 1) * 100:
                logger.debug(
                    f"Mechanism 2 (Profit Ladder) triggered at {r_multiple}R. "
                    f"Exiting {exit_fraction:.0%} of position."
                )
                self.pnl_at_last_target = target_pnl
                return (target_price, exit_fraction)
        
        return None
    
    def _mechanism_3_order_flow_exit(
        self,
        bid_size: Optional[int] = None,
        ask_size: Optional[int] = None,
        spread: Optional[float] = None,
        historical_spread_mean: Optional[float] = None,
    ) -> Optional[float]:
        """
        MECHANISM 3: Order Flow Exit (Liquidity Deterioration)
        
        - If bid-ask spread > 2× its 20-bar average AND price near target: exit
        - If bid size drops below 30% of 20-bar average on long: reduce 50%
        
        Args:
            bid_size: Current bid size (contracts)
            ask_size: Current ask size (contracts)
            spread: Current bid-ask spread
            historical_spread_mean: 20-bar average spread
            
        Returns:
            Exit fraction (0.5 or 1.0) if condition met, else None
        """
        if None in [bid_size, ask_size, spread, historical_spread_mean]:
            return None
        
        # Check spread widening
        if historical_spread_mean > 0:
            spread_ratio = spread / historical_spread_mean
            if spread_ratio > config.EXIT_SPREAD_MULTIPLIER:
                logger.debug(
                    f"Mechanism 3 (Order Flow) triggered: spread widened "
                    f"({spread_ratio:.2f}x vs {config.EXIT_SPREAD_MULTIPLIER}x threshold)"
                )
                return 1.0  # Exit full position
        
        # Check bid size deterioration (simplified: 30% threshold)
        if bid_size < config.EXIT_BID_SIZE_THRESHOLD * 100:  # Rough estimate
            logger.debug(f"Mechanism 3 (Order Flow) triggered: bid size too small")
            return 0.5  # Reduce by 50%
        
        return None
    
    def _mechanism_4_time_based_stop(
        self,
        current_price: float,
    ) -> Optional[float]:
        """
        MECHANISM 4: Time-Based Stop (Opportunity Cost)
        
        Exit if position held > N bars with PnL between -0.5R and +0.5R.
        N is regime-dependent:
        - Trending: 20 bars
        - Mean-reverting: 8 bars
        - Crisis: 4 bars
        
        Args:
            current_price: Current price
            
        Returns:
            Exit price if condition met, else None
        """
        if self.position_entry_price is None or self.position_entry_atr is None:
            return None
        
        R = self.initial_risk_multiple * self.position_entry_atr
        pnl = current_price - self.position_entry_price
        
        # Get time threshold based on regime
        max_bars = config.EXIT_TIME_STOP_BARS[self.current_regime]
        progress_band = config.EXIT_PNL_PROGRESS_BAND * R
        
        # Check if held too long with no progress
        if (self.position_bars_held > max_bars and 
            -progress_band < pnl < progress_band):
            logger.debug(
                f"Mechanism 4 (Time-Based Stop) triggered. "
                f"Held {self.position_bars_held} bars with PnL={pnl:.2f} (±{progress_band:.2f})"
            )
            return current_price
        
        return None
    
    def compute(
        self,
        current_price: float,
        current_atr: float,
        bid_size: Optional[int] = None,
        ask_size: Optional[int] = None,
        spread: Optional[float] = None,
        historical_spread_mean: Optional[float] = None,
    ) -> Dict:
        """
        Compute exit signal for current bar.
        
        Checks all 4 mechanisms and returns exit decision.
        
        Args:
            current_price: Current price
            current_atr: Current ATR
            bid_size: Current bid size (optional for mechanism 3)
            ask_size: Current ask size (optional for mechanism 3)
            spread: Current spread (optional for mechanism 3)
            historical_spread_mean: Historical mean spread (optional)
            
        Returns:
            Dict with:
                - exit_signal: True if should exit, False otherwise
                - exit_type: Mechanism name ("trailing_stop", "profit_ladder", etc.)
                - exit_fraction: Fraction of position to exit (0-1)
                - exit_price: Price at which exit triggered
        """
        result = {
            "exit_signal": False,
            "exit_type": None,
            "exit_fraction": 0.0,
            "exit_price": None,
        }
        
        if self.position_entry_price is None:
            return result  # No position
        
        self.position_bars_held += 1
        
        # Check mechanisms in priority order
        
        # Mechanism 2 (Profit Ladder) - highest priority
        ladder_result = self._mechanism_2_profit_ladder(current_price)
        if ladder_result:
            target_price, exit_fraction = ladder_result
            result["exit_signal"] = True
            result["exit_type"] = "profit_ladder"
            result["exit_fraction"] = exit_fraction
            result["exit_price"] = target_price
            return result
        
        # Mechanism 3 (Order Flow) - high priority
        flow_result = self._mechanism_3_order_flow_exit(
            bid_size, ask_size, spread, historical_spread_mean
        )
        if flow_result:
            result["exit_signal"] = True
            result["exit_type"] = "order_flow"
            result["exit_fraction"] = flow_result
            result["exit_price"] = current_price
            return result
        
        # Mechanism 4 (Time-Based Stop) - medium priority
        if config.EXIT_TIME_STOP_ENABLED:
            time_result = self._mechanism_4_time_based_stop(current_price)
            if time_result:
                result["exit_signal"] = True
                result["exit_type"] = "time_based_stop"
                result["exit_fraction"] = 1.0
                result["exit_price"] = time_result
                return result
        
        # Mechanism 1 (Trailing Stop) - always checked, lowest priority
        stop_result = self._mechanism_1_trailing_stop(current_price, current_atr)
        if stop_result:
            result["exit_signal"] = True
            result["exit_type"] = "trailing_stop"
            result["exit_fraction"] = 1.0
            result["exit_price"] = stop_result
            return result
        
        return result
    
    def reset_position(self) -> None:
        """Reset position state (called when position fully closed)."""
        self.position_entry_price = None
        self.position_entry_atr = None
        self.position_entry_time = None
        self.position_highest_high = None
        self.position_bars_held = 0
        self.pnl_at_last_target = 0.0
        
        logger.debug("Position reset")


if __name__ == "__main__":
    logger.info("Testing AdaptiveExitEngine...")
    
    # Test scenario: long trade in trending market
    engine = AdaptiveExitEngine(initial_risk_atr_multiple=1.0)
    engine.set_regime(1)  # Trending
    engine.enter_position(entry_price=100.0, current_atr=2.0, entry_time=0)
    
    # Simulate bar-by-bar price movement
    prices = [100.0, 101.5, 102.0, 103.5, 105.0, 104.5, 106.0, 107.5]
    atrs = [2.0, 2.1, 2.05, 2.2, 2.3, 2.15, 2.25, 2.4]
    
    for i, (p, a) in enumerate(zip(prices, atrs)):
        result = engine.compute(current_price=p, current_atr=a)
        print(f"Bar {i}: Price={p:.2f}, ATR={a:.2f}, "
              f"Exit={result['exit_signal']}, Type={result['exit_type']}, "
              f"Fraction={result['exit_fraction']:.1%}")
        
        if result["exit_signal"]:
            engine.reset_position()
            break
