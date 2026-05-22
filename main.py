"""
MODULE 9: Main Orchestration
Entry point and orchestration for AEIS system.

Two run modes:
1. Backtest: python main.py --mode backtest --symbol AAPL --start 2022-01-01 --end 2024-12-31
2. Live: python main.py --mode live --symbol AAPL

Features:
- Command-line argument parsing
- Logging to aeis.log
- Trade log CSV export
- Strategy configuration management
- Error handling and recovery
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from loguru import logger

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from modules.data_feed import DataFeed
from modules.regime_detector import RegimeDetector
from modules.signal_generator import SignalGenerator
from modules.adaptive_exit_engine import AdaptiveExitEngine
from modules.position_sizer import PositionSizer
from modules.alpha_monitor import AlphaMonitor
from modules.backtester import Backtester
from modules.dashboard import AEISDashboard


# Configure logging
logger.remove()  # Remove default handler
logger.add(
    config.LOG_FILE,
    format=config.LOG_FORMAT,
    level=config.LOG_LEVEL,
    rotation="500 MB",
    retention="7 days",
)
logger.add(
    sys.stdout,
    format="<level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> | <level>{message}</level>",
    level=config.LOG_LEVEL,
)

logger.info("=" * 80)
logger.info("AEIS (Adaptive Execution & Exit Intelligence System) Starting")
logger.info("=" * 80)


class AEISOrchestrator:
    """
    Main orchestration engine for AEIS.
    
    Coordinates all modules for backtest or live trading.
    """
    
    def __init__(self):
        """Initialize orchestrator."""
        self.data_feed: Optional[DataFeed] = None
        self.regime_detector: Optional[RegimeDetector] = None
        self.signal_generator: Optional[SignalGenerator] = None
        self.position_sizer: Optional[PositionSizer] = None
        self.alpha_monitor: Optional[AlphaMonitor] = None
        self.backtester: Optional[Backtester] = None
        self.dashboard: Optional[AEISDashboard] = None
        
        logger.info("AEISOrchestrator initialized")
    
    def run_backtest(
        self,
        symbol: str = "AAPL",
        start_date: str = "2022-01-01",
        end_date: str = "2024-12-31",
    ) -> Dict:
        """
        Run backtest mode.
        
        Args:
            symbol: Ticker symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            
        Returns:
            Results dict with backtest metrics
        """
        logger.info(f"Starting BACKTEST mode: {symbol} {start_date} to {end_date}")
        
        try:
            # 1. Load data
            logger.info("1. Loading historical data...")
            self.data_feed = DataFeed(
                symbols=[symbol],
                source="yfinance",
                window=config.DATA_WINDOW_SIZE,
            )
            
            data = self.data_feed.fetch_historical_data(
                symbol,
                start_date=start_date,
                end_date=end_date,
                timeframe="1d",
            )
            
            logger.info(f"   Loaded {len(data)} bars for {symbol}")
            
            # 2. Train regime detector
            logger.info("2. Training regime detector...")
            self.regime_detector = RegimeDetector(n_states=3)
            train_bars = data.iloc[:400]
            self.regime_detector.fit(train_bars)
            logger.info("   Regime detector trained (3-state HMM)")
            
            # 3. Train signal generator
            logger.info("3. Training signal generator...")
            self.signal_generator = SignalGenerator(model_type="xgboost")
            self.signal_generator.fit(data, regime=1)  # Assume trending for training
            logger.info("   Signal generator trained (XGBoost)")
            
            # 4. Run backtest with both modes
            logger.info("4. Running backtest with both exit strategies...")
            self.backtester = Backtester(data)
            
            results_fixed = self.backtester.backtest_mode_a_fixed_stops()
            results_adaptive = self.backtester.backtest_mode_b_adaptive_exits(
                regime_detector=self.regime_detector,
                signal_generator=self.signal_generator,
            )
            
            # 5. Create dashboard
            logger.info("5. Creating dashboard...")
            combined_results = {
                "fixed_stops": results_fixed,
                "adaptive_exits": results_adaptive,
            }
            self.dashboard = AEISDashboard(
                backtest_results=combined_results,
                live_mode=False,
            )
            
            # 6. Save trade log
            logger.info("6. Saving trade log...")
            self._save_trade_log(self.backtester.trades, symbol)
            
            # Print summary
            self._print_backtest_summary(results_fixed, results_adaptive)
            
            return combined_results
            
        except Exception as e:
            logger.error(f"Backtest failed: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def run_live(self, symbol: str = "AAPL") -> None:
        """
        Run live trading mode (paper trading via Alpaca).
        
        Args:
            symbol: Ticker symbol to trade
        """
        if not config.LIVE_TRADING_ENABLED:
            logger.error(
                "Live trading not enabled in config. "
                "Set LIVE_TRADING_ENABLED=True to proceed."
            )
            return
        
        logger.warning("LIVE TRADING MODE - BE CAREFUL!")
        logger.info(f"Starting LIVE mode for {symbol}")
        
        try:
            # 1. Initialize data feed (Alpaca)
            logger.info("1. Connecting to Alpaca...")
            self.data_feed = DataFeed(
                symbols=[symbol],
                source="alpaca",
                window=config.DATA_WINDOW_SIZE,
            )
            logger.info("   Connected to Alpaca Markets API (paper trading)")
            
            # 2. Load pre-trained models or train on recent data
            logger.info("2. Loading pre-trained models...")
            self.regime_detector = RegimeDetector(n_states=3)
            self.signal_generator = SignalGenerator()
            self.position_sizer = PositionSizer(portfolio_value=config.PORTFOLIO_VALUE)
            self.alpha_monitor = AlphaMonitor(window=100)
            
            logger.info("   Models initialized (you should pre-train these)")
            
            # 3. Initialize trading components
            exit_engine = AdaptiveExitEngine()
            
            logger.info("3. Starting live trading loop (NOT IMPLEMENTED - example only)...")
            logger.warning("   Live mode requires Alpaca credentials and would execute real trades")
            logger.warning("   This is a template - implement real bar streaming here")
            
            # Placeholder: In real implementation, would:
            # - Stream bars from Alpaca
            # - Compute regime + signals on each bar
            # - Execute entries/exits
            # - Track trades and metrics
            # - Update dashboard
            
        except Exception as e:
            logger.error(f"Live trading failed: {e}")
            raise
    
    def _save_trade_log(self, trades: List[Dict], symbol: str) -> None:
        """
        Save trade log to CSV.
        
        Args:
            trades: List of trade dicts
            symbol: Ticker symbol
        """
        if not trades:
            logger.warning("No trades to save")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d")
        filename = config.RESULTS_DIR / f"trades_{symbol}_{timestamp}.csv"
        
        df = pd.DataFrame(trades)
        df.to_csv(filename, index=False)
        
        logger.info(f"Trade log saved: {filename}")
    
    def _print_backtest_summary(self, results_a: Dict, results_b: Dict) -> None:
        """Print backtest summary."""
        logger.info("\n" + "=" * 80)
        logger.info("BACKTEST SUMMARY")
        logger.info("=" * 80)
        
        logger.info("\nMODE A: Fixed Stops (-2% SL, +4% TP)")
        logger.info("-" * 40)
        for key, val in results_a.items():
            if isinstance(val, float):
                logger.info(f"  {key:.<30} {val:>10.2%}")
            else:
                logger.info(f"  {key:.<30} {val:>10}")
        
        logger.info("\nMODE B: Adaptive Exits (AEIS)")
        logger.info("-" * 40)
        for key, val in results_b.items():
            if isinstance(val, float):
                logger.info(f"  {key:.<30} {val:>10.2%}")
            else:
                logger.info(f"  {key:.<30} {val:>10}")
        
        # Calculate improvement
        if "total_return" in results_a and "total_return" in results_b:
            improvement = (results_b["total_return"] - results_a["total_return"]) / results_a["total_return"]
            logger.info("\n" + "=" * 80)
            logger.info(f"IMPROVEMENT (Adaptive vs Fixed): {improvement:+.2%}")
            logger.info("=" * 80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Adaptive Execution & Exit Intelligence System (AEIS)"
    )
    
    parser.add_argument(
        "--mode",
        choices=["backtest", "live"],
        default="backtest",
        help="Run mode: backtest or live",
    )
    
    parser.add_argument(
        "--symbol",
        default="AAPL",
        help="Ticker symbol to trade (default: AAPL)",
    )
    
    parser.add_argument(
        "--start",
        default="2022-01-01",
        help="Backtest start date YYYY-MM-DD (default: 2022-01-01)",
    )
    
    parser.add_argument(
        "--end",
        default="2024-12-31",
        help="Backtest end date YYYY-MM-DD (default: 2024-12-31)",
    )
    
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch dashboard after backtest",
    )
    
    args = parser.parse_args()
    
    # Initialize orchestrator
    orchestrator = AEISOrchestrator()
    
    # Run requested mode
    if args.mode == "backtest":
        try:
            results = orchestrator.run_backtest(
                symbol=args.symbol,
                start_date=args.start,
                end_date=args.end,
            )
            
            if args.dashboard and orchestrator.dashboard:
                logger.info("Launching dashboard...")
                try:
                    orchestrator.dashboard.run(debug=config.DASHBOARD_DEBUG, port=config.DASHBOARD_PORT)
                except Exception as e:
                    logger.warning(f"Dashboard launch failed: {e}")
            else:
                logger.info("\nBacktest complete. To view dashboard, run with --dashboard flag")
            
        except Exception as e:
            logger.error(f"Backtest failed: {e}")
            sys.exit(1)
    
    elif args.mode == "live":
        try:
            orchestrator.run_live(symbol=args.symbol)
        except Exception as e:
            logger.error(f"Live trading failed: {e}")
            sys.exit(1)
    
    logger.info("AEIS completed successfully")


if __name__ == "__main__":
    main()
