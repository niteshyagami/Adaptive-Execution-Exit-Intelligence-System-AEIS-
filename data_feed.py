"""
MODULE 1: Data Feed
Real-time data streaming from Alpaca Markets API with fallback to yfinance.
Maintains rolling window of OHLCV bars + Level 1 order book data.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from loguru import logger
import sys
sys.path.insert(0, r"C:\Users\nites\Desktop\Adaptive Execution & Exit Intelligence System (AEIS)")
import config

# Import data sources based on config
try:
    from alpaca.data.live import StockDataStream
    from alpaca.data.requests import StockLatestQuoteRequest, StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False
    logger.warning("Alpaca library not installed. Will use yfinance fallback.")

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    logger.error("yfinance not available. Cannot fetch historical data.")


class DataFeed:
    """
    Real-time and historical OHLCV data provider.
    
    Supports:
    - Live streaming via Alpaca (1-minute bars + Level 1 quotes)
    - Fallback to yfinance for backtesting
    - Configurable rolling window of bars
    - Level 1 order book data (bid/ask, sizes, spread)
    
    Attributes:
        symbols: List of ticker symbols to track
        source: 'alpaca' or 'yfinance'
        window_size: Number of bars to keep in rolling window
        bars_df: DataFrame with OHLCV data (index: timestamp, columns: OHLCV + meta)
        quotes_df: DataFrame with L1 quotes (bid, ask, bid_size, ask_size, spread)
    """
    
    def __init__(
        self,
        symbols: List[str],
        source: str = "alpaca",
        window: int = 500,
    ):
        """
        Initialize DataFeed.
        
        Args:
            symbols: List of ticker symbols (e.g., ["AAPL", "MSFT"])
            source: 'alpaca' or 'yfinance'
            window: Rolling window size for bars in memory
            
        Raises:
            ValueError: If source not supported or symbols empty
        """
        if not symbols:
            raise ValueError("symbols list cannot be empty")
        if source not in ["alpaca", "yfinance"]:
            raise ValueError(f"source must be 'alpaca' or 'yfinance', got {source}")
        
        self.symbols = symbols
        self.source = source
        self.window_size = window
        self.bars_df: Dict[str, pd.DataFrame] = {sym: pd.DataFrame() for sym in symbols}
        self.quotes_df: Dict[str, pd.DataFrame] = {sym: pd.DataFrame() for sym in symbols}
        
        logger.info(f"DataFeed initialized: symbols={symbols}, source={source}, window={window}")
        
        # Initialize source-specific components
        if source == "alpaca":
            if not ALPACA_AVAILABLE:
                raise RuntimeError("Alpaca library not installed. Install with: pip install alpaca-trade-api")
            self._init_alpaca()
        elif source == "yfinance":
            if not YFINANCE_AVAILABLE:
                raise RuntimeError("yfinance not installed. Install with: pip install yfinance")
            self._init_yfinance()
    
    def _init_alpaca(self) -> None:
        """Initialize Alpaca API client."""
        logger.debug("Initializing Alpaca data feed...")
        try:
            from alpaca_trade_api import REST
            self.alpaca_client = REST(
                base_url=config.ALPACA_BASE_URL,
                api_key=config.ALPACA_API_KEY,
                secret_key=config.ALPACA_SECRET_KEY,
            )
            logger.info("Alpaca REST client initialized")
        except Exception as e:
            logger.error(f"Failed to initialize Alpaca client: {e}")
            raise
    
    def _init_yfinance(self) -> None:
        """Initialize yfinance data source."""
        logger.debug("Initializing yfinance data feed...")
        # yfinance is module-level, no per-instance init needed
        logger.info("yfinance ready")
    
    def fetch_historical_data(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        timeframe: str = "1m",
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV data.
        
        Args:
            symbol: Ticker symbol
            start_date: ISO format start date (YYYY-MM-DD)
            end_date: ISO format end date (YYYY-MM-DD)
            timeframe: '1m', '5m', '1h', '1d', etc.
            
        Returns:
            DataFrame with columns: [open, high, low, close, volume]
            
        Raises:
            RuntimeError: If fetch fails
        """
        logger.info(f"Fetching historical data: {symbol} {start_date} to {end_date}")
        
        try:
            if self.source == "alpaca":
                return self._fetch_alpaca_bars(symbol, start_date, end_date, timeframe)
            else:
                return self._fetch_yfinance_bars(symbol, start_date, end_date, timeframe)
        except Exception as e:
            logger.error(f"Failed to fetch historical data for {symbol}: {e}")
            raise
    
    def _fetch_alpaca_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        timeframe: str = "1m",
    ) -> pd.DataFrame:
        """
        Fetch bars from Alpaca API.
        
        Args:
            symbol: Ticker symbol
            start_date: ISO format start date
            end_date: ISO format end date
            timeframe: '1m', '5m', '1h', '1d'
            
        Returns:
            DataFrame with OHLCV data
        """
        logger.debug(f"Fetching Alpaca bars for {symbol}...")
        
        try:
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame
            
            # Map timeframe string to TimeFrame enum
            tf_map = {
                "1m": TimeFrame.Minute,
                "5m": TimeFrame.FiveMin,
                "15m": TimeFrame.FifteenMin,
                "1h": TimeFrame.Hour,
                "1d": TimeFrame.Day,
            }
            
            if timeframe not in tf_map:
                raise ValueError(f"Unsupported timeframe: {timeframe}")
            
            request = StockBarsRequest(
                symbol_or_symbols=[symbol],
                timeframe=tf_map[timeframe],
                start=start_date,
                end=end_date,
                limit=10000,
            )
            
            bars = self.alpaca_client.get_stock_bars(request)
            
            # Convert to DataFrame
            if bars:
                df = bars.df
                df.columns = df.columns.str.lower()
                logger.info(f"Fetched {len(df)} bars for {symbol} from Alpaca")
                return df
            else:
                logger.warning(f"No data returned from Alpaca for {symbol}")
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Alpaca fetch failed: {e}. Falling back to yfinance...")
            return self._fetch_yfinance_bars(symbol, start_date, end_date, timeframe)
    
    def _fetch_yfinance_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        timeframe: str = "1m",
    ) -> pd.DataFrame:
        """
        Fetch bars from yfinance.
        
        Args:
            symbol: Ticker symbol
            start_date: ISO format start date
            end_date: ISO format end date
            timeframe: '1m', '5m', '15m', '1h', '1d'
            
        Returns:
            DataFrame with OHLCV data
        """
        logger.debug(f"Fetching yfinance bars for {symbol}...")
        
        # Map timeframe to yfinance interval
        tf_map = {
            "1m": "1m",
            "5m": "5m",
            "15m": "15m",
            "1h": "1h",
            "1d": "1d",
        }
        
        if timeframe not in tf_map:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        
        try:
            df = yf.download(
                symbol,
                start=start_date,
                end=end_date,
                interval=tf_map[timeframe],
                progress=False,
            )
            
            if df.empty:
                logger.warning(f"No data from yfinance for {symbol}")
                return pd.DataFrame()
            
            # Normalize column names
            df.columns = df.columns.str.lower()
            logger.info(f"Fetched {len(df)} bars for {symbol} from yfinance")
            return df
            
        except Exception as e:
            logger.error(f"yfinance fetch failed: {e}")
            raise
    
    def fetch_latest_quote(self, symbol: str) -> Optional[Dict]:
        """
        Fetch latest Level 1 quote (bid/ask) for a symbol.
        
        Args:
            symbol: Ticker symbol
            
        Returns:
            Dict with: {bid, ask, bid_size, ask_size, spread, spread_pct}
            or None if fetch fails
        """
        logger.debug(f"Fetching latest quote for {symbol}...")
        
        if self.source != "alpaca":
            logger.warning("Live quotes only available from Alpaca. Use backtester for yfinance data.")
            return None
        
        try:
            from alpaca.data.requests import StockLatestQuoteRequest
            
            request = StockLatestQuoteRequest(symbol_or_symbols=[symbol])
            quote = self.alpaca_client.get_stock_latest_quote(request)
            
            if quote and symbol in quote:
                q = quote[symbol]
                bid = float(q.bid_price)
                ask = float(q.ask_price)
                spread = ask - bid
                spread_pct = (spread / bid) * 100 if bid > 0 else 0
                
                quote_data = {
                    "bid": bid,
                    "ask": ask,
                    "bid_size": int(q.bid_size),
                    "ask_size": int(q.ask_size),
                    "spread": spread,
                    "spread_pct": spread_pct,
                    "timestamp": datetime.utcnow(),
                }
                
                logger.debug(f"Quote for {symbol}: bid={bid}, ask={ask}, spread_pct={spread_pct:.4f}%")
                return quote_data
            else:
                logger.warning(f"No quote data for {symbol}")
                return None
                
        except Exception as e:
            logger.error(f"Failed to fetch quote for {symbol}: {e}")
            return None
    
    def add_bar(self, symbol: str, bar: Dict) -> None:
        """
        Add a new bar to the rolling window for a symbol.
        
        Args:
            symbol: Ticker symbol
            bar: Dict with {timestamp, open, high, low, close, volume}
            
        Raises:
            ValueError: If required fields missing
        """
        required_fields = {"timestamp", "open", "high", "low", "close", "volume"}
        if not required_fields.issubset(bar.keys()):
            raise ValueError(f"Bar must contain {required_fields}, got {bar.keys()}")
        
        # Create DataFrame row
        bar_df = pd.DataFrame([bar])
        bar_df["timestamp"] = pd.to_datetime(bar_df["timestamp"])
        bar_df.set_index("timestamp", inplace=True)
        
        # Append to rolling window
        if self.bars_df[symbol].empty:
            self.bars_df[symbol] = bar_df
        else:
            self.bars_df[symbol] = pd.concat([self.bars_df[symbol], bar_df])
        
        # Keep rolling window
        if len(self.bars_df[symbol]) > self.window_size:
            self.bars_df[symbol] = self.bars_df[symbol].iloc[-self.window_size:]
        
        logger.debug(f"Bar added for {symbol}: close={bar['close']}, volume={bar['volume']}")
    
    def get_bars(self, symbol: str, n_bars: Optional[int] = None) -> pd.DataFrame:
        """
        Get bars for a symbol from the rolling window.
        
        Args:
            symbol: Ticker symbol
            n_bars: Number of most recent bars to return (None = all)
            
        Returns:
            DataFrame with OHLCV data
            
        Raises:
            ValueError: If symbol not initialized or no data
        """
        if symbol not in self.bars_df:
            raise ValueError(f"Symbol {symbol} not in DataFeed")
        
        df = self.bars_df[symbol]
        
        if df.empty:
            raise ValueError(f"No bars available for {symbol}")
        
        if n_bars is not None and n_bars > 0:
            return df.tail(n_bars)
        
        return df
    
    def get_current_bar(self, symbol: str) -> Optional[pd.Series]:
        """
        Get the most recent bar for a symbol.
        
        Args:
            symbol: Ticker symbol
            
        Returns:
            Series with latest bar data, or None if no bars
        """
        if symbol not in self.bars_df or self.bars_df[symbol].empty:
            return None
        
        return self.bars_df[symbol].iloc[-1]
    
    def get_bars_count(self, symbol: str) -> int:
        """Get number of bars currently in rolling window."""
        return len(self.bars_df[symbol])
    
    def is_ready(self, symbol: str, min_bars: int = 50) -> bool:
        """
        Check if enough bars loaded to start trading.
        
        Args:
            symbol: Ticker symbol
            min_bars: Minimum bars required
            
        Returns:
            True if bars_count >= min_bars
        """
        return self.get_bars_count(symbol) >= min_bars


if __name__ == "__main__":
    # Quick test
    logger.info("Testing DataFeed with yfinance...")
    
    try:
        feed = DataFeed(symbols=["AAPL"], source="yfinance", window=500)
        
        # Fetch historical data
        df = feed.fetch_historical_data(
            "AAPL",
            start_date="2024-01-01",
            end_date="2024-03-31",
            timeframe="1d",
        )
        
        print(f"\nFetched {len(df)} bars")
        print(f"First bar:\n{df.iloc[0]}")
        print(f"Last bar:\n{df.iloc[-1]}")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
