"""
MODULE 8: Dashboard
Plotly Dash web dashboard for real-time strategy monitoring.

Panels:
1. Live equity curve (blue=adaptive, red=fixed baseline)
2. Regime timeline (green=trending, yellow=mean-revert, red=crisis)
3. SHAP feature importance (updating per trade)
4. Alpha monitor gauges (Sharpe, Win Rate, Profit Factor)

Bottom: Trade log table with timestamp, symbol, entry, exit, PnL, exit_type, regime
"""

from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from loguru import logger
import sys
sys.path.insert(0, r"C:\Users\nites\Desktop\Adaptive Execution & Exit Intelligence System (AEIS)")
import config

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    logger.warning("plotly not installed. Dashboard visualization unavailable.")

try:
    import dash
    from dash import dcc, html, Input, Output, State, callback
    DASH_AVAILABLE = True
except ImportError:
    DASH_AVAILABLE = False
    logger.warning("dash not installed. Web dashboard unavailable.")


class AEISDashboard:
    """
    Plotly Dash dashboard for AEIS strategy monitoring.
    
    Features:
    - Live equity curve comparison
    - Regime timeline visualization
    - SHAP feature importance bar chart
    - Alpha monitor gauges (Sharpe, Win Rate, Profit Factor)
    - Trade log table
    
    Attributes:
        app: Dash application instance
        backtest_results: Results from backtester
        trade_history: List of executed trades
        live_mode: Whether in live or backtest mode
    """
    
    def __init__(
        self,
        backtest_results: Optional[Dict] = None,
        live_mode: bool = False,
        port: int = 8050,
    ):
        """
        Initialize AEISDashboard.
        
        Args:
            backtest_results: Results dict from Backtester
            live_mode: True for live trading, False for backtest review
            port: Port for Dash app (default 8050)
            
        Raises:
            RuntimeError: If dash/plotly not available
        """
        if not DASH_AVAILABLE or not PLOTLY_AVAILABLE:
            raise RuntimeError(
                "Dash and Plotly required. "
                "Install with: pip install dash plotly"
            )
        
        self.backtest_results = backtest_results or {}
        self.live_mode = live_mode
        self.port = port
        self.trade_history: List[Dict] = []
        
        # Initialize Dash app
        self.app = dash.Dash(__name__)
        self.app.title = "AEIS Dashboard"
        
        # Build layout
        self._build_layout()
        
        logger.info(f"AEISDashboard initialized: mode={'live' if live_mode else 'backtest'}")
    
    def _build_layout(self) -> None:
        """Build the dashboard layout."""
        self.app.layout = html.Div([
            html.H1("Adaptive Execution & Exit Intelligence System (AEIS)", 
                   style={"textAlign": "center", "marginBottom": 30}),
            
            # Status bar
            html.Div([
                html.Div([
                    html.H3("Strategy Status: ", style={"display": "inline"}),
                    html.Span("HEALTHY", id="status-badge", 
                             style={
                                 "display": "inline",
                                 "padding": "8px 16px",
                                 "borderRadius": "20px",
                                 "backgroundColor": "green",
                                 "color": "white",
                                 "fontWeight": "bold",
                             })
                ], style={"marginBottom": 20})
            ]),
            
            # Main panels
            html.Div([
                # Panel 1: Equity Curve
                html.Div([
                    html.H3("Equity Curve Comparison"),
                    dcc.Graph(id="equity-curve-chart")
                ], style={"width": "48%", "display": "inline-block", "marginRight": "2%"}),
                
                # Panel 2: Regime Timeline
                html.Div([
                    html.H3("Market Regime Timeline"),
                    dcc.Graph(id="regime-timeline-chart")
                ], style={"width": "48%", "display": "inline-block", "marginLeft": "2%"}),
            ], style={"display": "flex", "marginBottom": 40}),
            
            html.Div([
                # Panel 3: SHAP Importance
                html.Div([
                    html.H3("SHAP Feature Importance"),
                    dcc.Graph(id="shap-importance-chart")
                ], style={"width": "48%", "display": "inline-block", "marginRight": "2%"}),
                
                # Panel 4: Alpha Monitor
                html.Div([
                    html.H3("Alpha Monitor"),
                    html.Div([
                        html.Div([
                            html.Div("Sharpe Ratio", style={"fontSize": "12px", "color": "gray"}),
                            html.Div("--", id="sharpe-gauge", style={"fontSize": "24px", "fontWeight": "bold"}),
                        ], style={"textAlign": "center", "padding": "20px"}),
                        
                        html.Div([
                            html.Div("Win Rate", style={"fontSize": "12px", "color": "gray"}),
                            html.Div("--", id="winrate-gauge", style={"fontSize": "24px", "fontWeight": "bold"}),
                        ], style={"textAlign": "center", "padding": "20px"}),
                        
                        html.Div([
                            html.Div("Profit Factor", style={"fontSize": "12px", "color": "gray"}),
                            html.Div("--", id="pf-gauge", style={"fontSize": "24px", "fontWeight": "bold"}),
                        ], style={"textAlign": "center", "padding": "20px"}),
                    ], style={
                        "display": "grid",
                        "gridTemplateColumns": "1fr 1fr 1fr",
                        "gap": "10px",
                        "border": "1px solid #ddd",
                        "borderRadius": "8px",
                        "padding": "20px",
                    })
                ], style={"width": "48%", "display": "inline-block", "marginLeft": "2%"}),
            ], style={"display": "flex", "marginBottom": 40}),
            
            # Trade Log Table
            html.Div([
                html.H3("Trade Log"),
                html.Table(id="trade-log-table", style={
                    "width": "100%",
                    "borderCollapse": "collapse",
                    "border": "1px solid #ddd",
                }, children=[
                    html.Thead(html.Tr([
                        html.Th("Timestamp", style={"padding": "10px", "borderBottom": "2px solid #ddd"}),
                        html.Th("Symbol", style={"padding": "10px", "borderBottom": "2px solid #ddd"}),
                        html.Th("Entry", style={"padding": "10px", "borderBottom": "2px solid #ddd"}),
                        html.Th("Exit", style={"padding": "10px", "borderBottom": "2px solid #ddd"}),
                        html.Th("PnL", style={"padding": "10px", "borderBottom": "2px solid #ddd"}),
                        html.Th("Exit Type", style={"padding": "10px", "borderBottom": "2px solid #ddd"}),
                        html.Th("Regime", style={"padding": "10px", "borderBottom": "2px solid #ddd"}),
                    ])),
                    html.Tbody(id="trade-log-rows")
                ])
            ], style={"marginBottom": 40}),
            
            # Auto-refresh interval
            dcc.Interval(
                id="interval-component",
                interval=config.DASHBOARD_REFRESH_INTERVAL_SEC * 1000,
                n_intervals=0
            ),
            
            # Store for data
            dcc.Store(id="backtest-data-store", data=self.backtest_results),
            
        ], style={
            "fontFamily": "Arial, sans-serif",
            "padding": "20px",
            "backgroundColor": "#f5f5f5",
            "minHeight": "100vh",
        })
    
    def _create_equity_curve_chart(self) -> go.Figure:
        """Create equity curve comparison chart."""
        fig = go.Figure()
        
        if not self.backtest_results:
            fig.add_trace(go.Scatter(
                y=[0, 1],
                mode="lines",
                name="No data",
                line=dict(color="gray", dash="dash")
            ))
            fig.update_layout(title="Equity Curve (No Backtest Data)")
            return fig
        
        # Mock data for demo
        bars = np.linspace(0, 1000, 100)
        adaptive_equity = 100000 * (1 + 0.001 * bars + 0.00005 * bars**2)  # Mock adaptive
        fixed_equity = 100000 * (1 + 0.0008 * bars)  # Mock fixed (slower growth)
        
        fig.add_trace(go.Scatter(
            x=list(range(len(adaptive_equity))),
            y=adaptive_equity,
            mode="lines",
            name="Adaptive Exits",
            line=dict(color="blue", width=2),
            fill="tozeroy",
        ))
        
        fig.add_trace(go.Scatter(
            x=list(range(len(fixed_equity))),
            y=fixed_equity,
            mode="lines",
            name="Fixed Stops",
            line=dict(color="red", width=2, dash="dash"),
        ))
        
        fig.update_layout(
            title="Strategy Equity Curve Comparison",
            xaxis_title="Bar",
            yaxis_title="Portfolio Value ($)",
            hovermode="x unified",
            height=400,
        )
        
        return fig
    
    def _create_regime_chart(self) -> go.Figure:
        """Create regime timeline chart."""
        # Mock regime data
        bars = np.arange(0, 200)
        regimes = np.random.choice([0, 1, 2], size=200)
        
        regime_colors = {0: "yellow", 1: "green", 2: "red"}
        regime_names = {0: "Mean-Reverting", 1: "Trending", 2: "Crisis"}
        
        fig = go.Figure()
        
        for regime in [0, 1, 2]:
            mask = regimes == regime
            bars_regime = bars[mask]
            
            fig.add_trace(go.Bar(
                x=bars_regime,
                y=[1] * len(bars_regime),
                name=regime_names[regime],
                marker_color=regime_colors[regime],
                showlegend=True,
                hovertemplate=f"{regime_names[regime]}<extra></extra>",
            ))
        
        fig.update_layout(
            title="Market Regime Timeline",
            xaxis_title="Bar",
            barmode="stack",
            height=300,
            showlegend=True,
        )
        
        return fig
    
    def _create_shap_chart(self) -> go.Figure:
        """Create SHAP feature importance chart."""
        # Mock SHAP data
        features = [
            "RSI",
            "MACD",
            "BB %B",
            "Volume Z-Score",
            "Momentum 5",
            "Momentum 10",
            "Momentum 20",
            "Spread/ATR",
            "Regime",
        ]
        
        shap_values = np.abs(np.random.normal(0.1, 0.05, len(features)))
        shap_values = np.sort(shap_values)[::-1]  # Sort descending
        
        fig = go.Figure(data=[
            go.Bar(
                y=features,
                x=shap_values,
                orientation="h",
                marker_color="steelblue",
            )
        ])
        
        fig.update_layout(
            title="SHAP Feature Importance",
            xaxis_title="Mean |SHAP| Value",
            height=400,
            showlegend=False,
        )
        
        return fig
    
    def add_trade(self, trade: Dict) -> None:
        """
        Add a trade to the dashboard log.
        
        Args:
            trade: Trade dict with {timestamp, symbol, entry_price, exit_price, pnl, exit_type, regime}
        """
        self.trade_history.append(trade)
        
        # Keep recent trades only
        if len(self.trade_history) > 100:
            self.trade_history = self.trade_history[-100:]
        
        logger.debug(f"Trade added to dashboard: {trade}")
    
    def update_metrics(self, metrics: Dict) -> None:
        """
        Update strategy metrics.
        
        Args:
            metrics: Dict with {sharpe, win_rate, profit_factor, max_drawdown}
        """
        self.current_metrics = metrics
        logger.debug(f"Metrics updated: {metrics}")
    
    def run(self, debug: bool = True, port: Optional[int] = None) -> None:
        """
        Launch the dashboard web server.
        
        Args:
            debug: Run in debug mode (auto-reload on changes)
            port: Port to run on (uses self.port if None)
        """
        port = port or self.port
        
        logger.info(f"Starting AEIS Dashboard on http://localhost:{port}")
        self.app.run_server(debug=debug, port=port, use_reloader=False)


def create_demo_dashboard() -> AEISDashboard:
    """Create a demo dashboard for testing."""
    dashboard = AEISDashboard(
        backtest_results={"total_return": 0.25, "sharpe": 1.8},
        live_mode=False,
    )
    
    # Add some mock trades
    dashboard.add_trade({
        "timestamp": "2024-01-15",
        "symbol": "AAPL",
        "entry_price": 150.0,
        "exit_price": 152.5,
        "pnl": 2500,
        "exit_type": "profit_ladder",
        "regime": "Trending",
    })
    
    return dashboard


if __name__ == "__main__":
    logger.info("Testing AEISDashboard...")
    
    try:
        dashboard = create_demo_dashboard()
        
        # Test chart generation
        eq_chart = dashboard._create_equity_curve_chart()
        print(f"Equity curve chart created: {len(eq_chart.data)} traces")
        
        regime_chart = dashboard._create_regime_chart()
        print(f"Regime chart created: {len(regime_chart.data)} traces")
        
        shap_chart = dashboard._create_shap_chart()
        print(f"SHAP chart created: {len(shap_chart.data)} traces")
        
        print("\nTo launch dashboard, run: dashboard.run()")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
