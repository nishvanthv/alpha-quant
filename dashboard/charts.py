"""Reusable Plotly financial charts."""

from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots


LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "#111827",
    "plot_bgcolor": "#111827",
    "font": {"family": "Inter, Segoe UI, sans-serif", "color": "#d1d5db"},
    "margin": {"l": 42, "r": 18, "t": 32, "b": 36},
    "xaxis": {"gridcolor": "#263244"},
    "yaxis": {"gridcolor": "#263244"},
}


def price_chart(data: pd.DataFrame, ticker: str) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=data.index, y=data["Close"], name="Adjusted close", line={"color": "#38bdf8", "width": 2}),
        secondary_y=False,
    )
    for column, color in (("SMA", "#f59e0b"), ("EMA", "#a78bfa")):
        if column in data:
            fig.add_trace(go.Scatter(x=data.index, y=data[column], name=column, line={"color": color}), secondary_y=False)
    fig.add_trace(
        go.Bar(x=data.index, y=data["Volume"], name="Volume", opacity=0.18, marker_color="#64748b"),
        secondary_y=True,
    )
    fig.update_layout(**LAYOUT, title=f"{ticker} · adjusted daily price and volume", legend={"orientation": "h"})
    fig.update_yaxes(title_text="Price ($)", secondary_y=False)
    fig.update_yaxes(title_text="Volume", showgrid=False, secondary_y=True)
    return fig


def equity_chart(equity: pd.Series, title: str = "Portfolio equity") -> go.Figure:
    fig = go.Figure(go.Scatter(x=equity.index, y=equity.values, name="Portfolio", line={"color": "#34d399", "width": 2}))
    fig.update_layout(**LAYOUT, title=title, yaxis_title="Portfolio value ($)")
    return fig


def drawdown_chart(equity: pd.Series) -> go.Figure:
    drawdown = equity / equity.cummax() - 1
    fig = go.Figure(go.Scatter(x=drawdown.index, y=drawdown.values * 100, fill="tozeroy", name="Drawdown", line={"color": "#fb7185"}))
    fig.update_layout(**LAYOUT, title="Drawdown", yaxis_title="Drawdown (%)")
    return fig


def matplotlib_equity_figure(equity: pd.Series):
    """Create a compact static equity view for reports."""
    fig, axis = plt.subplots(figsize=(10, 4), layout="constrained")
    axis.plot(equity.index, equity.values, color="#0f766e", linewidth=1.8, label="Portfolio")
    axis.set_title("Portfolio equity")
    axis.set_ylabel("Value ($)")
    axis.grid(alpha=0.2)
    axis.legend(loc="upper left")
    return fig
