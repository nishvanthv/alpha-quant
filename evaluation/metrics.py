"""Robust risk and return metrics for an equity curve."""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_metrics(
    equity_curve: pd.Series | list[float] | np.ndarray,
    initial_capital: float | None = None,
    trades: pd.DataFrame | None = None,
    periods_per_year: int = 252,
) -> dict[str, float | int]:
    values = pd.Series(equity_curve, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty or (values <= 0).any():
        raise ValueError("Equity curve must contain positive, finite portfolio values.")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive.")
    start_value = float(initial_capital if initial_capital is not None else values.iloc[0])
    if start_value <= 0:
        raise ValueError("initial_capital must be positive.")
    final_value = float(values.iloc[-1])
    total_return = final_value / start_value - 1
    n_periods = max(1, len(values) - 1)
    annualised_return = (final_value / start_value) ** (periods_per_year / n_periods) - 1
    returns = values.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    volatility = float(returns.std(ddof=1) * np.sqrt(periods_per_year)) if len(returns) > 1 else 0.0
    mean_return = float(returns.mean()) if not returns.empty else 0.0
    daily_vol = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    sharpe = mean_return / daily_vol * np.sqrt(periods_per_year) if daily_vol > 0 else 0.0
    # Downside deviation averages over every period, counting gains as zero.
    downside_vol = float(np.sqrt(np.mean(np.square(returns.clip(upper=0))))) if not returns.empty else 0.0
    sortino = mean_return / downside_vol * np.sqrt(periods_per_year) if downside_vol > 0 else 0.0
    drawdown = values / values.cummax() - 1

    trade_count, win_rate, costs = 0, 0.0, 0.0
    if trades is not None and not trades.empty:
        if "quantity" in trades:
            trade_mask = pd.to_numeric(trades["quantity"], errors="coerce").fillna(0) > 0
            trade_count = int(trade_mask.sum())
        else:
            trade_mask = pd.Series(False, index=trades.index)
        if "trade_pnl" in trades:
            realized = pd.to_numeric(trades.loc[trades["trade_pnl"].notna(), "trade_pnl"], errors="coerce").dropna()
            win_rate = float((realized > 0).mean()) if len(realized) else 0.0
        if "transaction_cost" in trades:
            costs = float(pd.to_numeric(trades["transaction_cost"], errors="coerce").fillna(0).sum())
    return {
        "initial_capital": start_value,
        "final_portfolio_value": final_value,
        "total_return": float(total_return),
        "annualised_return": float(annualised_return),
        "annualised_volatility": volatility,
        "sharpe_ratio": float(sharpe),
        "sortino_ratio": float(sortino),
        "maximum_drawdown": float(drawdown.min()),
        "number_of_trades": trade_count,
        "win_rate": win_rate,
        "transaction_costs": costs,
    }
