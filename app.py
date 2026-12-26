"""AlphaQuant interactive research dashboard."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents.train_ppo import chronological_split, train_ppo
from backtesting.backtest import backtest_saved_model, run_strategy_backtest
from dashboard.charts import drawdown_chart, equity_chart, matplotlib_equity_figure, price_chart
from data.market_data import DEFAULT_TICKERS, MarketDataError, download_market_data
from features.indicators import add_indicators

st.set_page_config(page_title="AlphaQuant", page_icon="AQ", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #0b1120; color: #e5e7eb; }
    [data-testid="stMetric"] { background: #111827; border: 1px solid #263244;
      padding: 14px 16px; border-radius: 8px; }
    [data-testid="stSidebar"] { background: #0f172a; }
    h1, h2, h3 { letter-spacing: -0.025em; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AlphaQuant")
st.caption("Reinforcement-learning research terminal · US-listed equities")
st.warning(
    "Educational historical simulation only. This is not financial advice, "
    "does not place trades, and does not guarantee future performance."
)

with st.sidebar:
    st.subheader("Market data")
    selected_ticker = st.selectbox("Ticker", DEFAULT_TICKERS)
    default_end = date.today()
    default_start = default_end - timedelta(days=365 * 5)
    start_date = st.date_input("Start date", default_start)
    end_date = st.date_input("End date", default_end)
    fetch_button = st.button("Load market data", type="primary", use_container_width=True)
    st.caption("Yahoo Finance adjusted daily OHLCV · cached in data/cache")

if "market_data" not in st.session_state:
    st.session_state.market_data = None
if fetch_button:
    if start_date >= end_date:
        st.error("Start date must be earlier than end date.")
    else:
        try:
            with st.spinner(f"Loading {selected_ticker} history..."):
                st.session_state.market_data = download_market_data(selected_ticker, start_date, end_date)
                st.session_state.market_query = (selected_ticker, start_date, end_date)
            st.success(f"Loaded {len(st.session_state.market_data):,} daily observations.")
        except (MarketDataError, OSError) as exc:
            st.session_state.market_data = None
            st.error(str(exc))

data = st.session_state.market_data
if data is not None and st.session_state.get("market_query") != (selected_ticker, start_date, end_date):
    data = None

overview, explorer, training, backtesting, trades_tab, evaluation = st.tabs(
    ["Overview", "Market Explorer", "Model Training", "Backtesting", "Trade History", "Model Evaluation"]
)

with overview:
    st.subheader("Portfolio overview")
    latest_value = float(data["Close"].iloc[-1]) if data is not None else None
    metrics = st.session_state.get("latest_metrics", {})
    cards = st.columns(6)
    cards[0].metric("Portfolio value", f"${metrics.get('final_portfolio_value', 0):,.0f}" if metrics else "—")
    cards[1].metric("Total return", f"{metrics.get('total_return', 0):.2%}" if metrics else "—")
    cards[2].metric("Available cash", f"${st.session_state.get('latest_cash', 0):,.0f}" if metrics else "—")
    cards[3].metric("Holdings", f"{st.session_state.get('latest_holdings', 0)} shares" if metrics else "—")
    cards[4].metric("Max drawdown", f"{metrics.get('maximum_drawdown', 0):.2%}" if metrics else "—")
    cards[5].metric("Sharpe ratio", f"{metrics.get('sharpe_ratio', 0):.2f}" if metrics else "—")
    if data is None:
        st.info("Load market data in the sidebar to explore a ticker or start a training run.")
    elif latest_value is not None:
        st.caption(f"{selected_ticker} last adjusted close: ${latest_value:,.2f} · {data.index[-1].date()}")
        st.plotly_chart(
            price_chart(add_indicators(data), selected_ticker),
            use_container_width=True,
            key="overview-price-chart",
        )

with explorer:
    st.subheader("Market explorer")
    if data is None:
        st.info("Load market data in the sidebar.")
    else:
        chart_data = add_indicators(data)
        st.plotly_chart(
            price_chart(chart_data, selected_ticker),
            use_container_width=True,
            key="explorer-price-chart",
        )
        st.dataframe(
            chart_data[["Close", "Volume", "SMA", "EMA", "RSI", "MACD", "daily_return", "volatility"]].tail(20),
            use_container_width=True,
        )

with training:
    st.subheader("Train PPO policy")
    st.caption("Only the chronological training partition is used for learning. Validation and test partitions are kept separate.")
    train_steps = st.number_input("Training timesteps", min_value=128, max_value=2_000_000, value=2_000, step=128)
    initial_capital = st.number_input("Initial capital ($)", min_value=1_000.0, value=100_000.0, step=10_000.0)
    fee = st.number_input("Transaction cost (per side)", min_value=0.0, max_value=0.05, value=0.001, step=0.0005, format="%.4f")
    slippage = st.number_input("Slippage (per side)", min_value=0.0, max_value=0.05, value=0.0005, step=0.0005, format="%.4f")
    train_button = st.button("Start training", type="primary", disabled=data is None)
    if train_button and data is not None:
        try:
            train_data, validation_data, test_data = chronological_split(data)
            with st.spinner("Training PPO on the training period..."):
                result = train_ppo(
                    train_data,
                    total_timesteps=int(train_steps),
                    initial_capital=initial_capital,
                    transaction_cost=fee,
                    slippage=slippage,
                )
            st.session_state.last_training = result
            st.success(f"Training completed. Model saved to {result['model_path']}")
            st.caption(
                f"Train: {train_data.index.min().date()} – {train_data.index.max().date()} · "
                f"Validation: {validation_data.index.min().date()} – {validation_data.index.max().date()} · "
                f"Untouched test: {test_data.index.min().date()} – {test_data.index.max().date()}"
            )
            if result["reward_history"]:
                st.line_chart(
                    pd.Series(result["reward_history"], name="Training step reward")
                )
            else:
                st.info("Training completed, but no transition rewards were captured.")
        except Exception as exc:
            st.error(f"Training failed: {exc}")

with backtesting:
    st.subheader("Out-of-sample backtest")
    model_files = sorted(Path("models").glob("*.zip"), key=lambda path: path.stat().st_mtime, reverse=True) if Path("models").exists() else []
    chosen_model = st.selectbox("Saved PPO model", model_files, format_func=lambda path: path.name) if model_files else None
    if not model_files:
        st.info("No saved models found. Train a model first.")
    run_test = st.button("Run test-period backtest", disabled=data is None or chosen_model is None)
    if run_test and data is not None and chosen_model is not None:
        try:
            _, _, test_data = chronological_split(data)
            # Pass the full history for indicator warm-up; trading starts with the test period.
            test_start = test_data.index.min()
            result = backtest_saved_model(
                chosen_model,
                data,
                trade_start=test_start,
                initial_capital=initial_capital,
                transaction_cost=fee,
                slippage=slippage,
            )
            benchmark_sma = run_strategy_backtest(
                data, "sma_crossover", initial_capital, fee, slippage, trade_start=test_start
            )
            benchmark_aapl = None
            benchmark_spy = None
            for symbol in ("AAPL", "SPY"):
                try:
                    benchmark_data = download_market_data(symbol, data.index.min(), data.index.max() + pd.Timedelta(days=1))
                    benchmark = run_strategy_backtest(
                        benchmark_data, "buy_and_hold", initial_capital, fee, slippage, trade_start=test_start
                    )
                    if symbol == "AAPL":
                        benchmark_aapl = benchmark
                    else:
                        benchmark_spy = benchmark
                except MarketDataError as exc:
                    st.warning(f"{symbol} benchmark unavailable: {exc}")
            st.session_state.backtest = result
            st.session_state.latest_metrics = result["metrics"]
            if not result["trade_history"].empty:
                latest = result["trade_history"].iloc[-1]
                st.session_state.latest_cash = latest["cash"]
                st.session_state.latest_holdings = latest["holdings"]
            st.success("Backtest completed. Trade history and summary exported to reports/.")
            curves = [("Agent", result["equity_curve"]), ("SMA crossover", benchmark_sma["equity_curve"])]
            for label, benchmark in (("Buy-and-hold AAPL", benchmark_aapl), ("Buy-and-hold SPY", benchmark_spy)):
                if benchmark:
                    curves.append((label, benchmark["equity_curve"]))
            fig = go.Figure()
            for label, curve in curves:
                fig.add_trace(go.Scatter(x=curve.index, y=curve.values, name=label))
            fig.update_layout(template="plotly_dark", title="Out-of-sample portfolio comparison", yaxis_title="Value ($)")
            st.plotly_chart(fig, use_container_width=True, key="backtest-comparison-chart")
            comparisons = [("Agent", result), ("SMA crossover", benchmark_sma)]
            comparisons.extend(
                (name, value)
                for name, value in (("Buy-and-hold AAPL", benchmark_aapl), ("Buy-and-hold SPY", benchmark_spy))
                if value
            )
            st.dataframe(
                pd.DataFrame(
                    [{"Strategy": label, **item["metrics"]} for label, item in comparisons]
                ),
                use_container_width=True,
            )
        except Exception as exc:
            st.error(f"Backtest failed: {exc}")

with trades_tab:
    st.subheader("Trade history")
    result = st.session_state.get("backtest")
    if result:
        history = result["trade_history"]
        st.dataframe(history, use_container_width=True, hide_index=True)
        st.download_button(
            "Download trade history CSV",
            history.to_csv(index=False).encode("utf-8"),
            file_name="alphaquant_trade_history.csv",
            mime="text/csv",
        )
    else:
        st.info("Run a backtest to see decisions and export trade history.")

with evaluation:
    st.subheader("Model evaluation")
    reward_files = sorted(
        Path("models").glob("reward_history_*.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if reward_files:
        reward_history = pd.read_csv(reward_files[0])
        if {"timestep", "cumulative_reward"} <= set(reward_history.columns) and not reward_history.empty:
            st.line_chart(
                reward_history.set_index("timestep")["cumulative_reward"],
                y_label="Cumulative training reward",
            )
        else:
            st.error(f"Training reward history is empty or invalid: {reward_files[0]}")
    else:
        st.info("Train a model to view its training reward history.")
    result = st.session_state.get("backtest")
    if result:
        curve = result["equity_curve"]
        left, right = st.columns(2)
        left.plotly_chart(
            equity_chart(curve), use_container_width=True, key="evaluation-equity"
        )
        right.plotly_chart(
            drawdown_chart(curve), use_container_width=True, key="evaluation-drawdown"
        )
        st.pyplot(matplotlib_equity_figure(curve), use_container_width=True)
        st.json(result["metrics"])
    else:
        st.info("Run a backtest to display out-of-sample performance metrics.")
