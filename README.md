# AlphaQuant

An educational quantitative research and trading-simulation platform that trains a Proximal Policy Optimization (PPO) reinforcement-learning agent on historical daily market data and compares its simulated performance with simple benchmarks.

> **Research disclaimer:** AlphaQuant is a historical simulator. It does not connect to a broker, place real-money trades, or guarantee future performance. Backtest results are sensitive to data quality, execution assumptions, model choices, and market regimes.

## Problem and objective

Quantitative strategies need a repeatable way to prepare market data, test decision policies, model basic trading costs, and compare outcomes against transparent baselines. AlphaQuant provides an experimental environment for studying these steps without executing live trades.

## What has been accomplished

### Data and feature pipeline

- Historical adjusted OHLCV data retrieval using `yfinance`.
- Input validation, incomplete-row handling, and local CSV caching.
- Technical indicators including SMA, EMA, RSI, MACD, daily returns, rolling volatility, and volume change.
- Shared feature-preparation logic used by training and backtesting.
- Rolling / exponentially weighted indicators are calculated from current and prior observations.

### Reinforcement-learning environment

- Custom Gymnasium environment for one long-only asset.
- Discrete actions: hold, buy, and sell.
- Cash, whole-share holdings, portfolio value, average cost, and position constraints.
- Configurable transaction costs and slippage.
- Optional downside-risk penalty in the reward.
- PPO training with Stable-Baselines3 and an MLP policy.
- Seeded model initialization and reward-history export.

### Backtesting and evaluation

- Chronological train / validation / test split (70% / 15% / 15% by default).
- Saved-model backtesting on a held-out test period.
- Buy-and-hold and SMA/EMA crossover strategy support.
- Portfolio equity curve and trade-history export.
- Metrics include total and annualized return, annualized volatility, Sharpe ratio, Sortino ratio, maximum drawdown, trade count, win rate, and transaction costs.

### Interactive research dashboard

- Streamlit application with market overview and explorer.
- Model-training controls.
- Backtesting and trade-history views.
- Model evaluation visualizations using Plotly and Matplotlib.

## Architecture

```text
Yahoo Finance
     |
     v
data/market_data.py ---> validated OHLCV + local cache
     |
     v
features/indicators.py ---> causal feature preparation
     |
     +-----------------------------+
     |                             |
     v                             v
chronological training split   benchmark strategies
     |
     v
environment/trading_env.py
     |
     v
agents/train_ppo.py ---> saved PPO model + reward history
     |
     v
backtesting/backtest.py ---> trade history + equity curve
     |
     v
evaluation/metrics.py ---> risk / return metrics
     |
     v
Streamlit research dashboard
```

## Technology stack

- Python 3.11+
- Pandas and NumPy
- scikit-learn
- PyTorch
- Gymnasium
- Stable-Baselines3 (PPO)
- yfinance
- Streamlit
- Plotly and Matplotlib
- pytest

## Setup on Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch installation may depend on your hardware and Python environment. If installation fails, use the official PyTorch installation selector and then install the remaining requirements.

## Run the dashboard

```powershell
streamlit run app.py
```

Select a ticker and date range in the sidebar, then choose **Load market data**. Data retrieval is user-triggered rather than automatic at application startup.

## Train and evaluate

Use the dashboard's Model Training tab to select a training period, timesteps, initial capital, transaction cost, and slippage.

The training module exposes a chronological split helper:

```python
from data.market_data import download_market_data
from agents.train_ppo import chronological_split, train_ppo

data = download_market_data("AAPL", "2020-01-01", "2025-01-01")
train, validation, test = chronological_split(data)

result = train_ppo(train, total_timesteps=10_000)
print(result["model_path"])
```

The current training function receives the training partition. Although the split helper returns validation and test partitions, systematic validation-based checkpoint selection and hyperparameter selection are not yet established by this implementation. Keep the test partition untouched until final evaluation.

Backtesting exports trade history and a performance summary under `reports/`.

## Current limitations and research caveats

- The environment is single-asset, long-only, and uses a small discrete action space.
- Daily-bar execution is simplified; it does not model order books, intraday liquidity, market impact, exchange fees, taxes, or realistic order types.
- Yahoo Finance is a prototype data source; availability, corrections, corporate-action treatment, and licensing are outside this project's control.
- PPO can overfit historical periods and is sensitive to reward design, hyperparameters, random seeds, and market regimes.
- A chronological holdout is useful but is not a substitute for repeated walk-forward evaluation.
- Validation data is split out, but the current training workflow does not yet use it for a systematic model-selection process.
- Metrics are descriptive historical simulation results, not evidence of future profitability.
- The dashboard and current tests should be run from a clean environment before publishing a release claim.

## Development roadmap

### P0 — Reproducibility and correctness

- [ ] Run all tests from a clean environment and record the result in CI.
- [ ] Add deterministic tests for accounting, order execution, transaction costs, slippage, and terminal episode handling.
- [ ] Audit reward calculations and portfolio marking for edge cases.
- [ ] Verify feature generation is causal and free from look-ahead leakage.
- [ ] Record data source, ticker, date range, retrieval timestamp, and cache provenance in every experiment.
- [ ] Add explicit handling for delisted tickers, missing sessions, splits, dividends, and data gaps.

### P1 — Stronger research methodology

- [ ] Implement walk-forward validation with rolling or expanding training windows.
- [ ] Use validation results for model selection without touching the final test set.
- [ ] Compare multiple random seeds and report variability, not just the best run.
- [ ] Add baselines such as buy-and-hold, SMA/EMA, and a cash strategy using identical dates and cost assumptions.
- [ ] Add transaction-cost, slippage, and execution-delay sensitivity analysis.
- [ ] Add regime-based evaluation (bull, bear, sideways, and high-volatility periods).
- [ ] Add benchmark-relative return, exposure, turnover, and risk-adjusted comparisons.
- [ ] Report confidence intervals or distributions across repeated experiments where appropriate.

### P1 — Expand the simulator carefully

- [ ] Add configurable position sizing and risk limits.
- [ ] Add portfolio-level multi-asset support only after single-asset accounting is thoroughly tested.
- [ ] Add explicit dividend/corporate-action policy.
- [ ] Add realistic execution assumptions and configurable market impact.
- [ ] Add alternative algorithms only with a controlled comparison protocol.

### P2 — Engineering and presentation

- [ ] Add experiment tracking for parameters, seeds, dataset versions, model artifacts, and metrics.
- [ ] Add model cards describing training data, intended use, limitations, and evaluation.
- [ ] Add dashboard export of complete experiment reports.
- [ ] Add CI for tests, linting, type checks, and dependency scanning.
- [ ] Add a reproducible sample dataset or offline fixture that does not rely on live downloads.
- [ ] Publish a research report with benchmark tables, equity curves, drawdowns, and limitations.

## Definition of done for a resume-ready release

- [ ] Clean setup and test suite pass in CI.
- [ ] Walk-forward evaluation and validation-based selection are implemented.
- [ ] PPO is compared fairly against at least two simple baselines.
- [ ] Costs and slippage are included consistently.
- [ ] Results are reproducible across documented seeds and dataset versions.
- [ ] A sample experiment can be reproduced without undocumented manual steps.
- [ ] Dashboard clearly labels training, validation, and final test periods.
- [ ] No claims of profitability or predictive superiority are made without evidence.

## Resume-ready project description

**AlphaQuant — Reinforcement Learning-Based Quantitative Trading Research Simulator**

Built a Python research platform using Gymnasium and Stable-Baselines3 PPO to simulate long-only trading on historical market data. Implemented technical-indicator feature engineering, transaction-cost and slippage-aware portfolio simulation, benchmark strategies, and risk/return evaluation with a Streamlit dashboard.

