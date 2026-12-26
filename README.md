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
- Orders are decided at the close and filled at the next day's open.
- Walk-forward evaluation over rolling windows and several random seeds.
- Metrics include total and annualized return, annualized volatility, Sharpe ratio, Sortino ratio, maximum drawdown, trade count, win rate, and transaction costs.

### Interactive research dashboard

- Streamlit application with market overview and explorer.
- Model-training controls.
- Backtesting and trade-history views.
- Model evaluation visualizations using Plotly and Matplotlib.

## Results: PPO did not learn to time the market

Across 31 yearly test windows, PPO returned **6.3 points a year less than buy and hold** (95% interval: 1.7 to 10.7 points less). It beat buy and hold in 6 of 31 windows.

![Test return per window for each strategy and seed](docs/results/walk_forward.png)

| Asset | Strategy | Mean test return | Mean Sharpe | Mean max drawdown | Trades per test window |
| --- | --- | ---: | ---: | ---: | ---: |
| GOOG | PPO | 8.1% | 0.35 | -12.8% | 1 |
| GOOG | Buy and hold | 14.6% | 0.63 | -24.1% | 1 |
| GOOG | EMA/SMA crossover | -0.3% | 0.04 | -20.7% | 18 |
| Nasdaq Composite | PPO | 3.6% | 0.30 | -4.3% | 0 |
| Nasdaq Composite | Buy and hold | 11.1% | 0.86 | -15.0% | 1 |
| Nasdaq Composite | EMA/SMA crossover | 0.4% | 0.19 | -10.7% | 18 |
| S&P 500 | PPO | 3.0% | 0.32 | -3.2% | 0 |
| S&P 500 | Buy and hold | 8.0% | 0.84 | -13.1% | 1 |
| S&P 500 | EMA/SMA crossover | -1.6% | 0.07 | -9.3% | 18 |

| PPO minus baseline | Metric | Mean difference | 95% bootstrap interval | Folds where PPO is better |
| --- | --- | ---: | ---: | ---: |
| Buy and hold | Return | -6.3 pts | -10.7 pts to -1.7 pts | 6 of 31 |
| Buy and hold | Sharpe | -0.51 | -0.73 to -0.31 | 4 of 31 |
| EMA/SMA crossover | Return | +4.3 pts | +1.9 pts to +6.8 pts | 23 of 31 |
| EMA/SMA crossover | Sharpe | +0.20 | -0.01 to +0.39 | 20 of 31 |

**Why it loses.** In 100 of 155 test runs the trained policy never traded, in 51 it bought once and held, and in only 4 did it trade more than once. It ends up either in cash or in the market, and which one depends largely on the random seed: the median gap between the best and worst seed in the same window was 13.3 points. Its smaller drawdowns come from sitting in cash, not from skill.

PPO does beat the EMA/SMA crossover on return, and the gap widens as trading costs rise (2.6 points at zero cost, 6.8 at 25 bps) because PPO hardly trades. The Sharpe interval for that comparison includes zero.

**How it was tested.** Each policy trains on 1,260 trading days and is tested on the next 252, which it has never seen; then the window rolls forward. Each window uses 5 seeds, 20,000 training steps, 10 bps cost and 5 bps slippage per side. No setting was tuned on a test window. Raw numbers are in [`docs/results/walk_forward.csv`](docs/results/walk_forward.csv).

**Limits of this evidence**

- S&P 500 and Nasdaq are index levels without dividends and cannot be bought directly. They also move together, so the 31 windows are not independent and the true intervals are wider.
- About 40% of S&P 500 opening prices in this dataset equal the previous close, so its next-open fills are optimistic. Nasdaq and GOOG do not have this problem.
- GOOG was chosen knowing it survived and grew, and has only 3 windows.
- 20,000 steps is a small budget. Longer training or a different reward might do better; that is untested here.

Reproduce it:

```powershell
python -m pip install -r requirements-research.txt
python -m experiments.walk_forward                       # S&P 500 and Nasdaq, bundled data
python -m experiments.walk_forward --tickers AAPL SPY    # Yahoo Finance
```

The GOOG series is the sample file shipped with the `backtesting` package, passed with `--csv GOOG=path`.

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

The current training function receives the training partition. Although the split helper returns validation and test partitions, the dashboard does not use validation data for model selection. Keep the test partition untouched until final evaluation.

Backtesting exports trade history and a performance summary under `reports/`.

## Current limitations and research caveats

- The environment is single-asset, long-only, and uses a small discrete action space.
- Daily-bar execution is simplified; it does not model order books, intraday liquidity, market impact, exchange fees, taxes, or realistic order types.
- Yahoo Finance is a prototype data source; availability, corrections, corporate-action treatment, and licensing are outside this project's control.
- PPO can overfit historical periods and is sensitive to reward design, hyperparameters, random seeds, and market regimes.
- The dashboard shows a single holdout period; rely on the walk-forward study instead.
- Validation data is split out, but the current training workflow does not yet use it for a systematic model-selection process.
- Metrics are descriptive historical simulation results, not evidence of future profitability.
- The dashboard and current tests should be run from a clean environment before publishing a release claim.

## Development roadmap

### P0 — Reproducibility and correctness

- [x] Run all tests from a clean environment and record the result in CI.
- [ ] Add deterministic tests for accounting, order execution, transaction costs, slippage, and terminal episode handling.
- [ ] Audit reward calculations and portfolio marking for edge cases.
- [x] Verify feature generation is causal and free from look-ahead leakage.
- [ ] Record data source, ticker, date range, retrieval timestamp, and cache provenance in every experiment.
- [ ] Add explicit handling for delisted tickers, missing sessions, splits, dividends, and data gaps.

### P1 — Stronger research methodology

- [x] Implement walk-forward validation with rolling or expanding training windows.
- [ ] Use validation results for model selection without touching the final test set.
- [x] Compare multiple random seeds and report variability, not just the best run.
- [ ] Add baselines such as buy-and-hold, SMA/EMA, and a cash strategy using identical dates and cost assumptions.
- [ ] Add transaction-cost, slippage, and execution-delay sensitivity analysis.
- [ ] Add regime-based evaluation (bull, bear, sideways, and high-volatility periods).
- [ ] Add benchmark-relative return, exposure, turnover, and risk-adjusted comparisons.
- [x] Report confidence intervals or distributions across repeated experiments where appropriate.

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
