# AlphaQuant

AlphaQuant is an educational, long-only, single-asset stock-trading simulator. It uses a PPO reinforcement-learning policy, adjusted historical prices, and a Streamlit research dashboard. It does not connect to a broker or place real-money trades; simulated results are not financial advice and do not guarantee future returns.

## Objectives

- Experiment with market indicators and PPO action policies.
- Keep training, validation, and test periods chronological and separate.
- Simulate cash, shares, transaction fees, and slippage without leverage or short selling.
- Compare the policy with buy-and-hold and a moving-average strategy.

## Architecture

```text
data/          Yahoo Finance download, validation, and local cache
features/      Causal technical indicator pipeline
environment/   Gymnasium single-asset trading environment
agents/        Stable-Baselines3 PPO training and model loading
backtesting/   Policy/benchmark simulation and report export
evaluation/    Return and risk metrics
dashboard/     Plotly charts
tests/         Offline unit tests (test-only generated price series)
models/        Saved PPO models and episode reward history
reports/       Trade CSV and performance JSON exports
```

## Technology

Python 3.11+, Pandas, NumPy, scikit-learn, PyTorch, Gymnasium, Stable-Baselines3 PPO, yfinance, Plotly, Streamlit, and Matplotlib.

## Data source and limitations

Historical daily OHLCV is obtained from Yahoo Finance via `yfinance`, with `auto_adjust=True` so OHLC prices are adjusted for splits and distributions. The downloader validates the response, drops incomplete rows, and caches validated CSVs under `data/cache/`; remove a specific cache file to fetch it again. The end date follows yfinance's exclusive-end convention.

Yahoo Finance is a prototype data source, not a market-data service. Availability, corporate-action handling, symbol coverage, delayed corrections, and licensing are not guaranteed. Data downloads require an internet connection. If a download fails, AlphaQuant reports the error; it never creates replacement market prices. This project does not ship a sample market dataset.

Indicators use rolling or exponentially weighted calculations based only on the current and prior observations. The first rows are omitted when needed to satisfy indicator warm-up periods. The same feature-preparation function is used in training and backtesting. Configure this application for research only; this project is not investment advice.

## Install (Windows PowerShell)

```powershell
cd C:\path\to\alphaquant
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch wheels vary by operating system and hardware. If its installation fails, follow the current installation selector at <https://pytorch.org/get-started/locally/> and then install the remaining requirements.

## Run the dashboard

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open the local URL printed by Streamlit. Use the sidebar to choose a ticker and date range, then select **Load market data**. The app does not download data until requested.

## Train a model

In the Model Training tab, select the desired timesteps, capital, costs, and slippage, then start training. The input date range is split chronologically: 70% training, 15% validation, and 15% test. Only the training partition is passed to PPO; validation is reserved for later selection and the final test partition is used for evaluation. Models and per-step reward history CSVs are saved to `models/`.

The same workflow can be called from Python:

```powershell
python -c "from data.market_data import download_market_data; from agents.train_ppo import chronological_split, train_ppo; d=download_market_data('AAPL','2020-01-01','2025-01-01'); train, validation, test=chronological_split(d); print(train_ppo(train,total_timesteps=2048))"
```

Training a small number of timesteps is a smoke test, not evidence that a policy is useful or profitable. Model initialization and stochastic training are seeded; exact reproducibility can still depend on library versions and hardware.

## Backtest

Choose a saved PPO model in the Backtesting tab. The app runs it on the chronological test partition, writes `reports/trade_history.csv` and `reports/performance_summary.json`, and attempts to fetch AAPL and SPY buy-and-hold comparisons over the same date interval. The backtesting module also supports an SMA/EMA crossover:

```powershell
python -c "from data.market_data import download_market_data; from backtesting.backtest import backtest_saved_model; d=download_market_data('AAPL','2024-01-01','2025-01-01'); print(backtest_saved_model('models\your_model.zip',d)['metrics'])"
```

Every strategy uses the same initial capital, fee, slippage, and maximum allocation parameters. Buy-and-hold benchmarks buy on the first eligible close. Trading decisions use indicators available at the decision close and the resulting portfolio is marked at the next close; this is a simplified daily-bar execution model, not an order-book or intraday simulation.

## Environment and reward

The Gymnasium environment has `Discrete(3)` actions: hold (0), buy (1), sell (2). Buy invests toward the configured maximum portfolio allocation, limited by available cash and whole shares. Sell closes the long position; invalid/no-op orders are safely ignored and reported. The default initial capital is $100,000, with no leverage or shorting.

The observation includes daily/relative returns, SMA/EMA distances, normalized RSI and MACD, rolling volatility, volume change, cash, position value, portfolio value, and portfolio allocation. The base reward for each transition is:

`log(portfolio_value_t / portfolio_value_(t-1))`

An optional downside-risk penalty subtracts `risk_penalty * max(0, -daily_return)^2`. Transaction costs and slippage affect actual cash and holdings, and therefore realized portfolio reward. This objective is not a guarantee of risk-adjusted outperformance.

## Model architecture

Stable-Baselines3 PPO with its `MlpPolicy` (a multilayer perceptron policy/value network) is trained on the training partition. PPO and its default policy network are used without a custom architecture. CPU training is selected for portability.

## Evaluation metrics

The evaluator reports initial/final portfolio value, total and annualized return, annualized volatility, Sharpe and Sortino ratios, maximum drawdown, executed order count, realized sell win rate, and cumulative transaction costs. Ratios are set to zero when their denominator is zero. Metrics summarize historical simulation, not prospective returns.

## Tests

```powershell
python -m pytest -q
```

Tests use small deterministic in-memory price series for isolated accounting and feature checks; these are not distributed or used as market data by the application.

## Known limitations and future work

- Daily close-based execution omits intraday prices, liquidity, market impact, and taxes.
- A single asset and discrete all-in/close-position actions simplify portfolio construction.
- Yahoo data availability and adjusted history are outside project control.
- PPO performance is highly sensitive to data, reward design, and hyperparameters; there is no guarantee of predictive value.
- Future work could add point-in-time fundamentals, walk-forward validation, multi-asset allocation, experiment tracking, and independent data-quality audits.
