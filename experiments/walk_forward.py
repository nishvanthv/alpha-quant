"""Walk-forward comparison of PPO with rule-based baselines.

For every asset, a policy is trained on a rolling window and judged on the
following window, which it has never seen. The window then rolls forward. Each
fold is repeated over several random seeds, because a single PPO run says as much
about luck as about the method.

No hyperparameter was tuned on any test window: PPO uses the project defaults.

    python -m experiments.walk_forward                      # bundled index data
    python -m experiments.walk_forward --tickers AAPL SPY   # Yahoo Finance
    python -m experiments.walk_forward --csv GOOG=goog.csv  # your own file
"""

from __future__ import annotations

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from backtesting.backtest import run_agent_backtest, run_strategy_backtest
from data.market_data import download_market_data, validate_market_data

BASELINES = ("buy_and_hold", "sma_crossover")
METRICS = ("total_return", "sharpe_ratio", "sortino_ratio", "maximum_drawdown", "number_of_trades")


@dataclass(frozen=True)
class Fold:
    number: int
    train_start: int
    test_start: int
    test_end: int  # exclusive


def make_folds(rows: int, train_size: int, test_size: int) -> list[Fold]:
    """Rolling windows whose test periods never overlap and always follow training."""
    if train_size < 1 or test_size < 2:
        raise ValueError("train_size must be positive and test_size at least 2.")
    folds = []
    start = 0
    while start + train_size + test_size <= rows:
        split = start + train_size
        folds.append(Fold(len(folds) + 1, start, split, split + test_size))
        start += test_size
    return folds


def bootstrap_mean_ci(
    values: np.ndarray, samples: int = 10_000, confidence: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean."""
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).choice(values, size=(samples, len(values))).mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(draws, [tail, 1 - tail])
    return float(low), float(high)


def _row(asset: str, fold: Fold, dates: pd.Index, strategy: str, seed, cost: float, metrics: dict) -> dict:
    return {
        "asset": asset,
        "fold": fold.number,
        "test_start": dates[fold.test_start].date(),
        "test_end": dates[fold.test_end - 1].date(),
        "strategy": strategy,
        "seed": seed,
        "transaction_cost": cost,
        **{name: metrics[name] for name in METRICS},
    }


def run_fold(asset: str, data: pd.DataFrame, fold: Fold, seed: int, timesteps: int, costs: list[float]) -> list[dict]:
    """Train one seed on one fold, then test it at each cost level."""
    import torch

    from agents.predict import load_model
    from agents.train_ppo import train_ppo

    torch.set_num_threads(1)
    train = data.iloc[fold.train_start : fold.test_start]
    # Training rows are included for indicator warm-up; trading starts at trade_start.
    window = data.iloc[fold.train_start : fold.test_end]
    trade_start = data.index[fold.test_start]
    with tempfile.TemporaryDirectory() as directory:
        trained = train_ppo(train, total_timesteps=timesteps, seed=seed, output_dir=directory, transaction_cost=costs[0])
        model = load_model(trained["model_path"])
    return [
        _row(
            asset, fold, data.index, "ppo", seed, cost,
            run_agent_backtest(model, window, transaction_cost=cost, trade_start=trade_start)["metrics"],
        )
        for cost in costs
    ]


def run_baselines(asset: str, data: pd.DataFrame, fold: Fold, costs: list[float]) -> list[dict]:
    window = data.iloc[fold.train_start : fold.test_end]
    trade_start = data.index[fold.test_start]
    return [
        _row(
            asset, fold, data.index, strategy, None, cost,
            run_strategy_backtest(window, strategy, transaction_cost=cost, trade_start=trade_start)["metrics"],
        )
        for strategy in BASELINES
        for cost in costs
    ]


def paired_differences(results: pd.DataFrame, baseline: str, metric: str) -> pd.DataFrame:
    """PPO's seed-averaged metric minus the baseline's, one value per asset and fold."""
    keys = ["asset", "fold"]
    ppo = results[results["strategy"] == "ppo"].groupby(keys)[metric].mean()
    other = results[results["strategy"] == baseline].set_index(keys)[metric]
    return (ppo - other).rename("difference").reset_index()


def summarise(results: pd.DataFrame, base_cost: float) -> str:
    """Markdown tables for the headline comparison, the paired test and cost sensitivity."""
    base = results[np.isclose(results["transaction_cost"], base_cost)]
    per_fold = base.groupby(["asset", "fold", "strategy"])[list(METRICS)].mean().reset_index()
    lines = [
        "| Asset | Strategy | Mean test return | Mean Sharpe | Mean max drawdown | Trades per test window |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    names = {"ppo": "PPO", "buy_and_hold": "Buy and hold", "sma_crossover": "EMA/SMA crossover"}
    for asset, group in per_fold.groupby("asset", sort=False):
        for strategy, label in names.items():
            part = group[group["strategy"] == strategy]
            lines.append(
                f"| {asset} | {label} | {part['total_return'].mean():.1%} | {part['sharpe_ratio'].mean():.2f} "
                f"| {part['maximum_drawdown'].mean():.1%} | {part['number_of_trades'].mean():.0f} |"
            )
    lines += [
        "",
        "| PPO minus baseline | Metric | Mean difference | 95% bootstrap interval | Folds where PPO is better |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for baseline in BASELINES:
        for metric, label, percent in (("total_return", "Return", True), ("sharpe_ratio", "Sharpe", False)):
            diff = paired_differences(base, baseline, metric)["difference"].to_numpy()
            low, high = bootstrap_mean_ci(diff)
            show = (lambda v: f"{v * 100:+.1f} pts") if percent else (lambda v: f"{v:+.2f}")
            lines.append(
                f"| {names[baseline]} | {label} | {show(diff.mean())} | {show(low)} to {show(high)} "
                f"| {(diff > 0).sum()} of {len(diff)} |"
            )
    seed_spread = base[base["strategy"] == "ppo"].groupby(["asset", "fold"])["total_return"].agg(lambda x: x.max() - x.min())
    lines += ["", f"Median gap between the best and worst seed in the same fold: {seed_spread.median() * 100:.1f} points of return."]
    lines += ["", "| Cost per side | PPO mean return | Buy and hold | EMA/SMA crossover |", "| ---: | ---: | ---: | ---: |"]
    means = results.groupby(["transaction_cost", "strategy", "asset", "fold"])["total_return"].mean()
    means = means.groupby(["transaction_cost", "strategy"]).mean().unstack()
    for cost, row in means.iterrows():
        lines.append(f"| {cost * 10_000:.0f} bps | {row['ppo']:.1%} | {row['buy_and_hold']:.1%} | {row['sma_crossover']:.1%} |")
    return "\n".join(lines) + "\n"


def plot(results: pd.DataFrame, base_cost: float, path: Path) -> None:
    """One panel per asset: every seed as a dot, with the baselines for the same test window."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = results[np.isclose(results["transaction_cost"], base_cost)]
    assets = list(dict.fromkeys(base["asset"]))
    fig, axes = plt.subplots(len(assets), 1, figsize=(10, 3.1 * len(assets)), layout="constrained", squeeze=False)
    for axis, asset in zip(axes[:, 0], assets):
        part = base[base["asset"] == asset]
        labels = part.drop_duplicates("fold").set_index("fold")["test_start"].map(lambda d: f"{d:%b %Y}")
        ppo = part[part["strategy"] == "ppo"]
        axis.scatter(ppo["fold"], ppo["total_return"] * 100, s=22, color="#2563eb", alpha=0.55, label="PPO (one dot per seed)", zorder=3)
        for strategy, label, marker, color in (
            ("buy_and_hold", "Buy and hold", "_", "#111827"),
            ("sma_crossover", "EMA/SMA crossover", "x", "#ea580c"),
        ):
            rows = part[part["strategy"] == strategy]
            axis.scatter(rows["fold"], rows["total_return"] * 100, marker=marker, s=260 if marker == "_" else 45, linewidths=2, color=color, label=label, zorder=4)
        axis.axhline(0, color="#9ca3af", linewidth=0.8)
        axis.set_xticks(list(labels.index), list(labels), rotation=30, ha="right", fontsize=8)
        axis.set_title(asset, loc="left", fontsize=11)
        axis.set_ylabel("Test return (%)")
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def load_assets(tickers: list[str], csvs: list[str], start: str, end: str, bundled: bool) -> dict[str, pd.DataFrame]:
    assets: dict[str, pd.DataFrame] = {}
    if bundled:
        from arch.data import nasdaq, sp500  # daily index history shipped with the `arch` package

        assets["S&P 500"] = validate_market_data(sp500.load())
        assets["Nasdaq Composite"] = validate_market_data(nasdaq.load())
    for ticker in tickers:
        assets[ticker] = download_market_data(ticker, start, end)
    for item in csvs:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"--csv expects NAME=path, got {item!r}")
        assets[name] = validate_market_data(pd.read_csv(path, index_col=0, parse_dates=True))
    return assets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", nargs="*", default=[], help="Yahoo Finance symbols")
    parser.add_argument("--csv", nargs="*", default=[], metavar="NAME=PATH", help="daily OHLCV files")
    parser.add_argument("--no-bundled", action="store_true", help="skip the bundled index data")
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--end", default="2025-01-01")
    parser.add_argument("--train-days", type=int, default=1260)
    parser.add_argument("--test-days", type=int, default=252)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--timesteps", type=int, default=20_000)
    parser.add_argument("--costs", type=float, nargs="+", default=[0.001, 0.0, 0.0025], help="per side; the first is used in training")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("docs/results"))
    args = parser.parse_args()

    assets = load_assets(args.tickers, args.csv, args.start, args.end, not args.no_bundled)
    rows: list[dict] = []
    jobs = []
    with ProcessPoolExecutor(args.workers) as pool:
        for asset, data in assets.items():
            folds = make_folds(len(data), args.train_days, args.test_days)
            print(f"{asset}: {len(data)} days, {len(folds)} folds", flush=True)
            for fold in folds:
                rows += run_baselines(asset, data, fold, args.costs)
                jobs += [pool.submit(run_fold, asset, data, fold, seed, args.timesteps, args.costs) for seed in range(args.seeds)]
        for done, job in enumerate(jobs, 1):
            rows += job.result()
            print(f"{done}/{len(jobs)} runs", flush=True)

    results = pd.DataFrame(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "walk_forward.csv", index=False, float_format="%.6f")
    (args.output / "summary.md").write_text(summarise(results, args.costs[0]), encoding="utf-8")
    plot(results, args.costs[0], args.output / "walk_forward.png")
    print((args.output / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
