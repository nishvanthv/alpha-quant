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

Median gap between the best and worst seed in the same fold: 13.3 points of return.

| Cost per side | PPO mean return | Buy and hold | EMA/SMA crossover |
| ---: | ---: | ---: | ---: |
| 0 bps | 3.8% | 10.1% | 1.2% |
| 10 bps | 3.8% | 10.0% | -0.6% |
| 25 bps | 3.7% | 9.9% | -3.1% |
