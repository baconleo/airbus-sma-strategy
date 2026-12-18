# SMA Crossover Backtest & Optimization — Airbus (`AIR.PA`)

Educational Python project aimed at exploring a Simple Moving Average (SMA) crossover trend-following strategy, evaluating its local robustness, and comparing its performance against a buy-and-hold baseline.

## Objectives
This project is primarily educational: discovering core finance concepts (Simple Moving Averages (SMA), Sharpe ratio, max drawdown, total/annualized return, excess return vs. buy-and-hold, composite z-score, local neighborhood robustness, and look-ahead bias) and practicing them on a simple Python example by structuring a modular backtesting pipeline with pandas, numpy, yfinance, and matplotlib.

## Methodology
1. **Signals (`signals.py`)**: computes `ma_fast` (short window) and `ma_slow` (long window). If `ma_fast > ma_slow`, the position is held (`1`); otherwise, exit to cash (`0`), with a time lag to prevent look-ahead bias.
2. **Grid search & scoring (`optimization.py`)**: evaluates `(ma_fast, ma_slow)` pairs with `ma_fast < ma_slow`, then computes a standardized composite `z_score`:
   - `0.4` × **Sharpe ratio** z-score
   - `0.4` × **strategy return** z-score
   - `0.2` × **max drawdown** z-score (penalizing deeper drawdowns according to the sign convention used)
3. **Local robustness (`optimization.py`)**: compares the `z_score` of the optimal pair (`RobustnessReport`) against its neighbors to check whether it sits on a stable plateau or an isolated spike.
4. **Visualization (`plotting.py`)**: 3D surface (`ma_fast`, `ma_slow`, `z_score`) highlighting the best pair.

## Project Structure
- `data.py`: price downloading (`yfinance`) and cleaning.
- `signals.py`: moving averages and positions.
- `backtest.py`: returns, equity curve, and performance metrics.
- `optimization.py`: backtest grid, `compute_z_score`, and `RobustnessReport`.
- `plotting.py`: 3D surface plot.
- `main.py`: entry point, chart export to `outputs/`, and summary `DataFrame` (including `excess_return`).

## Results (`AIR.PA`, since January 1, 2008)
| Metric | SMA Strategy (best pair) | Buy & Hold |
| :--- | :---: | :---: |
| Annualized return | 5.8% | 10.9% |

Over this long window including major shocks (2008–2009, COVID-19 in 2020), SMA trend-following lags behind raw buy-and-hold.

## Visualization

## Visualization

![Z-score heatmap for AIR.PA since 2008](outputs/AIR_PA_2008-01-01_heatmap.png)

