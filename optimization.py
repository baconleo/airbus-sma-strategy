from dataclasses import dataclass
import numpy as np
import pandas as pd

from backtest import add_equity_curve, add_returns, summarize_performance
from signals import add_moving_averages, add_positions

@dataclass()
class RobustnessReport:
    best_pair: tuple[int, int]
    best_z: float
    mean_drop: float
    std_z: float
    worst_z: float
    n_neighbors: int
    is_robust: bool


def closer_neighbor(
    df: pd.DataFrame,
    center: tuple[int, int] | None = None,
    radius: int = 1,
) -> list[tuple[int, int]]:
    """Retourne les couples (ma_fast, ma_slow) dans un rayon donné autour du meilleur couple."""
    if center is None:
        best_idx = df["z_score"].idxmax()
        center = (int(best_idx[0]), int(best_idx[1]))

    fast_c, slow_c = center
    neighbors = [
        (fast, slow)
        for fast in range(fast_c - radius, fast_c + radius + 1)
        for slow in range(slow_c - radius, slow_c + radius + 1)
        if fast < slow
    ]
    return neighbors


def evaluate_robustness(
    df: pd.DataFrame,
    radius: int = 1,
    max_drop: float = 1.0,
    min_neighbor_z: float = 0.0,) -> RobustnessReport:

    """Évalue la robustesse locale autour du meilleur couple (ma_fast, ma_slow)."""
    if df.empty:
        raise ValueError("The DF is empty")
    if df["z_score"].isna().all():
        raise ValueError
    best_idx = df["z_score"].idxmax()
    best_pair = (int(best_idx[0]), int(best_idx[1]))
    best_z = float(df.loc[best_idx, "z_score"])

    neighbors = closer_neighbor(df, center=best_pair, radius=radius)
    mask = df.index.isin(neighbors)
    sub_df = df.loc[mask]

    std_z = float(sub_df["z_score"].std()) if len(sub_df) > 1 else np.nan
    strict_neighbors = sub_df.drop(index=[best_idx], errors="ignore")

    if strict_neighbors.empty:
        return RobustnessReport(
            best_pair=best_pair,
            best_z=best_z,mean_drop=np.nan,
            std_z=std_z,worst_z=np.nan,
            n_neighbors=0,is_robust=False,)

    mean_drop = float(best_z - strict_neighbors["z_score"].mean())
    worst_z = float(strict_neighbors["z_score"].min())
    is_robust = bool((mean_drop <= max_drop) and (worst_z >= min_neighbor_z))

    return RobustnessReport(
        best_pair=best_pair,
        best_z=best_z,mean_drop=mean_drop,
        std_z=std_z,worst_z=worst_z,
        n_neighbors=len(strict_neighbors), is_robust=is_robust,)
def run_grid_backtest(
    df_prices: pd.DataFrame,
    fast_values: range | list[int],
    slow_values: range | list[int],
    initial_capital: float = 100.0,
) -> pd.DataFrame:
    """Exécute le backtest sur une grille (ma_fast, ma_slow) avec ma_fast < ma_slow."""
    rows: list[dict[str, float | int]] = []
    index_tuples: list[tuple[int, int]] = []

    for fast in fast_values:
        for slow in slow_values:
            if fast >= slow:
                continue
            df_sig = add_positions(add_moving_averages(df_prices, fast_window=fast, slow_window=slow))
            df_bt = add_equity_curve(add_returns(df_sig), initial_capital=initial_capital)
            metrics = summarize_performance(df_bt)
            index_tuples.append((fast, slow))
            rows.append(metrics)

    index = pd.MultiIndex.from_tuples(index_tuples, names=["ma_fast", "ma_slow"])
    return pd.DataFrame(rows, index=index)


def _z_col(series: pd.Series) -> pd.Series:
    s = series.astype(float)
    std = s.std()
    if pd.isna(std) or std == 0:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def compute_z_score(
    grid_df: pd.DataFrame,
    w_sharpe: float = 0.4,
    w_return: float = 0.4,
    w_drawdown: float = 0.2,
) -> pd.DataFrame:
    """Score composite combinant Sharpe, rendement total et max drawdown."""
    out = grid_df.copy()
    z_sharpe = _z_col(out["sharpe_ratio"])
    z_return = _z_col(out["strategy_total_return"])
    z_dd = _z_col(out["max_drawdown"])
    out["z_score"] = w_sharpe * z_sharpe + w_return * z_return + w_drawdown * z_dd
    return out