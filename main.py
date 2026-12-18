from pathlib import Path

import pandas as pd

from data import clean_prices, fetch_prices
from optimization import (
    RobustnessReport,
    compute_z_score,
    evaluate_robustness,
    run_grid_backtest,
)
from plotting import plot_z_score_surface


def report_to_dataframe(
    ticker: str,
    start_date: str,
    report: RobustnessReport,
    scored_df: pd.DataFrame,
    out_path: str | Path | None = None,
) -> pd.DataFrame:
    """Retourne un DataFrame résumé incluant le rendement et l'excess_return du meilleur couple."""
    best_row = scored_df.loc[report.best_pair]

    strategy_return = float(best_row["strategy_total_return"])
    bh_return = float(best_row["buy_and_hold_total_return"])
    excess_return = strategy_return - bh_return

    return pd.DataFrame(
        [
            {
                "ticker": ticker,
                "start_date": start_date,
                "best_pair": report.best_pair,
                "z_score": round(report.best_z, 3),
                "strategy_total_return": round(strategy_return, 4),
                "buy_and_hold_total_return": round(bh_return, 4),
                "excess_return": round(excess_return, 4),
                "sharpe_ratio": round(float(best_row["sharpe_ratio"]), 4),
                "max_drawdown": round(float(best_row["max_drawdown"]), 4),
                "n_neighbors": report.n_neighbors,
                "mean_drop": round(report.mean_drop, 3),
                "std_z": round(report.std_z, 3),
                "worst_z": round(report.worst_z, 3),
                "is_robust": report.is_robust,
                "plot_path": str(out_path) if out_path is not None else None,
            }
        ]
    )


def run_asset_analysis(
    ticker: str,
    start_date: str,
    end_date: str | None = None,
    fast_values: range | list[int] = range(5, 31, 1),
    slow_values: range | list[int] = range(20, 101, 1),
    output_dir: str = "outputs",
) -> pd.DataFrame:
    prices = clean_prices(fetch_prices(ticker, start=start_date, end=end_date))
    raw_results = run_grid_backtest(
        prices,
        fast_values=fast_values,
        slow_values=slow_values,
    )
    scored_df = compute_z_score(raw_results)

    report = evaluate_robustness(
        scored_df,
        radius=1,
        max_drop=1.0,
        min_neighbor_z=0.0,
    )

    out_path = Path(output_dir) / f"{ticker.replace('.', '_')}_{start_date}_heatmap.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_z_score_surface(
        scored_df,
        report,
        ticker=ticker,
        start_date=start_date,
        output_path=str(out_path),
    )
    return report_to_dataframe(
        ticker=ticker,
        start_date=start_date,
        report=report,
        scored_df=scored_df,
        out_path=out_path,
    )


if __name__ == "__main__":
    assets = [
        ("AIR.PA", "2008-01-01"),
    ]
    summary_df = pd.concat(
        [
            run_asset_analysis(
                ticker=ticker,
                start_date=start_date,
                end_date="2026-12-18",
                fast_values=range(5, 61, 5),
                slow_values=range(20, 261, 10),
            )
            for ticker, start_date in assets
        ],
        ignore_index=True,
    )
    print(summary_df.to_string(index=False))

