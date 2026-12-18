import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from optimization import RobustnessReport


def plot_z_score_surface(
    df: pd.DataFrame,
    report: RobustnessReport,
    ticker: str,
    start_date: str,
    output_path: str | None = None,
) -> None:
    """Trace une surface 3D (X=ma_fast, Y=ma_slow, Z=z_score) et met en évidence le meilleur couple."""
    # pivot : lignes = ma_fast (X), colonnes = ma_slow (Y)
    pivot = df["z_score"].unstack(level="ma_slow").sort_index(axis=0).sort_index(axis=1)

    x_vals = pivot.index.to_numpy(dtype=float)
    y_vals = pivot.columns.to_numpy(dtype=float)
    X, Y = np.meshgrid(x_vals, y_vals, indexing="ij")
    Z = pivot.to_numpy(dtype=float)

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        X,
        Y,
        Z,
        cmap="viridis",
        edgecolor="none",
        alpha=0.9,
    )

    best_fast, best_slow = report.best_pair
    if best_fast in pivot.index and best_slow in pivot.columns:
        best_z = float(pivot.loc[best_fast, best_slow])
        ax.scatter(
            [best_fast],
            [best_slow],
            [best_z],
            color="red",
            s=80,
            depthshade=False,
            label=f"Meilleur {report.best_pair}",
        )
        ax.legend(loc="upper left")

    ax.set_xlabel("ma_fast")
    ax.set_ylabel("ma_slow")
    ax.set_zlabel("z_score")
    ax.set_title(
        f"{ticker} (depuis {start_date}) — Surface z_score | robuste={report.is_robust}"
    )

    fig.colorbar(surf, ax=ax, shrink=0.65, pad=0.1, label="z_score")
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150)
    plt.show()
