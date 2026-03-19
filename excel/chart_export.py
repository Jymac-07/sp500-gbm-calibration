import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def export_chart(test_data: pd.DataFrame, sim_paths: np.ndarray, output_path: str) -> None:
    """Save a matplotlib PNG of actual vs simulated paths for PPT embedding."""
    n      = len(test_data)
    sim    = sim_paths[:, :n]
    p5     = np.percentile(sim, 5,  axis=0)
    p50    = np.percentile(sim, 50, axis=0)
    p95    = np.percentile(sim, 95, axis=0)
    actual = test_data["Price"].values
    dates  = test_data.index

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.fill_between(dates, p5, p95, alpha=0.18, color="#ED7D31", label="GBM P5–P95 Range")
    ax.plot(dates, actual, color="#2E75B6", linewidth=2.2, label="Actual S&P 500", zorder=3)
    ax.plot(dates, p50,    color="#ED7D31", linewidth=1.8, linestyle="--",
            label="GBM Median (P50)", zorder=2)

    ax.set_title(
        "S&P 500 — Actual vs GBM Simulated Paths (Test Period)",
        fontsize=14, fontweight="bold", pad=14,
    )
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Index Level", fontsize=11)
    ax.legend(fontsize=10, framealpha=0.9)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=30, ha="right")

    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
