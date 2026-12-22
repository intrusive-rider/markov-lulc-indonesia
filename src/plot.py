"""Generate SVG figures from data/markov_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "Natural Cover": "#1b7837",
    "Agriculture/Plantation": "#d95f02",
    "Urban": "#7570b3",
}
ISLAND_ORDER = ["Java", "Sumatra", "Kalimantan", "Papua"]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "svg.fonttype": "none",
        }
    )


def plot_trajectories(results: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    obs_years = [2014, 2019, 2024]
    proj_years = [2024, 2029, 2034, 2039, 2044]
    state_names = results["state_names"]
    islands_data = results["primary"]["islands"]

    for ax, island in zip(axes_flat, ISLAND_ORDER, strict=True):
        idata = islands_data[island]
        obs = np.array([idata["observed_vectors"][str(y)] for y in obs_years]) * 100.0
        proj = (
            np.array([idata["projections_from_2024"][str(y)]["v"] for y in proj_years])
            * 100.0
        )

        for idx, sname in enumerate(state_names):
            c = COLORS[sname]
            ax.plot(
                obs_years,
                obs[:, idx],
                color=c,
                linestyle="-",
                marker="o",
                markersize=3.5,
                linewidth=1.6,
                label=sname if island == "Java" else None,
            )
            ax.plot(
                proj_years,
                proj[:, idx],
                color=c,
                linestyle="--",
                marker="s",
                markersize=3.0,
                linewidth=1.4,
            )

        ax.axvline(2024, color="#555555", linestyle=":", linewidth=0.9)
        ax.set_title(island)
        ax.set_ylim(0, 102)
        ax.set_xticks([2014, 2019, 2024, 2029, 2034, 2039, 2044])
        ax.set_xticklabels(["14", "19", "24", "29", "34", "39", "44"])

    axes[0, 0].set_ylabel("Land-Cover Share (%)")
    axes[1, 0].set_ylabel("Land-Cover Share (%)")
    axes[1, 0].set_xlabel("Year (20xx)")
    axes[1, 1].set_xlabel("Year (20xx)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.text(
        0.5,
        0.01,
        "Solid lines: observed. Dashed lines: projected.",
        ha="center",
        fontsize=7.3,
        color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.93))
    out_path = out_dir / "island_trajectories.svg"
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_urban_vs_deforestation(results: dict, out_dir: Path) -> None:
    islands_data = results["primary"]["islands"]
    df_pp = []
    du_pp = []
    df_mha = []
    du_mha = []

    for island in ISLAND_ORDER:
        idata = islands_data[island]
        v0 = np.array(idata["projections_from_2024"]["2024"]["v"])
        v4 = np.array(idata["projections_from_2024"]["2044"]["v"])
        a0 = np.array(idata["projections_from_2024"]["2024"]["area_ha"]) / 1e6
        a4 = np.array(idata["projections_from_2024"]["2044"]["area_ha"]) / 1e6
        df_pp.append((v4[0] - v0[0]) * 100.0)
        du_pp.append((v4[2] - v0[2]) * 100.0)
        df_mha.append(a4[0] - a0[0])
        du_mha.append(a4[2] - a0[2])

    x = np.arange(len(ISLAND_ORDER))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9))

    b1 = ax1.bar(
        x - w / 2,
        df_pp,
        width=w,
        color=COLORS["Natural Cover"],
        label="Natural cover change",
    )
    b2 = ax1.bar(x + w / 2, du_pp, width=w, color=COLORS["Urban"], label="Urban change")
    ax1.axhline(0, color="#333333", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ISLAND_ORDER)
    ax1.set_ylim(-13.2, 7.8)
    ax1.set_ylabel("20-Year Shift (percentage points)")
    ax1.set_title("(a) Relative Share Shift (2024\u20132044)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.15 if h >= 0 else -0.15
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + offset,
                f"{h:+.1f}",
                ha="center",
                va=va,
                fontsize=7.0,
            )

    b3 = ax2.bar(x - w / 2, df_mha, width=w, color=COLORS["Natural Cover"])
    b4 = ax2.bar(x + w / 2, du_mha, width=w, color=COLORS["Urban"])
    ax2.axhline(0, color="#333333", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ISLAND_ORDER)
    ax2.set_ylim(-6.85, 1.45)
    ax2.set_ylabel("20-Year Area Change (million ha)")
    ax2.set_title("(b) Absolute Area Shift (2024\u20132044)")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.04 if h >= 0 else -0.04
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + offset,
                f"{h:+.2f}",
                ha="center",
                va=va,
                fontsize=7.0,
            )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    out_path = out_dir / "urban_vs_deforestation.svg"
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_backtest(results: dict, out_dir: Path) -> None:
    islands_data = results["primary"]["islands"]
    state_names = results["state_names"]
    x = np.arange(len(ISLAND_ORDER))
    w = 0.25

    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for idx, sname in enumerate(state_names):
        errs = [
            islands_data[isl]["backtest_2014_2019_to_2024"]["signed_error_pp"][idx]
            for isl in ISLAND_ORDER
        ]
        ax.bar(
            x + (idx - 1) * w,
            errs,
            width=w,
            color=COLORS[sname],
            label=sname,
        )

    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ISLAND_ORDER)
    ax.set_ylabel("Predicted \u2212 Observed 2024 (pp)")
    ax.set_title("Backtest Error: 2014\u20132019 Model vs. 2024 Observed")
    ax.legend(frameon=False, fontsize=7.0, loc="best")
    fig.tight_layout()
    out_path = out_dir / "backtest_validation.svg"
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"Wrote {out_path}")


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"


def main() -> None:
    setup_style()
    results = json.loads((DATA_DIR / "markov_results.json").read_text(encoding="utf-8"))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_trajectories(results, FIGURES_DIR)
    plot_urban_vs_deforestation(results, FIGURES_DIR)
    plot_backtest(results, FIGURES_DIR)


if __name__ == "__main__":
    main()
