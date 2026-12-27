# markov-lulc-indonesia

Companion data, scripts, and figures for my paper, [_"Markov Chain Modeling of Land-Use Dynamics Across Indonesia's Major Islands"_](https://informatika.stei.itb.ac.id/~rinaldi.munir/AljabarGeometri/2026-2027/Makalah2026/Makalah-IF2123-Algeo-2026%20(55).pdf).

The paper is submitted for the IF2123 Linear and Geometric Algebra course at Bandung Institute of Technology (ITB). 

> Credit to my professor, Mr. Rinaldi Munir, for hosting the paper.

# Overview

Uses 30-meter annual land-cover and transition data from [MapBiomas Indonesia Collection 4.1](https://landy.mapbiomas.id/) spanning 1999–2024 to build $3 \times 3$ column-stochastic Markov chains across Java, Sumatra, Kalimantan, and Papua.

## Layout

```
.
├── data/
│   ├── mapbiomas_col4_raw.json
│   └── markov_results.json
├── figures/
│   ├── island_trajectories.svg
│   ├── urban_vs_deforestation.svg
│   └── backtest_validation.svg
└── src/
    ├── pyproject.toml                  # Project metadata and dependencies
    ├── uv.lock
    ├── fetch.py                        # Downloads raw data from the MapBiomas Platform API
    ├── analyze.py                      # Builds matrices, RAS balancing, eigen-analysis, and backtests
    └── plot_figures.py                 # Renders SVG figures
```

## How to run

> [!note]
> Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) \
> Dependencies: `httpx`, `numpy`, `matplotlib`.

From `src/`:

```bash
cd src
uv sync

# 1. [Optional] Re-download raw data
uv run python fetch.py

# 2. Run the analysis
uv run python analyze.py

# 3. Render figures
uv run python plot.py
```
