#!/usr/bin/env python3
"""Estimate the US county GDP-on-lights coefficient by differencing horizon.

The exercise keeps the spatial units fixed and uses the maximal panel that is
balanced across all available years. For each horizon h, it pools every
overlapping h-year log difference and estimates a slope with an intercept. The
common national path is therefore retained, matching Table 4 of the paper.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PANEL = ROOT / "global_hsw" / "data" / "us" / "us_county_panel.csv"
OUTPUT = ROOT / "output" / "temporal_ladder_results.json"


def slope(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    x = x - x.mean()
    y = y - y.mean()
    return float(np.sum(x * y) / np.sum(x * x))


def balanced_levels() -> tuple[np.ndarray, np.ndarray, int, int]:
    panel = pd.read_csv(PANEL)
    gdp = panel.pivot(index="year", columns="unit", values="gdp").sort_index()
    lights = panel.pivot(
        index="year", columns="unit", values="medmask_mean"
    ).reindex(gdp.index)
    keep = (
        gdp.notna().all()
        & lights.notna().all()
        & gdp.gt(0).all()
        & lights.gt(0).all()
    )
    gdp = gdp.loc[:, keep]
    lights = lights.loc[:, keep]
    return gdp.to_numpy(), lights.to_numpy(), gdp.shape[1], gdp.shape[0]


def main() -> None:
    gdp, lights, n_units, n_years = balanced_levels()
    log_gdp = np.log(gdp)
    log_lights = np.log(lights)
    estimates = {}
    for horizon in range(1, n_years):
        dy = log_gdp[horizon:] - log_gdp[:-horizon]
        dx = log_lights[horizon:] - log_lights[:-horizon]
        estimates[str(horizon)] = slope(dx, dy)

    result = {
        "us_counties": {
            "N": n_units,
            "T": n_years,
            "by_horizon": estimates,
        }
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"written: {OUTPUT}")


if __name__ == "__main__":
    main()
