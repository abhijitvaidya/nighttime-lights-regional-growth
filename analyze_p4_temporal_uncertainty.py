#!/usr/bin/env python3
"""Clustered uncertainty for the US temporal-difference ladder.

The existing temporal ladder reports point estimates. This script reconstructs
the same balanced 2014-2024 county panel and reports county-clustered standard
errors for overlapping h-year differences.

Output: output/p4_temporal_uncertainty.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from aggregation_utils import balanced_levels


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "p4_temporal_uncertainty.json"


def load_levels() -> tuple[np.ndarray, np.ndarray, int, int]:
    gazetteer = pd.read_csv(
        ROOT / "global_hsw" / "data" / "us" / "2023_Gaz_counties_national.txt",
        sep="\t",
    )
    gazetteer.columns = [column.strip() for column in gazetteer.columns]
    area = gazetteer.set_index(gazetteer["GEOID"].astype(int))["ALAND"].to_dict()
    panel = pd.read_csv(ROOT / "global_hsw" / "data" / "us" / "us_county_panel.csv")
    panel["area"] = panel["unit"].map(area)
    panel["light"] = panel["medmask_mean"] * panel["area"]
    panel = panel.loc[panel["gdp"].gt(0) & panel["light"].gt(0)]
    return balanced_levels(panel, "unit", "year", "gdp", "light", min_T=6)


def estimate(log_y: np.ndarray, log_l: np.ndarray, horizon: int) -> dict:
    d_y = log_y[horizon:] - log_y[:-horizon]
    d_l = log_l[horizon:] - log_l[:-horizon]
    n_transitions, n_units = d_y.shape
    outcome = d_y.ravel()
    regressor = d_l.ravel()
    groups = np.tile(np.arange(n_units), n_transitions)
    fit = sm.OLS(outcome, sm.add_constant(regressor)).fit(
        cov_type="cluster",
        cov_kwds={"groups": groups, "use_correction": True},
    )
    return {
        "coefficient": float(fit.params[1]),
        "se_cluster_county": float(fit.bse[1]),
        "n_observations": int(len(outcome)),
        "n_counties": int(n_units),
        "n_overlapping_transitions": int(n_transitions),
    }


def main() -> None:
    y, light, n_units, n_years = load_levels()
    log_y = np.log(y)
    log_l = np.log(light)
    horizons = {
        str(horizon): estimate(log_y, log_l, horizon)
        for horizon in range(1, n_years)
    }
    output = {
        "design": (
            "OLS of overlapping h-year log GDP changes on h-year log total-light "
            "changes with an intercept; standard errors clustered by county."
        ),
        "n_counties": int(n_units),
        "n_years": int(n_years),
        "by_horizon": horizons,
    }
    OUT.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    print("written:", OUT)


if __name__ == "__main__":
    main()
