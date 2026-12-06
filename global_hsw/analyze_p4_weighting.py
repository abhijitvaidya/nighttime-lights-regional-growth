#!/usr/bin/env python3
"""Country-weighting checks for the pooled DOSE growth estimate.

The headline pooled regression gives every region-year equal weight. This script
adds an equal-country-weighted version, a simple distribution of country-specific
coefficients, and leave-one-country-out estimates. It reads only the frozen
matched panel produced by analyze_subnational_multicountry.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p4_config import out_name, panel_path  # noqa: E402


BASE = Path(__file__).resolve().parent
PANEL = panel_path(BASE)
OUTPUT = BASE / out_name("results_p4_weighting.json")


def growth_panel() -> pd.DataFrame:
    d = pd.read_csv(PANEL).sort_values(["GID_1", "year"]).copy()
    d["dy"] = d.groupby("GID_1")["log_y_lcu"].diff()
    d["dx"] = d.groupby("GID_1")["log_l"].diff()
    d["gap"] = d.groupby("GID_1")["year"].diff()
    d = d.loc[d["gap"].eq(1)].dropna(subset=["dy", "dx"]).copy()
    for col in ["dy", "dx"]:
        d[col + "_d"] = d[col] - d.groupby(["iso3", "year"])[col].transform("mean")
    counts = d.groupby("iso3").size()
    d["country_weight"] = d["iso3"].map(1.0 / counts)
    return d


def fit(d: pd.DataFrame, weighted: bool) -> dict:
    x = d[["dx_d"]]
    if weighted:
        model = sm.WLS(d["dy_d"], x, weights=d["country_weight"])
    else:
        model = sm.OLS(d["dy_d"], x)
    result = model.fit(cov_type="cluster", cov_kwds={"groups": d["GID_1"]})
    return {
        "psi": float(result.params["dx_d"]),
        "se_cluster_unit": float(result.bse["dx_d"]),
        "p": float(result.pvalues["dx_d"]),
        "n": int(result.nobs),
        "n_countries": int(d["iso3"].nunique()),
        "n_units": int(d["GID_1"].nunique()),
    }


def main() -> None:
    d = growth_panel()
    loo = {}
    for iso in sorted(d["iso3"].unique()):
        loo[iso] = fit(d.loc[d["iso3"].ne(iso)], weighted=False)["psi"]

    source = json.loads((BASE / out_name("results_subnational.json")).read_text())
    country_psi = [
        value["growth_yearfe"]["psi"]
        for value in source["per_country"].values()
        if value.get("growth_yearfe")
    ]

    out = {
        "design": (
            "Annual log changes demeaned within country-year. Unweighted OLS gives "
            "each region-year equal weight; weighted WLS gives each country total "
            "weight one. Standard errors cluster by region."
        ),
        "region_weighted": fit(d, weighted=False),
        "equal_country_weighted": fit(d, weighted=True),
        "country_specific_distribution": {
            "n": len(country_psi),
            "mean": float(np.mean(country_psi)),
            "median": float(np.median(country_psi)),
            "negative_share": float(np.mean(np.asarray(country_psi) < 0)),
            "interquartile_range": [
                float(np.quantile(country_psi, 0.25)),
                float(np.quantile(country_psi, 0.75)),
            ],
        },
        "leave_one_country_out": {
            "min": float(min(loo.values())),
            "max": float(max(loo.values())),
            "mean": float(np.mean(list(loo.values()))),
            "estimates": loo,
        },
    }
    OUTPUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"written: {OUTPUT}")


if __name__ == "__main__":
    main()
