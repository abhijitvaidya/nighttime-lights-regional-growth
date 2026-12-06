#!/usr/bin/env python3
"""Descriptive statistics for the primary DOSE/VIIRS panel.

Output: output/p4_descriptive_statistics.json
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "global_hsw"))
from p4_config import panel_path  # noqa: E402


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "p4_descriptive_statistics.json"


def describe(series: pd.Series) -> dict:
    values = series.dropna()
    quantiles = values.quantile([0.10, 0.50, 0.90])
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "sd": float(values.std()),
        "p10": float(quantiles.loc[0.10]),
        "median": float(quantiles.loc[0.50]),
        "p90": float(quantiles.loc[0.90]),
    }


def main() -> None:
    panel = pd.read_csv(panel_path(ROOT / "global_hsw"))
    panel = panel.sort_values(["GID_1", "year"])
    consecutive = panel.groupby("GID_1")["year"].diff().eq(1)
    panel["dlog_gdp"] = panel.groupby("GID_1")["log_y_lcu"].diff().where(consecutive)
    panel["dlog_light"] = panel.groupby("GID_1")["log_l"].diff().where(consecutive)
    output = {
        "panel": {
            "region_years": int(len(panel)),
            "regions": int(panel["GID_1"].nunique()),
            "countries": int(panel["iso3"].nunique()),
            "years": [int(panel["year"].min()), int(panel["year"].max())],
        },
        "variables": {
            "log_real_regional_gdp_lcu": describe(panel["log_y_lcu"]),
            "log_median_masked_radiance": describe(panel["log_l"]),
            "annual_log_gdp_change": describe(panel["dlog_gdp"]),
            "annual_log_radiance_change": describe(panel["dlog_light"]),
        },
    }
    OUT.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    print("written:", OUT)


if __name__ == "__main__":
    main()
