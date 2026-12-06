#!/usr/bin/env python3
"""Bridge the US aggregation ladder to Gibson, Kim and Li (2024; revised 2026).

Gibson, Kim and Li estimate log-level models with spatial-unit and year fixed
effects. The aggregation ladder in this paper uses annual first differences and, in its
headline path, retains the national annual component. These are different
estimands. This script estimates both on the same balanced BEA/VIIRS county
panel and on state aggregates constructed from those counties.

Output: output/p4_gkl_bridge.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS, PooledOLS


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "p4_gkl_bridge.json"


def load_panel() -> pd.DataFrame:
    gazetteer = pd.read_csv(
        ROOT / "global_hsw" / "data" / "us" / "2023_Gaz_counties_national.txt",
        sep="\t",
    )
    gazetteer.columns = [column.strip() for column in gazetteer.columns]
    area = gazetteer.set_index(gazetteer["GEOID"].astype(int))["ALAND"].to_dict()

    panel = pd.read_csv(ROOT / "global_hsw" / "data" / "us" / "us_county_panel.csv")
    panel["area"] = panel["unit"].map(area)
    panel["light"] = panel["medmask_mean"] * panel["area"]
    panel["state"] = (panel["unit"] // 1000).astype(int)
    return panel.loc[
        panel["gdp"].gt(0) & panel["light"].gt(0),
        ["unit", "state", "year", "gdp", "light"],
    ].copy()


def balanced(panel: pd.DataFrame, unit: str, start: int, end: int) -> pd.DataFrame:
    years = list(range(start, end + 1))
    subset = panel.loc[panel["year"].between(start, end)].copy()
    counts = subset.groupby(unit)["year"].nunique()
    keep = counts[counts.eq(len(years))].index
    subset = subset.loc[subset[unit].isin(keep)]
    subset = subset.drop_duplicates([unit, "year"])
    return subset.sort_values([unit, "year"])


def clustered_fit(panel: pd.DataFrame, unit: str) -> dict:
    data = panel.copy()
    data["log_gdp"] = np.log(data["gdp"])
    data["log_light"] = np.log(data["light"])
    indexed = data.set_index([unit, "year"])[["log_gdp", "log_light"]].sort_index()

    levels = PanelOLS(
        indexed["log_gdp"],
        indexed[["log_light"]],
        entity_effects=True,
        time_effects=True,
    ).fit(cov_type="clustered", cluster_entity=True)

    changes = indexed.groupby(level=0).diff().dropna()
    changes = changes.rename(columns={"log_gdp": "dlog_gdp", "log_light": "dlog_light"})
    changes["constant"] = 1.0
    common = PooledOLS(
        changes["dlog_gdp"],
        changes[["constant", "dlog_light"]],
    ).fit(cov_type="clustered", cluster_entity=True)
    within_year = PanelOLS(
        changes["dlog_gdp"],
        changes[["dlog_light"]],
        time_effects=True,
    ).fit(cov_type="clustered", cluster_entity=True)

    light_matrix = indexed["log_light"].unstack("year").to_numpy()
    dlight = np.diff(light_matrix, axis=1)
    common_share = 1.0 - (
        np.square(dlight - dlight.mean(axis=0, keepdims=True)).sum()
        / np.square(dlight - dlight.mean()).sum()
    )

    return {
        "n_units": int(data[unit].nunique()),
        "n_years": int(data["year"].nunique()),
        "n_observations": int(len(data)),
        "levels_unit_year_fe": {
            "coefficient": float(levels.params["log_light"]),
            "se_cluster_unit": float(levels.std_errors["log_light"]),
            "within_r2": float(levels.rsquared_within),
        },
        "annual_change_common_retained": {
            "coefficient": float(common.params["dlog_light"]),
            "se_cluster_unit": float(common.std_errors["dlog_light"]),
        },
        "annual_change_year_fe": {
            "coefficient": float(within_year.params["dlog_light"]),
            "se_cluster_unit": float(within_year.std_errors["dlog_light"]),
        },
        "light_growth_common_share": float(common_share),
    }


def fast_estimates(lg: np.ndarray, ll: np.ndarray) -> tuple:
    """Three Table 5 slopes for a balanced unit-by-year matrix of log GDP (lg) and log light (ll)."""
    def tw(m):  # two-way within transform, exact for a balanced panel
        return m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + m.mean()
    y, x = tw(lg), tw(ll)
    levels = (x * y).sum() / (x * x).sum()
    dy, dx = np.diff(lg, axis=1), np.diff(ll, axis=1)
    xc, yc = dx - dx.mean(), dy - dy.mean()
    common = (xc * yc).sum() / (xc * xc).sum()
    xw, yw = dx - dx.mean(0, keepdims=True), dy - dy.mean(0, keepdims=True)
    within = (xw * yw).sum() / (xw * xw).sum()
    return levels, common, within


def paired_state_bootstrap(counties: pd.DataFrame, draws: int = 9999, seed: int = 20261127) -> dict:
    """Resample states with replacement; refit county and state slopes in the same draw.

    Returns the state-minus-county difference for each Table 5 slope with a 95 percent percentile interval.
    The draws condition on the calendar years; they describe sensitivity to state composition."""
    years = sorted(counties["year"].unique())
    lg = np.log(counties.pivot(index="unit", columns="year", values="gdp")[years])
    ll = np.log(counties.pivot(index="unit", columns="year", values="light")[years])
    st = counties.drop_duplicates("unit").set_index("unit")["state"].reindex(lg.index)
    states = sorted(st.unique())
    cg = {s_: lg[st == s_].to_numpy() for s_ in states}
    cl = {s_: ll[st == s_].to_numpy() for s_ in states}
    gdp = counties.pivot(index="unit", columns="year", values="gdp")[years]
    light = counties.pivot(index="unit", columns="year", values="light")[years]
    sg = {s_: np.log(gdp[st == s_].sum().to_numpy()) for s_ in states}
    sl = {s_: np.log(light[st == s_].sum().to_numpy()) for s_ in states}
    full_c = fast_estimates(lg.to_numpy(), ll.to_numpy())
    full_s = fast_estimates(np.vstack([sg[s_] for s_ in states]), np.vstack([sl[s_] for s_ in states]))
    rng = np.random.default_rng(seed)
    diffs = np.empty((draws, 3))
    for k in range(draws):
        pick = rng.choice(states, len(states))
        c = fast_estimates(np.vstack([cg[s_] for s_ in pick]), np.vstack([cl[s_] for s_ in pick]))
        s2 = fast_estimates(np.vstack([sg[s_] for s_ in pick]), np.vstack([sl[s_] for s_ in pick]))
        diffs[k] = np.subtract(s2, c)
    names = ["levels_unit_year_fe", "annual_change_common_retained", "annual_change_year_fe"]
    return {"draws": draws, "seed": seed, "n_states": len(states),
            "full_sample_county": dict(zip(names, map(float, full_c))),
            "full_sample_state": dict(zip(names, map(float, full_s))),
            "state_minus_county": {n: {"difference": float(full_s[i] - full_c[i]),
                                       "ci95": [float(np.quantile(diffs[:, i], 0.025)), float(np.quantile(diffs[:, i], 0.975))],
                                       "share_draws_positive": float((diffs[:, i] > 0).mean())}
                                   for i, n in enumerate(names)}}


def aggregate_states(counties: pd.DataFrame) -> pd.DataFrame:
    return (
        counties.groupby(["state", "year"], as_index=False)
        .agg(gdp=("gdp", "sum"), light=("light", "sum"))
    )


def main() -> None:
    source = load_panel()
    results = {}
    for start, end in [(2014, 2019), (2014, 2024)]:
        counties = balanced(source, "unit", start, end)
        states = aggregate_states(counties)
        label = f"{start}-{end}"
        results[label] = {
            "county": clustered_fit(counties, "unit"),
            "state": clustered_fit(states, "state"),
            "paired_state_bootstrap": paired_state_bootstrap(counties),
        }
        boot = results[label]["paired_state_bootstrap"]
        for scale in ("county", "state"):  # the numpy slopes reproduce the regression estimates
            for key in ("levels_unit_year_fe", "annual_change_common_retained", "annual_change_year_fe"):
                assert abs(boot[f"full_sample_{scale}"][key] - results[label][scale][key]["coefficient"]) < 1e-8, (label, scale, key)

    output = {
        "purpose": (
            "Compare the Gibson-Kim-Li log-level unit-and-year fixed-effects "
            "estimand with the annual-change estimands on identical data."
        ),
        "source": (
            "BEA county GDP and VIIRS VNL V2 annual median-masked radiance; "
            "total light equals mean radiance times Census land area."
        ),
        "comparison_note": (
            "Gibson, Kim and Li use 2012-2019 and 3,109 counties. The "
            "available replication panel begins in 2014, so 2014-2019 is the "
            "closest common-period comparison. State aggregates use the same "
            "balanced counties and exclude the District of Columbia."
        ),
        "periods": results,
    }
    OUT.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    print("written:", OUT)


if __name__ == "__main__":
    main()
