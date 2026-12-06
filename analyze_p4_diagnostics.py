#!/usr/bin/env python3
"""Cross-country diagnostic patterns reported in Section 8.

For each country with a balanced regional panel, the script estimates the
year-demeaned annual GDP-on-lights coefficient with the median-masked and the
unmasked-average VIIRS bands, and the dispersion of year-demeaned regional GDP
growth. It does this for the DOSE panel and for the exact-boundary Eurostat
NUTS2 panel, then pools the two sources.

Inputs:  global_hsw/dose_matched_panel.csv
         global_hsw/nuts2_panel.csv (written by global_hsw/analyze_nuts_eurostat.py)
Outputs: output/scale_snr_per_country.csv
         output/eurostat_snr_per_country.csv
         output/p4_diagnostics.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "global_hsw"))
from p4_config import panel_path  # noqa: E402
import statsmodels.api as sm
from scipy import stats

from aggregation_utils import growth_decomp

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"


# Eurostat country codes to ISO3, for clustering countries present in both sources.
NUTS_ISO3 = {"AT": "AUT", "BE": "BEL", "BG": "BGR", "CH": "CHE", "CY": "CYP", "CZ": "CZE", "DE": "DEU",
             "DK": "DNK", "EE": "EST", "EL": "GRC", "ES": "ESP", "FI": "FIN", "FR": "FRA", "HR": "HRV",
             "HU": "HUN", "IE": "IRL", "IS": "ISL", "IT": "ITA", "LI": "LIE", "LT": "LTU", "LU": "LUX",
             "LV": "LVA", "ME": "MNE", "MK": "MKD", "MT": "MLT", "NL": "NLD", "NO": "NOR", "PL": "POL",
             "PT": "PRT", "RO": "ROU", "RS": "SRB", "SE": "SWE", "SI": "SVN", "SK": "SVK", "TR": "TUR",
             "UK": "GBR", "AL": "ALB"}


def balanced_or_none(df, unit, time, ylev, llev, min_T):
    """Balanced rectangle maximising N times T, or None when none exists."""
    data = df[[unit, time, ylev, llev]].dropna()
    data = data[(data[ylev] > 0) & (data[llev] > 0)]
    years = sorted(data[time].unique())
    best = None
    for start in range(len(years)):
        for end in range(start + min_T - 1, len(years)):
            window = years[start:end + 1]
            counts = data[data[time].isin(window)].groupby(unit)[time].nunique()
            keep = counts[counts == len(window)].index
            score = len(keep) * len(window)
            if len(keep) >= 4 and (best is None or score > best[0]):
                best = (score, window, list(keep))
    if best is None:
        return None
    _, window, keep = best
    data = data[data[unit].isin(keep) & data[time].isin(window)].sort_values([unit, time])
    return (data.pivot(index=time, columns=unit, values=ylev).values,
            data.pivot(index=time, columns=unit, values=llev).values,
            len(keep), len(window))


def dose_per_country(dose: pd.DataFrame, min_N=5, min_T=5) -> pd.DataFrame:
    rows = []
    for iso, g in dose.groupby("iso3"):
        g = g.assign(y=np.exp(g["log_y_lcu"]), lm=np.exp(g["log_l"]), la=np.exp(g["log_l_av"]))
        masked = balanced_or_none(g, "GID_1", "year", "y", "lm", min_T)
        if masked is None:
            continue
        Y, Lm, n, t = masked
        if n < min_N or t < min_T:
            continue
        average = balanced_or_none(g, "GID_1", "year", "y", "la", min_T)
        psi_avg = growth_decomp(average[0], average[1])["yearfe"] if average else np.nan
        dy = np.diff(np.log(Y), axis=0)
        dyc = dy - dy.mean(axis=1, keepdims=True)
        dlm = np.diff(np.log(Lm), axis=0)
        noise_band = np.nan
        if average is not None and average[1].shape == Lm.shape:
            noise_band = float(np.var(np.diff(np.log(average[1]), axis=0) - dlm))
        rows.append({"iso3": iso, "N": n, "T": t,
                     "psi_sub": growth_decomp(Y, Lm)["yearfe"], "psi_sub_avg": psi_avg,
                     "signal_gdp": float(np.std(dyc)), "noise_band": noise_band,
                     "noise_lights": float(np.var(dlm - dlm.mean(axis=1, keepdims=True)))})
    snr = pd.DataFrame(rows)
    snr = snr[np.isfinite(snr["psi_sub"])].copy()
    snr["log_signal"] = np.log(snr["signal_gdp"])
    snr["log_noise"] = np.log(snr["noise_lights"])
    return snr


def demeaned_changes(df, unit, year, ly, lm, la):
    """Consecutive-year changes within unit, demeaned by year."""
    d = df[[unit, year, ly, lm, la]].dropna().sort_values([unit, year])
    rows = []
    for _, g in d.groupby(unit):
        yr = g[year].values
        for k in range(1, len(g)):
            if yr[k] - yr[k - 1] == 1:
                rows.append((yr[k], g[ly].iloc[k] - g[ly].iloc[k - 1],
                             g[lm].iloc[k] - g[lm].iloc[k - 1],
                             g[la].iloc[k] - g[la].iloc[k - 1]))
    D = pd.DataFrame(rows, columns=[year, "dy", "dlm", "dla"])
    for c in ["dy", "dlm", "dla"]:
        D[c] = D[c] - D.groupby(year)[c].transform("mean")
    return D


def eurostat_per_country(eu: pd.DataFrame, min_N=4, min_T=5) -> pd.DataFrame:
    rows = []
    for country, g in eu.groupby("country"):
        D = demeaned_changes(g, "nuts_id", "year", "log_y", "log_l", "log_l_av")
        if D.empty:
            continue
        n_regions, n_years = g["nuts_id"].nunique(), g["year"].nunique()
        if n_regions < min_N or n_years < min_T or np.sum(D["dlm"] ** 2) == 0:
            continue
        rows.append({"country": country, "N": n_regions, "T": n_years,
                     "psi_sub": np.sum(D["dlm"] * D["dy"]) / np.sum(D["dlm"] ** 2),
                     "psi_sub_avg": np.sum(D["dla"] * D["dy"]) / np.sum(D["dla"] ** 2),
                     "signal_gdp": float(np.std(D["dy"]))})
    snr = pd.DataFrame(rows)
    snr["log_signal"] = np.log(snr["signal_gdp"])
    return snr


def main() -> None:
    dose = pd.read_csv(panel_path(ROOT / "global_hsw"))
    eu = pd.read_csv(ROOT / "global_hsw" / "nuts2_panel.csv")
    snr_dose = dose_per_country(dose)
    snr_eu = eurostat_per_country(eu[eu["gdp"] > 0])
    snr_dose.to_csv(OUT / "scale_snr_per_country.csv", index=False)
    snr_eu.to_csv(OUT / "eurostat_snr_per_country.csv", index=False)

    pool = pd.concat([
        snr_dose[["iso3", "psi_sub", "psi_sub_avg", "signal_gdp"]].assign(source="DOSE"),
        snr_eu[["psi_sub", "psi_sub_avg", "signal_gdp"]].assign(
            source="Eurostat", iso3=snr_eu["country"].map(NUTS_ISO3)),
    ], ignore_index=True)
    assert pool["iso3"].notna().all(), "unmapped Eurostat country code"
    pool["log_signal"] = np.log(pool["signal_gdp"])
    pool = pool.replace([np.inf, -np.inf], np.nan).dropna(subset=["psi_sub", "log_signal"])

    rho_all = stats.spearmanr(pool["log_signal"], pool["psi_sub"])
    rho_dose = stats.spearmanr(snr_dose["log_signal"], snr_dose["psi_sub"])
    X = sm.add_constant(pd.DataFrame({
        "log_signal": pool["log_signal"],
        "eurostat": (pool["source"] == "Eurostat").astype(float),
    }))
    classical = sm.OLS(pool["psi_sub"], X).fit()
    robust = sm.OLS(pool["psi_sub"], X).fit(cov_type="HC1")
    # Some countries appear twice (DOSE and Eurostat), so also cluster by country.
    clustered = sm.OLS(pool["psi_sub"], X).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(pool["iso3"])[0]})
    bands = pool[["iso3", "psi_sub", "psi_sub_avg"]].dropna()
    wilcoxon = stats.wilcoxon(bands["psi_sub"].abs(), bands["psi_sub_avg"].abs())
    # One observation per country: average the absolute coefficients across sources.
    per_country = bands.assign(m=bands["psi_sub"].abs(), a=bands["psi_sub_avg"].abs()).groupby("iso3")[["m", "a"]].mean()
    wilcoxon_country = stats.wilcoxon(per_country["m"], per_country["a"])

    out = {
        "countries": {"dose": int(len(snr_dose)), "eurostat": int(len(snr_eu)),
                      "pooled": int(len(pool))},
        "note": ("DOSE countries need a balanced panel of at least five regions and five "
                 "years; the Figure 1 distribution needs only five regions and annual "
                 "changes, so it covers more countries."),
        "spearman_pooled": {"rho": float(rho_all.statistic), "p": float(rho_all.pvalue),
                            "n": int(len(pool))},
        "spearman_dose": {"rho": float(rho_dose.statistic), "p": float(rho_dose.pvalue),
                          "n": int(len(snr_dose))},
        "regression_log_signal_with_source": {
            "coef": float(classical.params["log_signal"]),
            "t_classical": float(classical.tvalues["log_signal"]),
            "t_hc1": float(robust.tvalues["log_signal"]),
            "p_hc1": float(robust.pvalues["log_signal"]),
            "t_country_cluster": float(clustered.tvalues["log_signal"]),
            "p_country_cluster": float(clustered.pvalues["log_signal"]),
            "n_country_clusters": int(pool["iso3"].nunique()),
            "n": int(classical.nobs),
        },
        "band_comparison": {
            "n": int(len(bands)),
            "share_average_closer_to_zero": float(
                (bands["psi_sub_avg"].abs() < bands["psi_sub"].abs()).mean()),
            "wilcoxon_p": float(wilcoxon.pvalue),
            "n_countries": int(len(per_country)),
            "share_average_closer_to_zero_by_country": float((per_country["a"] < per_country["m"]).mean()),
            "wilcoxon_p_by_country": float(wilcoxon_country.pvalue),
            "mean_abs_masked": float(bands["psi_sub"].abs().mean()),
            "mean_abs_average": float(bands["psi_sub_avg"].abs().mean()),
        },
    }
    (OUT / "p4_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
