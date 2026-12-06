"""Compare the former name-matched geography with DOSE's own boundaries on common observations.

The former panel matched DOSE region names to FAO GAUL 2015 level-1 names (dose_matched_panel_gaul.csv,
frozen input, 2013-2019). The current panel joins radiance over DOSE's own polygons by GID_1. On region-years
present in both, this reports the agreement of the two radiance series and the annual coefficient (changes
demeaned within country-year, country-clustered) computed with each series on identical rows.

Output: results_p4_geography.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = Path(__file__).resolve().parent
old = pd.read_csv(BASE / "dose_matched_panel_gaul.csv")[["GID_1", "iso3", "year", "log_y_lcu", "log_l"]]
new = pd.read_csv(BASE / "dose_matched_panel_2013.csv")[["GID_1", "year", "log_l"]]
m = old.merge(new, on=["GID_1", "year"], suffixes=("_gaul", "_dose")).sort_values(["GID_1", "year"])


def annual(df, col):
    d = df.copy()
    d["dy"] = d.groupby("GID_1")["log_y_lcu"].diff(); d["dx"] = d.groupby("GID_1")[col].diff()
    d = d[d.groupby("GID_1")["year"].diff().eq(1)].dropna(subset=["dy", "dx"])
    for c in ("dy", "dx"):
        d[c] = d[c] - d.groupby(["iso3", "year"])[c].transform("mean")
    d = d[d.groupby("iso3")["GID_1"].transform("nunique") > 1]
    f = sm.OLS(d["dy"], d[["dx"]]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["iso3"])[0]})
    return d, {"psi": float(f.params["dx"]), "se_country": float(f.bse["dx"]), "n": int(f.nobs),
               "countries": int(d["iso3"].nunique())}


out = {"common_region_years": int(len(m)), "common_regions": int(m.GID_1.nunique()), "countries": int(m.iso3.nunique()),
       "log_radiance_correlation": float(np.corrcoef(m.log_l_gaul, m.log_l_dose)[0, 1]),
       "only_in_gaul_panel_regions": int(len(set(old.GID_1) - set(new.GID_1))),
       "only_in_dose_panel_regions": int(len(set(new.GID_1) - set(old.GID_1)))}
for start in (2013, 2014):
    sub = m[m.year >= start]
    dg, rg = annual(sub, "log_l_gaul"); dd, rd = annual(sub, "log_l_dose")
    out[f"from_{start}"] = {"gaul_geometry": rg, "dose_geometry": rd,
                            "annual_change_correlation": float(np.corrcoef(dg["dx"], dd["dx"])[0, 1])}
(BASE / "results_p4_geography.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
