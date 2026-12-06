"""Join DOSE regional output to radiance over DOSE's own boundaries by GID_1 (no name matching).

Inputs:  data/dose/dose_panel.csv (build_dose_panel.py), data/dose/dose_gadm_ntl.csv (extract_dose_gadm_ntl.py)
Outputs: dose_matched_panel.csv (2014-2019, the main panel) and dose_matched_panel_2013.csv (2013-2019,
         robustness), each keeping regions with at least four years of positive output and radiance.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from p4_config import END, MAIN_START, MIN_YEARS

BASE = Path(__file__).resolve().parent
dose = pd.read_csv(BASE / "data/dose/dose_panel.csv")
ntl = pd.read_csv(BASE / "data/dose/dose_gadm_ntl.csv")
m = dose.merge(ntl[["GID_1", "year", "medmask_mean", "avg_mean"]], on=["GID_1", "year"], how="inner")
m = m[(m.grp_real_lcu > 0) & (m.medmask_mean > 0)].copy()
m["log_l"] = np.log(m.medmask_mean)
m["log_l_av"] = np.where(m.avg_mean > 0, np.log(m.avg_mean.where(m.avg_mean > 0)), np.nan)
m["unit"] = m.GID_1
for start, name in ((MAIN_START, "dose_matched_panel.csv"), (2013, "dose_matched_panel_2013.csv")):
    p = m[m.year.between(start, END)]
    n = p.groupby("GID_1").year.nunique()
    p = p[p.GID_1.isin(n[n >= MIN_YEARS].index)].sort_values(["iso3", "GID_1", "year"]).reset_index(drop=True)
    p.to_csv(BASE / name, index=False)
    print(f"{name}: {len(p)} region-years, {p.GID_1.nunique()} regions, {p.iso3.nunique()} countries, "
          f"{p.year.min()}-{p.year.max()}")
