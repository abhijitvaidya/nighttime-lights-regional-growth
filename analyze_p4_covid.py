#!/usr/bin/env python3
"""Sensitivity of the spatial aggregation endpoints to the 2020-21 transitions.

The five aggregation panels contain the pandemic contraction (2019 to 2020) and
rebound (2020 to 2021), and the European and Brazilian panels now run to 2023, which
includes France's 2023 street-lighting reductions. Both are large common movements in GDP and radiance, and
the national endpoint is a time-series slope estimated from eight or ten annual
transitions. This script rebuilds the same balanced panels as us_ladder.py,
brazil_ladder.py and eu_ladder.py, checks that it reproduces their frozen
natural-nesting values, and re-estimates the finest, intermediate and national
coefficients after dropping selected annual transitions. A transition is
labelled by its end year.

Outputs: output/p4_covid_endpoints.json, output/p4_leave_one_transition_out.csv
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from aggregation_utils import AGG_START, balanced_levels

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / ("p4_covid_endpoints.json" if AGG_START == 2014 else f"p4_covid_endpoints_{AGG_START}.json")
DROPS = {"all": [], "drop_2020_2021": [2020, 2021], "drop_2020": [2020],
         "drop_2021": [2021], "drop_2022": [2022], "drop_2023": [2023],
         "drop_2020_2021_2023": [2020, 2021, 2023]}


def slope(x, y):
    x = x - x.mean()
    return float(np.sum(x * (y - y.mean())) / np.sum(x * x))


def decomp(Y, L, years, drop):
    """Pooled (common retained), year-demeaned and common-share on kept transitions."""
    dy = np.diff(np.log(Y), axis=0)
    dl = np.diff(np.log(L), axis=0)
    keep = ~np.isin(np.asarray(years[1:]), drop)
    dy, dl = dy[keep], dl[keep]
    out = {"transitions": int(keep.sum()), "no_yearfe": slope(dl.ravel(), dy.ravel())}
    if Y.shape[1] > 1:
        out["yearfe"] = slope((dl - dl.mean(1, keepdims=True)).ravel(),
                              (dy - dy.mean(1, keepdims=True)).ravel())
        out["common_share"] = float(np.var(dl.mean(1)) / np.var(dl))
    return out


def ladder(levels, years):
    """levels: {'fine': (Y, L), 'intermediate': (Y, L, years), ...}."""
    result = {}
    for name, drop in DROPS.items():
        if drop and not set(drop) & set(years[1:]):
            continue
        row = {}
        for level, item in levels.items():
            Y, L, yrs = item
            row[level] = decomp(Y, L, yrs, drop)
        result[name] = row
    return result


def check(actual, expected, label):
    if not math.isclose(actual, expected, abs_tol=1e-9):
        raise SystemExit(f"{label}: rebuilt {actual} differs from frozen {expected}")


def us_panel():
    gaz = pd.read_csv(ROOT / "global_hsw/data/us/2023_Gaz_counties_national.txt", sep="\t")
    gaz.columns = [c.strip() for c in gaz.columns]
    area = gaz.set_index(gaz["GEOID"].astype(int))["ALAND"].to_dict()
    cp = pd.read_csv(ROOT / "global_hsw/data/us/us_county_panel.csv")
    cp["aland"] = cp["unit"].map(area)
    cp = cp.dropna(subset=["aland"])
    cp["totlum"] = cp["medmask_mean"] * cp["aland"]
    cp["state_fips"] = (cp["unit"] // 1000).astype(int)
    cp = cp[(cp["gdp"] > 0) & (cp["totlum"] > 0)]
    Y, L, _, _, yrs = balanced_levels(cp, "unit", "year", "gdp", "totlum", 6, True)
    st = cp.groupby(["state_fips", "year"]).agg(gdp=("gdp", "sum"), totlum=("totlum", "sum")).reset_index()
    Ys, Ls, _, _, yrs_s = balanced_levels(st, "state_fips", "year", "gdp", "totlum", 6, True)
    return {"fine": (Y, L, yrs), "intermediate": (Ys, Ls, yrs_s),
            "national": (Y.sum(1, keepdims=True), L.sum(1, keepdims=True), yrs)}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", s.lower())


ADM1_UF = {norm(k): v for k, v in {
    "Acre": "AC", "Alagoas": "AL", "Amapa": "AP", "Amazonas": "AM", "Bahia": "BA", "Ceara": "CE",
    "Distrito Federal": "DF", "Espirito Santo": "ES", "Goias": "GO", "Maranhao": "MA",
    "Mato Grosso": "MT", "Mato Grosso do Sul": "MS", "Minas Gerais": "MG", "Para": "PA",
    "Paraiba": "PB", "Parana": "PR", "Pernambuco": "PE", "Piaui": "PI", "Rio de Janeiro": "RJ",
    "Rio Grande do Norte": "RN", "Rio Grande do Sul": "RS", "Rondonia": "RO", "Roraima": "RR",
    "Santa Catarina": "SC", "Sao Paulo": "SP", "Sergipe": "SE", "Tocantins": "TO"}.items()}


def brazil_panel():
    br = ROOT / "global_hsw/data/brazil"
    ntl = pd.read_csv(br / "brazil_muni_ntl.csv").dropna(subset=["medmask_mean", "area_m2"])
    ntl["uf"] = ntl["adm1_name"].map(lambda x: ADM1_UF.get(norm(x)))
    ntl["key"] = ntl["adm2_name"].map(norm)
    ntl["totlum_mm"] = ntl["medmask_mean"] * ntl["area_m2"]
    ntl = ntl.dropna(subset=["uf"])
    lg = ntl.groupby(["uf", "key", "year"]).agg(totlum_mm=("totlum_mm", "sum")).reset_index()
    gdp = pd.read_csv(br / "brazil_pib_muni.csv")
    gdp["key"] = gdp["name"].map(norm)
    xw = gdp[["code7", "uf", "key"]].drop_duplicates()
    dup = xw.groupby(["uf", "key"]).size()
    xw = xw[~xw.set_index(["uf", "key"]).index.isin(dup[dup > 1].index)]
    m = (lg.merge(xw, on=["uf", "key"]).merge(gdp[["code7", "year", "pib_real"]], on=["code7", "year"]))
    m = m[(m["pib_real"] > 0) & (m["totlum_mm"] > 0)]
    Y, L, _, _, yrs = balanced_levels(m, "code7", "year", "pib_real", "totlum_mm", 6, True)
    cnt = m.groupby("code7")["year"].nunique()
    db = m[m["code7"].isin(cnt[cnt == m["year"].nunique()].index)]
    st = db.groupby(["uf", "year"]).agg(pib_real=("pib_real", "sum"), totlum_mm=("totlum_mm", "sum")).reset_index()
    Ys, Ls, _, _, yrs_s = balanced_levels(st, "uf", "year", "pib_real", "totlum_mm", 6, True)
    return {"fine": (Y, L, yrs), "intermediate": (Ys, Ls, yrs_s),
            "national": (Y.sum(1, keepdims=True), L.sum(1, keepdims=True), yrs)}


def eu_panels():
    eu = ROOT / "global_hsw/data/eurostat"
    gdp = pd.read_csv(eu / "eu_nuts3_gdp.csv")
    ntl = pd.read_csv(eu / "eu_nuts3_ntl.csv").dropna(subset=["medmask_mean", "area_m2"])
    ntl["country"] = ntl["nuts_id"].str[:2]
    ntl["totlum"] = ntl["medmask_mean"] * ntl["area_m2"]
    panels = {}
    for c in ("DE", "IT", "FR"):
        m = (gdp[gdp.country == c][["nuts_id", "year", "gdp_real"]]
             .merge(ntl[ntl.country == c][["nuts_id", "year", "totlum"]], on=["nuts_id", "year"]))
        m = m[(m["gdp_real"] > 0) & (m["totlum"] > 0)]
        Y, L, _, _, yrs = balanced_levels(m, "nuts_id", "year", "gdp_real", "totlum", 6, True)
        m["nuts1"] = m["nuts_id"].str[:3]
        cnt = m.groupby("nuts_id")["year"].nunique()
        mb = m[m["nuts_id"].isin(cnt[cnt == m["year"].nunique()].index)]
        g = mb.groupby(["nuts1", "year"]).agg(gdp_real=("gdp_real", "sum"), totlum=("totlum", "sum")).reset_index()
        Y1, L1, _, _, yrs1 = balanced_levels(g, "nuts1", "year", "gdp_real", "totlum", 6, True)
        panels[c] = {"fine": (Y, L, yrs), "intermediate": (Y1, L1, yrs1),
                     "national": (Y.sum(1, keepdims=True), L.sum(1, keepdims=True), yrs)}
    return panels


def main():
    frozen_us = json.loads((ROOT / "output/us_ladder_results.json").read_text())["natural"]
    frozen_br = json.loads((ROOT / "output/brazil_ladder_results.json").read_text())["natural"]
    frozen_eu = json.loads((ROOT / "output/eu_ladder_results.json").read_text())
    panels = {"US": (us_panel(), frozen_us, ("county", "state")),
              "BR": (brazil_panel(), frozen_br, ("municipality", "state"))}
    for c, p in eu_panels().items():
        panels[c] = (p, frozen_eu[c]["natural"], ("nuts3", "nuts1"))

    out = {"note": ("Transitions are labelled by end year. 'all' reproduces the frozen "
                    "natural-nesting values; fine and intermediate rungs are the actual "
                    "administrative units, national is the sum of the balanced fine units."),
           "panels": {}}
    loo_rows = []
    for name, (levels, frozen, (fine_key, mid_key)) in panels.items():
        years = levels["fine"][2]
        res = ladder(levels, years)
        if AGG_START == 2014:  # the ladder outputs are built on the main (2014) window
            check(res["all"]["fine"]["no_yearfe"], frozen[fine_key]["no_yearfe"], name + " fine")
            check(res["all"]["fine"]["yearfe"], frozen[fine_key]["yearfe"], name + " fine year FE")
            check(res["all"]["intermediate"]["no_yearfe"], frozen[mid_key]["no_yearfe"], name + " intermediate")
            check(res["all"]["national"]["no_yearfe"], frozen["country"]["common"], name + " national")
        out["panels"][name] = {"years": [int(y) for y in years],
                               "units": {"fine": fine_key, "intermediate": mid_key}, **res}
        # Symmetric influence check: drop each annual transition in turn.
        out["panels"][name]["leave_one_transition_out"] = {
            str(int(y)): {lev: decomp(*levels[lev], [y])["no_yearfe"] for lev in ("fine", "national")}
            for y in years[1:]}
        loo_rows.extend({"panel": name, "dropped_transition": int(y),
                         "national_slope": v["national"], "fine_slope": v["fine"],
                         "national_all_years": res["all"]["national"]["no_yearfe"]}
                        for y, v in ((int(k), v) for k, v in out["panels"][name]["leave_one_transition_out"].items()))
        if name == "US":
            # Chained-dollar county values do not add exactly to the published US total;
            # pair the same balanced-county light aggregate with BEA's published real GDP.
            us = pd.read_csv(ROOT / "global_hsw/data/us/us_national_real_gdp.csv").set_index("year")
            Yo = us.loc[[int(y) for y in years], "gdp_real_thousands_2017usd"].to_numpy(float)[:, None]
            Lo = levels["national"][1]
            out["panels"][name]["official_national"] = {
                k: decomp(Yo, Lo, years, drop)["no_yearfe"] for k, drop in DROPS.items()
                if not drop or set(drop) & set(years[1:])}
        a, b = res["all"], res["drop_2020_2021"]
        print(f"{name}: fine {a['fine']['no_yearfe']:.3f}->{b['fine']['no_yearfe']:.3f}  "
              f"yearFE {a['fine']['yearfe']:.3f}->{b['fine']['yearfe']:.3f}  "
              f"{mid_key} {a['intermediate']['no_yearfe']:.3f}->{b['intermediate']['no_yearfe']:.3f}  "
              f"national {a['national']['no_yearfe']:.3f}->{b['national']['no_yearfe']:.3f}")
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    loo = pd.DataFrame(loo_rows)
    loo["change_vs_all"] = loo["national_slope"] - loo["national_all_years"]
    loo.round(6).to_csv(ROOT / "output" / ("p4_leave_one_transition_out.csv" if AGG_START == 2014 else f"p4_leave_one_transition_out_{AGG_START}.csv"), index=False)
    print("written:", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
