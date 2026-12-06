#!/usr/bin/env python3
"""Bootstrap uncertainty for the fine and national aggregation endpoints.

The aggregation paths are descriptive. This script adds a two-way nonparametric
bootstrap that resamples fine spatial units and annual transitions independently.
It preserves common shocks within each resampled transition and reports percentile
intervals for the two endpoints printed in the main manuscript.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from aggregation_utils import balanced_levels, growth_decomp


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "p4_endpoint_uncertainty.json"
RNG = np.random.default_rng(20260712)
N_BOOT = 999


def slope(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    x = x - x.mean()
    denominator = x @ x
    return float(x @ (y - y.mean()) / denominator) if denominator > 0 else np.nan


def summary(draws: list[float]) -> dict:
    values = np.asarray(draws, dtype=float)
    values = values[np.isfinite(values)]
    return {
        "n_boot": int(len(values)),
        "bootstrap_se": float(values.std(ddof=1)),
        "ci95_percentile": [
            float(np.quantile(values, 0.025)),
            float(np.quantile(values, 0.975)),
        ],
    }


def endpoint_bootstrap(Y: np.ndarray, L: np.ndarray) -> dict:
    """Resample fine units and common annual transitions."""
    T, N = Y.shape
    dy = np.diff(np.log(Y), axis=0)
    dl = np.diff(np.log(L), axis=0)
    fine_draws: list[float] = []
    national_draws: list[float] = []
    for _ in range(N_BOOT):
        units = RNG.integers(0, N, size=N)
        transitions = RNG.integers(0, T - 1, size=T - 1)
        fine_draws.append(slope(dl[np.ix_(transitions, units)],
                                dy[np.ix_(transitions, units)]))
        national_y = np.log(Y[:, units].sum(axis=1))
        national_l = np.log(L[:, units].sum(axis=1))
        national_draws.append(slope(np.diff(national_l)[transitions],
                                    np.diff(national_y)[transitions]))
    point = growth_decomp(Y, L)
    national_point = growth_decomp(Y.sum(axis=1, keepdims=True),
                                   L.sum(axis=1, keepdims=True))["common"]
    return {
        "N": int(N),
        "T": int(T),
        "design": (
            "Two-way nonparametric bootstrap: sample fine spatial units and annual "
            "transitions independently with replacement; retain all sampled units "
            "within a transition so national common shocks remain common."
        ),
        "fine": {"psi": float(point["no_yearfe"]), **summary(fine_draws)},
        "national": {"psi": float(national_point), **summary(national_draws)},
    }


def normalise(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", text.lower())


def us_panel() -> tuple[np.ndarray, np.ndarray]:
    data_dir = ROOT / "global_hsw" / "data" / "us"
    gazetteer = pd.read_csv(data_dir / "2023_Gaz_counties_national.txt", sep="\t")
    gazetteer.columns = [column.strip() for column in gazetteer.columns]
    area = gazetteer.set_index(gazetteer["GEOID"].astype(int))["ALAND"].to_dict()
    panel = pd.read_csv(data_dir / "us_county_panel.csv")
    panel["area"] = panel["unit"].map(area)
    panel["total_light"] = panel["medmask_mean"] * panel["area"]
    return balanced_levels(panel, "unit", "year", "gdp", "total_light", min_T=6)[:2]


def brazil_panel() -> tuple[np.ndarray, np.ndarray]:
    data_dir = ROOT / "global_hsw" / "data" / "brazil"
    state_codes = {normalise(name): code for name, code in {
        "Acre": "AC", "Alagoas": "AL", "Amapa": "AP", "Amazonas": "AM",
        "Bahia": "BA", "Ceara": "CE", "Distrito Federal": "DF",
        "Espirito Santo": "ES", "Goias": "GO", "Maranhao": "MA",
        "Mato Grosso": "MT", "Mato Grosso do Sul": "MS", "Minas Gerais": "MG",
        "Para": "PA", "Paraiba": "PB", "Parana": "PR", "Pernambuco": "PE",
        "Piaui": "PI", "Rio de Janeiro": "RJ", "Rio Grande do Norte": "RN",
        "Rio Grande do Sul": "RS", "Rondonia": "RO", "Roraima": "RR",
        "Santa Catarina": "SC", "Sao Paulo": "SP", "Sergipe": "SE",
        "Tocantins": "TO",
    }.items()}
    lights = pd.read_csv(data_dir / "brazil_muni_ntl.csv")
    lights = lights.dropna(subset=["medmask_mean", "area_m2"]).copy()
    lights["uf"] = lights["adm1_name"].map(lambda value: state_codes.get(normalise(value)))
    lights["key"] = lights["adm2_name"].map(normalise)
    lights["total_light"] = lights["medmask_mean"] * lights["area_m2"]
    lights = (
        lights.dropna(subset=["uf"])
        .groupby(["uf", "key", "year"], as_index=False)
        .agg(total_light=("total_light", "sum"))
    )
    gdp = pd.read_csv(data_dir / "brazil_pib_muni.csv")
    gdp["key"] = gdp["name"].map(normalise)
    crosswalk = gdp[["code7", "uf", "key"]].drop_duplicates()
    counts = crosswalk.groupby(["uf", "key"]).size()
    ambiguous = counts[counts.gt(1)].index
    crosswalk = crosswalk.loc[
        ~crosswalk.set_index(["uf", "key"]).index.isin(ambiguous)
    ]
    panel = (
        lights.merge(crosswalk, on=["uf", "key"], how="inner")
        .merge(gdp[["code7", "year", "pib_real"]], on=["code7", "year"], how="inner")
    )
    return balanced_levels(panel, "code7", "year", "pib_real", "total_light", min_T=6)[:2]


def european_panels() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    data_dir = ROOT / "global_hsw" / "data" / "eurostat"
    gdp = pd.read_csv(data_dir / "eu_nuts3_gdp.csv")
    lights = pd.read_csv(data_dir / "eu_nuts3_ntl.csv").dropna(
        subset=["medmask_mean", "area_m2"]
    )
    lights["country"] = lights["nuts_id"].str[:2]
    lights["total_light"] = lights["medmask_mean"] * lights["area_m2"]
    out = {}
    for country in ["DE", "IT", "FR"]:
        panel = gdp.loc[gdp.country.eq(country), ["nuts_id", "year", "gdp_real"]].merge(
            lights.loc[lights.country.eq(country), ["nuts_id", "year", "total_light"]],
            on=["nuts_id", "year"], how="inner",
        )
        out[country] = balanced_levels(
            panel, "nuts_id", "year", "gdp_real", "total_light", min_T=6
        )[:2]
    return out


def main() -> None:
    panels = {"US": us_panel(), "BR": brazil_panel(), **european_panels()}
    results = {country: endpoint_bootstrap(*panel) for country, panel in panels.items()}
    OUT.write_text(json.dumps({"n_boot_requested": N_BOOT, "panels": results}, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("written:", OUT)


if __name__ == "__main__":
    main()
