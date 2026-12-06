#!/usr/bin/env python3
"""Build the three manuscript figures.

The script reads only the frozen outputs in this repository.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

US = (0.12, 0.40, 0.70)
BR = (0.10, 0.55, 0.30)
DE = (0.50, 0.20, 0.60)
IT = (0.70, 0.35, 0.10)
FR = (0.25, 0.60, 0.60)
ORANGE = (0.80, 0.25, 0.10)
GREY = (0.45, 0.45, 0.45)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_json(relative: str):
    return json.loads((ROOT / relative).read_text())


def xy(rungs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    usable = [
        row for row in rungs
        if row.get(key) is not None and not pd.isna(row.get(key))
    ]
    return (
        np.asarray([row["G"] for row in usable]),
        np.asarray([row[key] for row in usable]),
    )


def country_distribution() -> None:
    ranking = load_json("global_hsw/results_subnational.json")["ranking_growth"]
    data = pd.DataFrame(ranking).sort_values("growth_psi").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    colours = [ORANGE if value < 0 else US for value in data["growth_psi"]]
    ax.bar(np.arange(len(data)), data["growth_psi"], color=colours,
           width=0.82, alpha=0.85)
    ax.axhline(0, color="black", lw=0.8)
    median = data["growth_psi"].median()
    ax.axhline(median, color=GREY, ls="--", lw=1,
               label=f"median = {median:+.3f}")
    ax.set_xlabel("country, ordered by estimated coefficient")
    ax.set_ylabel("within-country growth coefficient")
    ax.set_title("Subnational growth coefficients are dispersed around zero")
    ax.legend(frameon=False, fontsize=8.5)
    ax.text(
        0.01, 0.98,
        f"{(data.growth_psi < 0).sum()} of {len(data)} estimates are negative",
        transform=ax.transAxes, ha="left", va="top", fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(FIG / "p4_clean_country_distribution.png", dpi=200)
    plt.close(fig)


def aggregation_ladders() -> None:
    us = load_json("output/us_ladder_results.json")["random_ladder"]
    brazil = load_json("output/brazil_ladder_results.json")["random_ladder"]
    europe = load_json("output/eu_ladder_results.json")
    panels = [
        (us, "United States", US),
        (brazil, "Brazil", BR),
        (europe["DE"]["random_ladder"], "Germany", DE),
        (europe["IT"]["random_ladder"], "Italy", IT),
        (europe["FR"]["random_ladder"], "France", FR),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    for rungs, label, colour in panels:
        groups, coefficient = xy(rungs, "no_yearfe")
        axes[0].plot(groups, coefficient, "o-", color=colour, label=label,
                     lw=1.6, ms=3.5)
        groups, common = xy(rungs, "common_share")
        axes[1].plot(groups, common, "o-", color=colour, label=label,
                     lw=1.6, ms=3.5)
    for ax in axes:
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("number of spatial units")
    axes[0].axhline(0, ls=":", color=GREY, lw=0.8)
    axes[0].set_ylabel("growth coefficient, common national change retained")
    axes[0].set_title("(a) Coefficient changes with aggregation", fontsize=10.5)
    axes[1].set_ylabel("national-common share of light-growth variance")
    axes[1].set_title("(b) Common share rises with aggregation", fontsize=10.5)
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "p4_clean_aggregation_ladders.png", dpi=200)
    plt.close(fig)


def diagnostic_patterns() -> None:
    dose = pd.read_csv(ROOT / "output" / "scale_snr_per_country.csv")
    dose["src"] = "DOSE"
    eurostat = pd.read_csv(ROOT / "output" / "eurostat_snr_per_country.csv")
    eurostat["src"] = "Eurostat"
    columns = ["psi_sub", "psi_sub_avg", "signal_gdp", "src"]
    pool = (
        pd.concat([dose[columns], eurostat[columns]], ignore_index=True)
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["psi_sub", "signal_gdp"])
    )
    pool["logsig"] = np.log(pool["signal_gdp"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    for source, colour, marker in [("DOSE", US, "o"), ("Eurostat", ORANGE, "^")]:
        sample = pool.loc[pool.src.eq(source)]
        axes[0].scatter(sample["logsig"], sample["psi_sub"], s=22,
                        color=colour, alpha=0.7, marker=marker,
                        label=source, edgecolor="none")
    slope, intercept = np.polyfit(pool["logsig"], pool["psi_sub"], 1)
    grid = np.linspace(pool["logsig"].min(), pool["logsig"].max(), 50)
    axes[0].plot(grid, intercept + slope * grid, color="black", lw=1.4)
    axes[0].axhline(0, ls=":", color=GREY, lw=0.8)
    axes[0].set_xlabel("log cross-region GDP-growth dispersion")
    axes[0].set_ylabel("subnational growth coefficient")
    axes[0].set_title("(a) Larger outcome dispersion, larger coefficient", fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].set_ylim(-0.6, 0.6)

    bands = pool.dropna(subset=["psi_sub_avg"])
    masked = bands["psi_sub"].abs()
    average = bands["psi_sub_avg"].abs()
    axes[1].scatter(masked, average, s=22, color=GREY, alpha=0.7,
                    edgecolor="none")
    limit = max(masked.max(), average.max()) * 1.05
    axes[1].plot([0, limit], [0, limit], "k--", lw=1)
    axes[1].set_xlim(0, limit)
    axes[1].set_ylim(0, limit)
    axes[1].set_xlabel("absolute coefficient, masked band")
    axes[1].set_ylabel("absolute coefficient, unmasked average")
    share = (average < masked).mean()
    axes[1].set_title(f"(b) Noisier band is closer to zero in {share:.0%} of cases", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "p4_clean_signal_noise_patterns.png", dpi=200)
    plt.close(fig)


def main() -> None:
    country_distribution()
    aggregation_ladders()
    diagnostic_patterns()
    print("Wrote three figures to", FIG)


if __name__ == "__main__":
    main()
