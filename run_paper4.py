#!/usr/bin/env python3
"""Verify or reproduce every result in the manuscript and supplement.

    python run_paper4.py                 verify inputs, frozen outputs and headline values
    python run_paper4.py --manuscript DIR  also check that each headline value is printed in DIR/main.md
                                         or DIR/supplement.md
    python run_paper4.py --rerun         rerun the analysis from the bundled inputs, then verify
    python run_paper4.py --from-source   also rebuild the DOSE and US panels and rerun the DMSP
                                         and OECD checks from downloaded provider files
                                         (see DATA_SOURCES.md)

A rerun overwrites the outputs and must reproduce them byte for byte; any
difference stops with the name of the changed file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_MANIFEST = ROOT / "OUTPUT_MANIFEST.csv"
INPUT_MANIFEST = ROOT / "INPUT_MANIFEST.csv"

SOURCE_STEPS = [
    "global_hsw/build_dose_panel.py",
    "global_hsw/build_us_county_panel.py",
    "global_hsw/extract_us_national_gdp.py",
]
ANALYSIS_STEPS = [
    "global_hsw/build_dose_matched_panel.py",
    "global_hsw/analyze_subnational_multicountry.py",
    "global_hsw/analyze_p4_weighting.py",
    "analyze_p4_descriptives.py",
    "global_hsw/analyze_placebo_2wfe.py",
    "global_hsw/analyze_p4_panel_2013.py",
    "global_hsw/analyze_p4_geography.py",
    "global_hsw/analyze_nuts_eurostat.py",
    "global_hsw/analyze_p4_inference.py",
    "analyze_p4_diagnostics.py",
    "us_ladder.py",
    "brazil_ladder.py",
    "eu_ladder.py",
    "analyze_contiguous_ladder.py",
    "analyze_temporal_ladder.py",
    "analyze_p4_temporal_uncertainty.py",
    "analyze_p4_endpoint_uncertainty.py",
    "analyze_p4_gkl_bridge.py",
    "analyze_p4_covid.py",
    "analyze_p4_covid_2013.py",
    "make_paper4_clean_figures.py",
]
SOURCE_ANALYSIS_STEPS = [
    "global_hsw/analyze_dmsp_subnational.py",
    "global_hsw/analyze_oecd.py",
]
SOURCE_FILES = [
    "global_hsw/data/dose/DOSE_V2.14.csv",
    "global_hsw/data/us/cagdp9/CAGDP9__ALL_AREAS_2001_2024.csv",
    "global_hsw/data/oecd/oecd_gdp_real.csv",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def verify_manifest(path: Path, label: str) -> int:
    rows = read_manifest(path)
    for row in rows:
        file = ROOT / row["path"]
        if not file.exists():
            raise SystemExit(f"Missing {label}: {row['path']}")
        if file.stat().st_size != int(row["bytes"]) or sha256(file) != row["sha256"]:
            raise SystemExit(f"{label.capitalize()} differs from {path.name}: {row['path']}")
    print(f"OK {len(rows)} {label}s match {path.name}")
    return len(rows)


def read_json(relative: str):
    return json.loads((ROOT / relative).read_text())


def close(actual: float, expected: float, label: str, tolerance: float = 5e-4) -> None:
    """Manuscript values are rounded to three decimals."""
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance):
        raise SystemExit(f"Headline value differs for {label}: {actual} != {expected}")


def verify_headlines(manuscript: Path | None = None) -> int:
    """Check headline values against the frozen outputs.

    With a manuscript directory (containing main.md and supplement.md), each value must also appear in
    the text as printed (minus sign as U+2212), so the outputs and the text cannot drift apart.
    """
    checks = 0
    missing = []
    text = None
    if manuscript is not None:
        text = (manuscript / "main.md").read_text() + (manuscript / "supplement.md").read_text()

    def check(actual, expected, label, tolerance=5e-4, printed=None):
        nonlocal checks
        close(actual, expected, label, tolerance)
        if text is not None and printed is not None and printed.replace("-", "\u2212") not in text:
            missing.append(f"{label}: '{printed}' not found in the manuscript")
        checks += 1

    def exact(actual, expected, label, printed=None):
        nonlocal checks
        if actual != expected:
            raise SystemExit(f"{label}: {actual} != {expected}")
        if text is not None and printed is not None and printed not in text:
            missing.append(f"{label}: '{printed}' not found in the manuscript")
        checks += 1

    w = read_json("global_hsw/results_p4_weighting.json")
    check(w["region_weighted"]["psi"], 0.0058, "pooled annual coefficient", 5e-5, "0.0058")
    check(w["equal_country_weighted"]["psi"], 0.0146, "equal-country coefficient", 5e-5, "0.0146")
    exact(w["region_weighted"]["n_units"], 1457, "DOSE regions", "1,457 regions")
    exact(w["region_weighted"]["n_countries"], 70, "DOSE countries", "70 countries")
    exact(w["region_weighted"]["n"], 6612, "annual changes", "6,612")
    dist = w["country_specific_distribution"]
    exact(dist["n"], 66, "country coefficients", "66 countries with sufficient observations")
    exact(round(dist["negative_share"] * dist["n"]), 30, "negative country coefficients", "30 estimates are negative")
    check(dist["median"], 0.015, "country median", 5e-4, "median is 0.015")
    check(dist["interquartile_range"][0], -0.020, "country IQR lower", 5e-4, "-0.020 to 0.078")
    check(w["leave_one_country_out"]["min"], -0.003, "leave-one-out min", 5e-4, "from -0.003 to 0.014")

    inf = read_json("global_hsw/results_p4_inference.json")
    rw, ec = inf["region_weighted"], inf["equal_country_weighted"]
    check(rw["country_cluster"]["se"], 0.0146, "country-clustered SE", 5e-5, "0.0146")
    check(rw["country_cluster"]["ci90"][0], -0.019, "90% CI lower", 5e-4, "-0.019 to 0.030")
    check(rw["country_cluster"]["ci90"][1], 0.030, "90% CI upper", 5e-4)
    check(rw["country_cluster"]["tost_p"], 0.002, "equivalence p", 5e-4, "p=0.002")
    check(rw["wild_cluster"]["p_two_sided"], 0.72, "wild-cluster p", 5e-3, "0.72")
    check(rw["jackknife_cv3"]["ci90"][1], 0.031, "jackknife 90% upper", 5e-4, "-0.019 to 0.031")
    check(rw["wild_cluster_equivalence"]["tost_p"], 0.010, "bootstrap equivalence p", 5e-4, "p=0.010")
    check(ec["country_cluster"]["ci90"][1], 0.052, "equal-country 90% upper", 5e-4, "-0.023 to 0.052")
    check(ec["country_cluster"]["tost_p"], 0.061, "equal-country equivalence p", 5e-4, "0.061")
    check(ec["wild_cluster_equivalence"]["tost_p"], 0.095, "equal-country bootstrap equivalence p", 5e-4, "0.095")
    rc = inf["rank_correlation"]
    check(rc["mean"], 0.045, "rank correlation", 5e-4, "0.045")
    check(rc["ci95_country_resampled"][0], 0.011, "rank correlation lower", 5e-4, "0.011 to 0.077")
    check(rc["ci95_country_resampled"][1], 0.077, "rank correlation upper", 5e-4)
    exact(rc["n_country_years"], 310, "rank country-years", "310 country-years")
    check(inf["leverage"]["max_partial_leverage"], 0.144, "Russia leverage", 5e-4, "0.144 for Russia")
    check(inf["excluding_noncalendar_accounts"]["psi"], 0.0062, "fiscal-year exclusion", 5e-5, "0.0062")
    sc = inf["excluding_dose_structural_changes"]
    check(sc["psi"], 0.0050, "structural-change exclusion", 5e-5, "0.0050")
    exact(sc["changes_dropped"], 614, "structural changes dropped", "614 changes")
    check(inf["level_rungs"]["pooled_unit_countryyear_fe"]["se_country"], 0.020, "rung-3 country SE", 5e-4)
    check(inf["level_rungs"]["pooled_unit_countryyear_fe"]["p_country_t_G_minus_1"], 0.03, "rung-3 p", 5e-3, "p = 0.03)")
    check(inf["eurostat_nuts2_masked"]["se"], 0.0054, "Eurostat country-clustered SE", 5e-5, "0.0054")
    check(inf["eurostat_nuts2_masked"]["wild_cluster"]["p_two_sided"], 0.55, "Eurostat wild p", 5e-3, "p = 0.55")

    i13 = read_json("global_hsw/results_p4_inference_2013.json")
    check(i13["region_weighted"]["country_cluster"]["psi"], 0.0172, "2013 window coefficient", 5e-5, "0.0172")
    check(i13["region_weighted"]["country_cluster"]["ci90"][0], 0.001, "2013 window 90% lower", 5e-4, "[0.001, 0.034]")

    perm = read_json("global_hsw/results_placebo_2wfe.json")
    for key, observed, mean, share, printed in [
        ("pooled_unit_fe", 0.2900, 0.2760, 0.952, "0.2900"),
        ("pooled_unit_globalyear_fe", 0.1077, 0.0838, 0.778, "0.1077"),
        ("pooled_unit_countryyear_fe", 0.0450, -0.0023, -0.051, "0.0450"),
    ]:
        check(perm[key]["base"], observed, key + " observed", 5e-5, printed)
        check(perm[key]["placebo_mean"], mean, key + " reassignment mean", 5e-5)
        check(perm[key]["placebo_share"], share, key + " share", 5e-4)
        exact(perm[key]["n_at_or_above"], 0, key + " draws at or above")
    exact((perm["n_draws"], perm["support"]["n_strata"], perm["support"]["units_in_singleton_strata"]), (1999, 79, 4),
          "reassignment support", "79 strata")
    a = perm["annual_countryyear_changes"]
    check(a["base"], 0.0058, "annual changes observed", 5e-5)
    check(a["q025"], -0.0209, "annual reassignment lower", 5e-5, "-0.0209 and 0.0194")
    exact(a["n_at_or_above"], 550, "annual draws at or above", "550 of 1,999")
    exact(a["t_n_at_or_above"], 675, "annual t draws at or above", "675")
    p13 = read_json("global_hsw/results_placebo_2wfe_2013.json")
    exact(p13["annual_countryyear_changes"]["n_at_or_above"], 31, "2013 annual draws", "31 of 1,999")
    exact(p13["pooled_unit_countryyear_fe"]["n_at_or_above"], 0, "2013 level draws")

    geo = read_json("global_hsw/results_p4_geography.json")
    check(geo["log_radiance_correlation"], 0.992, "geometry correlation", 5e-4, "0.992")
    check(geo["from_2014"]["dose_geometry"]["psi"], 0.0111, "geometry coefficient DOSE", 5e-5, "0.0111")
    check(geo["from_2014"]["gaul_geometry"]["psi"], 0.0110, "geometry coefficient GAUL", 5e-5, "0.0110")

    covid = read_json("output/p4_covid_endpoints.json")["panels"]
    for panel, fine, national, fine_ex, national_ex in [
        ("US", 0.036, 0.239, 0.022, 0.005),
        ("BR", 0.065, 0.327, 0.056, 0.279),
        ("DE", 0.037, 0.135, 0.045, 0.140),
        ("IT", 0.134, 0.239, -0.008, -0.085),
        ("FR", -0.028, 0.007, -0.029, 0.006),
    ]:
        check(covid[panel]["all"]["fine"]["no_yearfe"], fine, panel + " fine")
        check(covid[panel]["all"]["national"]["no_yearfe"], national, panel + " national")
        check(covid[panel]["drop_2020_2021"]["fine"]["no_yearfe"], fine_ex, panel + " fine excl.")
        check(covid[panel]["drop_2020_2021"]["national"]["no_yearfe"], national_ex, panel + " national excl.",
              printed=f"{fine_ex:.3f} → {national_ex:.3f}")
    check(covid["US"]["drop_2022"]["national"]["no_yearfe"], 0.282, "US without 2022", printed="0.282")
    check(covid["FR"]["drop_2023"]["national"]["no_yearfe"], 0.360, "France without 2023", printed="0.360")
    check(covid["FR"]["drop_2023"]["fine"]["common_share"], 0.19, "France common share without 2023", 5e-3, "from 0.63 to 0.19")
    check(covid["FR"]["all"]["fine"]["common_share"], 0.63, "France common share", 5e-3, "from 0.63 to 0.19")
    check(covid["US"]["official_national"]["all"], 0.246, "US official-total endpoint", printed="0.246")
    check(covid["US"]["official_national"]["drop_2020_2021"], 0.012, "US official-total endpoint excl. 2020-21", printed="0.012")
    c13 = read_json("output/p4_covid_endpoints_2013.json")["panels"]
    check(c13["FR"]["drop_2023"]["national"]["no_yearfe"], 0.155, "France without 2023, 2013 start", printed="0.155")

    bridge = read_json("output/p4_gkl_bridge.json")["periods"]["2014-2019"]
    check(bridge["county"]["levels_unit_year_fe"]["coefficient"], 0.150, "bridge county TWFE", printed="0.150 (0.028)")
    check(bridge["state"]["levels_unit_year_fe"]["coefficient"], 0.033, "bridge state TWFE", printed="0.033 (0.033)")
    diff = bridge["paired_state_bootstrap"]["state_minus_county"]
    check(diff["levels_unit_year_fe"]["difference"], -0.116, "bridge level difference", printed="[-0.228, 0.063]")
    check(diff["annual_change_common_retained"]["ci95"][0], -0.032, "bridge common difference lower", printed="[-0.032, 0.069]")

    temporal = read_json("output/temporal_ladder_results.json")["us_counties"]["by_horizon"]
    check(temporal["1"], 0.036, "US annual horizon")
    check(temporal["10"], 0.393, "US ten-year horizon", printed="0.393")

    unc = read_json("output/p4_endpoint_uncertainty.json")["panels"]
    check(unc["US"]["national"]["ci95_percentile"][1], 0.742, "US national bootstrap upper", printed="0.742")
    check(unc["BR"]["national"]["ci95_percentile"][0], 0.050, "Brazil national bootstrap lower", printed="[0.050, 1.342]")

    diag = read_json("output/p4_diagnostics.json")
    check(diag["spearman_pooled"]["rho"], 0.17, "diagnostic rank correlation", 5e-3, "0.17 (p = 0.13)")
    check(diag["regression_log_signal_with_source"]["t_country_cluster"], 1.53, "country-clustered t", 5e-3)
    check(diag["band_comparison"]["share_average_closer_to_zero"], 0.65, "band share", 5e-3, "65 percent")

    dmsp = read_json("global_hsw/results_subnational_dmsp.json")
    check(dmsp["pooled"]["growth_countryyear_fe"]["psi"], -0.0034, "DMSP growth", 5e-5, "-0.0034")
    exact((dmsp["meta"]["n_regions"], dmsp["meta"]["n_countries"]), (1429, 70), "DMSP coverage", "1,429 regions in 70 countries")
    nuts = read_json("global_hsw/results_nuts_eurostat.json")
    check(nuts["pooled_median_masked"]["growth_countryyear_fe"]["psi"], -0.0033, "Eurostat growth", 5e-5, "-0.0033")
    check(nuts["pooled_median_masked"]["levels_unit_countryyear_fe"]["psi"], 0.037, "Eurostat level, country-year", printed="0.037")
    oecd = read_json("global_hsw/results_oecd.json")
    check(oecd["pooled_growth_countryyear_fe"]["psi"], 0.035, "OECD growth", printed="0.035")
    if missing:
        raise SystemExit("\n".join(missing))
    where = ", each found in the text" if text is not None else ""
    print(f"OK {checks} headline values match the frozen outputs{where}")
    return checks


def run(steps: list[str]) -> None:
    for step in steps:
        start = time.time()
        result = subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT,
                                capture_output=True, text=True)
        if result.returncode != 0:
            sys.stderr.write(result.stdout[-2000:] + result.stderr[-4000:])
            raise SystemExit(f"Step failed: {step}")
        print(f"ran {step} ({time.time() - start:.0f} s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rerun", action="store_true",
                        help="rerun the analysis from bundled inputs before verifying")
    parser.add_argument("--from-source", action="store_true",
                        help="also rebuild panels and rerun checks that need provider files")
    parser.add_argument("--manuscript", type=Path, default=None,
                        help="directory with main.md and supplement.md; also check that each value is printed there")
    args = parser.parse_args()

    verify_manifest(INPUT_MANIFEST, "input")
    if args.from_source:
        missing = [f for f in SOURCE_FILES if not (ROOT / f).exists()]
        if missing:
            raise SystemExit("Provider files missing (see DATA_SOURCES.md): " + ", ".join(missing))
        run(SOURCE_STEPS)
        verify_manifest(INPUT_MANIFEST, "input")
    if args.rerun or args.from_source:
        run(ANALYSIS_STEPS + (SOURCE_ANALYSIS_STEPS if args.from_source else []))
    n_outputs = verify_manifest(OUTPUT_MANIFEST, "output")
    n_checks = verify_headlines(args.manuscript)
    print(f"\nVerified {n_outputs} frozen outputs and {n_checks} headline values.")


if __name__ == "__main__":
    main()
