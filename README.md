# Can Nighttime Lights Measure Annual Regional Growth? Evidence from 70 Countries

Replication package for the working paper of the same title by Abhijit Vaidya (Working Paper, Version 1, December 2026).

- Repository: <https://github.com/abhijitvaidya/nighttime-lights-regional-growth>
- Archived release: <https://doi.org/10.5281/zenodo.24888610>
- Working paper: link to be added when the paper is posted

The paper tests whether a GDP-on-lights coefficient estimated from national data can translate annual changes in VIIRS nighttime lights into regional GDP growth. For 1,457 regions in 70 countries (DOSE V2.14, 2014–2019, radiance measured over DOSE's own region polygons), regional light growth and output growth within countries and years are only weakly associated (mean rank correlation 0.045), and the pooled coefficient is 0.006 (90 percent interval −0.019 to 0.030), inside a ±0.05 equivalence bound. A placebo test that reassigns complete light histories among regions of the same country reproduces most of the log-level coefficient with region effects. In five official regional-account panels (US counties, Brazilian municipalities, and German, Italian, and French NUTS3 regions), slopes that keep the national movement are larger for the national total than for the smallest units, but each national value rests on nine or ten annual changes and is sensitive to single years.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt
python run_paper4.py           # check bundled inputs, frozen outputs and headline values (seconds)
python run_paper4.py --rerun   # rerun all 21 estimation and figure steps (about ten minutes)
```

Tested with Python 3.13 on macOS. A rerun must reproduce every frozen output byte for byte; other library versions can change the last digits of floating-point outputs, which the checksum comparison reports even though the reported values are unaffected. The bundled inputs are public; `DATA_SOURCES.md` gives each input's provider, version, access date and licence, and `INPUT_MANIFEST.csv` its size and checksum. The analysis does not need Earth Engine. `python run_paper4.py --from-source` also rebuilds the DOSE and US panels and reruns the DMSP and OECD checks from provider files that are not bundled; `DATA_SOURCES.md` says where to place them. Re-extracting radiance from the satellite images needs a Google Earth Engine account: set `EE_PROJECT` to your Cloud project before running any `extract_*.py` script.

## Contents

- `run_paper4.py`: runs the estimation steps in order; without options it checks the frozen outputs.
- `global_hsw/`: the global DOSE panel: extraction over DOSE's region polygons, panel build (sample window in `p4_config.py`), estimation scripts, frozen results (`results_*.json`) and the Eurostat NUTS2, DMSP and OECD checks.
- `global_hsw/data/`: bundled inputs and derived panels.
- `us_ladder.py`, `brazil_ladder.py`, `eu_ladder.py`, `aggregation_utils.py` and the other top-level `analyze_*.py` scripts: the aggregation panels and the US county and state comparison; outputs in `output/`.
- `extract_*.py`, `build_*.py`: Earth Engine extraction and provider-interface panel builders (not run by `run_paper4.py --rerun`).
- `figures/`: Figures 1, 2 and S1 of the paper.

## Where each result comes from

Listed in the order `run_paper4.py --rerun` runs them.

| Script | Estimates | Reported in |
|---|---|---|
| `global_hsw/build_dose_matched_panel.py` | DOSE/VIIRS panels, 2014–2019 and 2013–2019 | Section 3 |
| `global_hsw/analyze_subnational_multicountry.py` | Country-specific annual coefficients | Section 5, Figure 1 |
| `global_hsw/analyze_p4_weighting.py` | Pooled and equal-country coefficients; leave-one-country-out | Table 2, Section 5 |
| `analyze_p4_descriptives.py` | Descriptive statistics | Table 1 |
| `global_hsw/analyze_placebo_2wfe.py` | Placebo reassignment of light histories | Table 3, Appendix B |
| `global_hsw/analyze_p4_panel_2013.py` | Window that adds 2013 | Table 2, Appendix B |
| `global_hsw/analyze_p4_geography.py` | DOSE and GAUL geometry compared | Section 3, Appendix A2 |
| `global_hsw/analyze_nuts_eurostat.py` | Exact-boundary Eurostat NUTS2 panel | Section 8, Appendix E3 |
| `global_hsw/analyze_p4_inference.py` | Clustered, jackknife and wild-bootstrap inference; equivalence tests; rank correlation | Sections 5 and 6, Table 2, Table S1 |
| `analyze_p4_diagnostics.py` | Band comparison and dispersion diagnostic | Section 8, Appendix E5, Figure S1 |
| `us_ladder.py`, `brazil_ladder.py`, `eu_ladder.py` | Aggregation paths | Table 4, Figure 2 |
| `analyze_contiguous_ladder.py` | Contiguous US path | Section 7.1, Appendix C5 |
| `analyze_temporal_ladder.py` | US differencing horizons | Section 7.2, Table S5 |
| `analyze_p4_temporal_uncertainty.py` | Intervals for the differencing horizons | Table S5 |
| `analyze_p4_endpoint_uncertainty.py` | Two-way bootstrap for endpoints | Section 7.1, Table S6 |
| `analyze_p4_gkl_bridge.py` | County and state estimates; paired bootstrap | Table 5 |
| `analyze_p4_covid.py` | Transition exclusions; official US total | Table 4, Tables S2 and S3 |
| `analyze_p4_covid_2013.py` | Aggregation panels from 2013 | Table S4 |
| `make_paper4_clean_figures.py` | Figures | Figures 1, 2 and S1 |
| `global_hsw/analyze_dmsp_subnational.py` (`--from-source`) | DMSP panel, 1992–2013 | Section 8, Appendix E2 |
| `global_hsw/analyze_oecd.py` (`--from-source`) | OECD regional accounts | Section 8, Appendix E4 |

`OUTPUT_MANIFEST.csv` lists the frozen outputs; Appendix F of the paper's supplement also lists the extraction and data-building scripts and their outputs.

## Licence and citation

Code is MIT (`LICENSE`). Figures are CC BY 4.0. Bundled data keep their providers' licences (CC BY 4.0 for DOSE, EOG VIIRS, Eurostat and World Bank; public domain for NOAA DMSP, US BEA and Census; IBGE open data with citation). Please cite the working paper; `CITATION.cff` gives the reference.
