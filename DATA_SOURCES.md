# Data sources and licences

All inputs are public. Satellite radiance was reduced to administrative units by the author in Google Earth Engine; those reductions are bundled so that the analysis runs without Earth Engine. `INPUT_MANIFEST.csv` gives the byte size and SHA-256 of every bundled input. Retrieval months are the dates of the local files.

## Bundled inputs

| Path | Content | Provider and version | Retrieved | Licence |
|---|---|---|---|---|
| `global_hsw/data/dose/dose_panel.csv`, `dose_regions.csv` | DOSE regional output, 2013–2019 subset used here, and the region list | DOSE V2.14, Wenz et al. (2023), Zenodo record 20035157; written by `global_hsw/build_dose_panel.py` from `DOSE_V2.14.csv` | June 2026 | CC BY 4.0 |
| `global_hsw/data/dose/dose_gadm_ntl.csv` | Annual VIIRS median-masked and average radiance per DOSE region (GID_1), 2013–2020 | EOG VNL V2.1 and V2.2, Earth Engine `NOAA/VIIRS/DNB/ANNUAL_V21`, `ANNUAL_V22`, over DOSE's region polygons (GADM 3.6 level 1 and DOSE's non-GADM regions); `global_hsw/extract_dose_gadm_ntl.py` | November 2026 | EOG VNL: CC BY 4.0 (cite Elvidge et al. 2021). Derived values only; no geometry |
| `global_hsw/data/dose/dose_gadm_dmsp.csv` | Annual DMSP-OLS stable lights per DOSE region (GID_1), 1992–2013, satellites in the same year averaged | NOAA NCEI DMSP-OLS V4, Earth Engine `NOAA/DMSP-OLS/NIGHTTIME_LIGHTS`; `global_hsw/extract_dose_gadm_ntl.py --dmsp` | November 2026 | US Government work, public domain |
| `global_hsw/dose_matched_panel.csv`, `dose_matched_panel_2013.csv` | DOSE output joined to radiance by GID_1: main panel 2014–2019, robustness panel 2013–2019 | Written by `global_hsw/build_dose_matched_panel.py` | — | As DOSE and VNL |
| `global_hsw/dose_matched_panel_gaul.csv` | Earlier panel that matched DOSE region names to FAO GAUL 2015 level-1 names (2013–2019), kept only for the geography comparison | Frozen input to `global_hsw/analyze_p4_geography.py` | June 2026 | As DOSE and VNL; GAUL names only |
| `global_hsw/data/eurostat/nama_10r_2gdp.tsv` | NUTS2 GDP, current prices (2014–2024 used) | Eurostat `nama_10r_2gdp` | June 2026 | Eurostat reuse policy (Commission Decision 2011/833/EU), CC BY 4.0 |
| `global_hsw/data/eurostat/nuts2_ntl.csv`, `eu_nuts3_ntl.csv` | Annual VIIRS radiance and polygon area per NUTS2 region (2014–2024) and NUTS3 region (2013–2023) | EOG VNL V2.1/V2.2 over GISCO NUTS 2021 polygons; `global_hsw/extract_nuts_ntl.py`, `extract_eu_nuts3_ntl.py` | November 2026 (extended from the June and July 2026 extracts; overlapping years identical) | CC BY 4.0; boundaries © EuroGeographics |
| `global_hsw/data/eurostat/eu_nuts3_gdp.csv` | NUTS3 real GDP for Germany, Italy and France, 2013–2023 | Eurostat `nama_10r_3gdp` (MIO_EUR) deflated with World Bank `NY.GDP.DEFL.ZS`; `build_eu_nuts3_gdp.py` (API) | November 2026 | CC BY 4.0 |
| `global_hsw/data/brazil/brazil_pib_muni.csv` | Municipal GDP, real, 2013–2023 | IBGE SIDRA table 5938 (PIB dos Municípios), deflated with World Bank `NY.GDP.DEFL.ZS`; `build_brazil_gdp.py` (API) | November 2026 | IBGE open data, free reuse with citation; World Bank CC BY 4.0 |
| `global_hsw/data/brazil/brazil_muni_ntl.csv` | Annual VIIRS radiance and area per GAUL level-2 municipality, 2013–2023 | EOG VNL over FAO GAUL 2015 level 2; `extract_brazil_muni_ntl.py` | November 2026 | CC BY 4.0; GAUL names only |
| `global_hsw/data/us/us_county_ntl.csv` | Annual VIIRS radiance per county, 2013–2024 | EOG VNL V2.1/V2.2 over Census TIGER/2018 counties (Earth Engine `TIGER/2018/Counties`); `global_hsw/extract_us_ntl.py` | June 2026 | CC BY 4.0; TIGER public domain |
| `global_hsw/data/us/us_county_panel.csv` | County panel: BEA real GDP joined to radiance | Written by `global_hsw/build_us_county_panel.py` from BEA CAGDP9 | June 2026 | BEA: US Government work, public domain |
| `global_hsw/data/us/us_national_real_gdp.csv` | Published US total real GDP, 2001–2024, thousands of chained 2017 dollars | BEA CAGDP9 line 1, GeoFIPS 00000; written by `global_hsw/extract_us_national_gdp.py` | June 2026 | Public domain |
| `global_hsw/data/us/2023_Gaz_counties_national.txt`, `county_adjacency2023.txt` | County land area and adjacency | US Census Bureau 2023 Gazetteer and county adjacency files | July 2026 | Public domain |
| `global_hsw/data/oecd/oecd_ntl.csv` | Annual VIIRS radiance per GAUL level-1 region for Canada, Japan and Korea, 2014–2023, name-matched to OECD regions | EOG VNL V2.1/V2.2 over FAO GAUL 2015 level 1; `global_hsw/extract_oecd_ntl.py` | June 2026 | CC BY 4.0 |
| `global_hsw/nuts2_panel.csv` | NUTS2 analysis panel | Written by `global_hsw/analyze_nuts_eurostat.py` | — | As Eurostat and VNL |

## Provider files not bundled

These are needed only for `python run_paper4.py --from-source`. Place them at the paths shown.

| Path | Source | Why not bundled |
|---|---|---|
| `global_hsw/data/dose/DOSE_V2.14.csv` (17.5 MB, MD5 `d594cc2cf9198f2fa5cc25c6fe696965`) | DOSE V2.14 (5 May 2026), Zenodo record 20035157 (concept record 4681305), file `DOSE_V2.14.csv`; changes from earlier versions are listed in `DOSEV2.14_changes.pdf` in the same record | Size; provider file |
| `global_hsw/data/us/cagdp9/CAGDP9__ALL_AREAS_2001_2024.csv` | BEA Regional Data, CAGDP9 "Real GDP by county and metropolitan area", all areas, 2001–2024 (https://apps.bea.gov/regional/downloadzip.htm) | Size (54 MB); BEA revises the series annually |
| `global_hsw/data/oecd/oecd_gdp_real.csv` | OECD Data Explorer, dataflow `DF_GDP_ROPI` (regional GDP, real), retrieved June 2026 | Size (43 MB) |
| GADM 3.6 country files `gadm36_<ISO3>_gpkg.zip` (71 DOSE countries; set `GADM_DIR`) | https://gadm.org, version 3.6 (2018), per-country GeoPackages from https://geodata.ucdavis.edu/gadm/gadm3.6/gpkg/ | GADM may be used for academic, non-commercial work but not redistributed |
| `DOSE_additional_regions_V2_14.gpkg` (set `DOSE_SHAPES`) | DOSE V2.14 Zenodo record 20035157: polygons for the regions GADM does not represent or DOSE redraws | Size (411 MB); needed only for re-extraction |
| `global_hsw/data/eurostat/nuts_rg_20m_2021.geojson` | Eurostat GISCO, NUTS 2021, 1:20 million, EPSG:4326 | Needed only for re-extraction; © EuroGeographics for the administrative boundaries, redistribution restricted |

Brazil and EU GDP builders (`build_brazil_gdp.py`, `build_eu_nuts3_gdp.py`) query the IBGE, Eurostat and World Bank APIs; providers revise these series, so a fresh run can differ slightly from the bundled files.

## Boundaries

Radiance for the DOSE panel is reduced over DOSE's own region polygons: GADM 3.6 level 1, which DOSE uses to identify regions by GID_1, and the polygons DOSE provides for regions GADM does not represent (Wenz et al. 2023). Lights and output are therefore joined by region identifier, without name matching. One DOSE region, Ed Dakhla-Oued ed Dahab (MAR.27_1), has no polygon among the Moroccan GADM 3.6 regions or DOSE's own polygons and is not in the panel. The aggregation panels and the OECD check use FAO GAUL 2015 (Brazil, OECD countries), Census TIGER (United States) and GISCO NUTS 2021 (Europe). GADM and GAUL may not be redistributed; only identifiers, names and derived values are bundled. Neither follows India's official boundaries; no maps are drawn in this paper. The FAO disclaimer applies to GAUL: the designations employed do not imply the expression of any opinion on the part of FAO concerning the legal or constitutional status of any country, territory or sea area, or concerning the delimitation of frontiers.

## Re-extraction

Re-extraction from imagery needs a Google Earth Engine account: set `EE_PROJECT` to your Cloud project before running any `extract_*.py` script. Earth Engine collections can be reprocessed by the provider, so re-extracted values may differ slightly from the bundled files.

## Superseded keys in frozen outputs

`results_subnational.json`, `results_subnational_dmsp.json`, `results_nuts_eurostat.json` and `results_oecd.json` contain per-country placebo keys (`placebo_unit_fe_mean`, `placebo_artefact_share`, `placebo_median`, `placebo_growth_share`) from an earlier unrestricted permutation design. They are not reported in the paper. The paper's placebo test is `global_hsw/results_placebo_2wfe.json`.
