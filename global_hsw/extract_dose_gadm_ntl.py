"""Annual VNL radiance over DOSE's own region boundaries (GADM 3.6 level 1 plus DOSE's non-GADM regions).

DOSE (V2.14, May 2026) identifies regions by GADM 3.6 GID_1 codes and ships polygons for the regions that
GADM does not represent or that DOSE redraws (Wenz et al. 2023; DOSE V2.14 change log, items 15-17). Reducing radiance over exactly these polygons joins lights to DOSE output by
GID_1, with no name matching.

Inputs (not redistributed; see DATA_SOURCES.md):
    GADM 3.6 country GeoPackages gadm36_<ISO3>_gpkg.zip in GADM_DIR (https://gadm.org, academic use)
    DOSE_additional_regions_V2_14.gpkg from the DOSE V2.14 Zenodo record (takes precedence over GADM)
    data/dose/DOSE_V2.14.csv (region list)
Output: data/dose/dose_gadm_ntl.csv  (GID_1, iso3, year, medmask_mean, avg_mean)
        with --dmsp: data/dose/dose_gadm_dmsp.csv  (GID_1, iso3, year, stable_mean), DMSP-OLS stable lights
        1992-2013, satellites observing the same year averaged as in extract_subnat_dmsp.py

Same image stack, reducer, scale tiers and watchdog as extract_subnat_ntl.py (the GAUL extraction): mean of the
annual median_masked and average bands, 2013-2020, Earth Engine collections NOAA/VIIRS/DNB/ANNUAL_V21/V22.
Polygons are sent from the client after simplification to a tolerance well below the reduction scale.
Countries run smallest first, each with a time limit, and each country's rows are saved as soon as it finishes.
Run: EE_PROJECT=<project> python global_hsw/extract_dose_gadm_ntl.py [--dmsp]
"""
import json
import os
import signal
import socket
import sqlite3
import sys
import time
import zipfile
from pathlib import Path

import ee
import geopandas as gpd
import shapely
import pandas as pd

BASE = Path(__file__).resolve().parent
DOSE = BASE / "data" / "dose"
DMSP_MODE = "--dmsp" in sys.argv
OUT = DOSE / ("dose_gadm_dmsp.csv" if DMSP_MODE else "dose_gadm_ntl.csv")
GADM_DIR = Path(os.environ.get("GADM_DIR", BASE.parents[1] / "data" / "gadm36"))
NON_GADM = Path(os.environ.get("DOSE_SHAPES", BASE.parents[1] / "data/dose_v214/DOSE_additional_regions_V2_14.gpkg"))
DOSE_CSV = DOSE / "DOSE_V2.14.csv"
YEARS = list(range(1992, 2014)) if DMSP_MODE else list(range(2013, 2021))
# reduction scale (m) by country, as in extract_subnat_ntl.py; default 500
COARSE = {'RUS': 12000, 'CAN': 12000, 'CHN': 6000, 'KAZ': 6000, 'AUS': 6000, 'MNG': 5000, 'USA': 5000,
          'BRA': 3000, 'ARG': 3000, 'IND': 2000, 'MEX': 2000, 'IRN': 2000, 'PER': 2000, 'COL': 2000,
          'BOL': 2000, 'NOR': 2000, 'SWE': 2000, 'CHL': 2000, 'IDN': 2000, 'UZB': 2000, 'DNK': 1500,
          'ZAF': 2000}
MAX_PAYLOAD = 4_000_000  # bytes of GeoJSON per request; larger countries are split into chunks


class TimeOut(Exception):
    pass


signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TimeOut()))
socket.setdefaulttimeout(600)


def dose_regions() -> pd.DataFrame:
    d = pd.read_csv(DOSE_CSV, low_memory=False, usecols=["GID_0", "GID_1", "region", "year", "pop", "grp_pc_lcu_2015"])
    d = d[d.year.between(YEARS[0], YEARS[-1]) & (d["pop"] * d["grp_pc_lcu_2015"] > 0)]
    n = d.groupby("GID_1").year.nunique()
    d = d[d.GID_1.isin(n[n >= 4].index)]  # regions that can enter a panel (at least four years)
    return d.drop_duplicates("GID_1")[["GID_0", "GID_1", "region"]]


_NG = None


def dose_polygons() -> gpd.GeoDataFrame:
    global _NG
    if _NG is None:
        _NG = gpd.read_file(NON_GADM)[["GID_1", "geometry"]]
    return _NG


def polygons(iso: str, gids: set) -> gpd.GeoDataFrame:
    parts = []
    ng = dose_polygons()
    ng = ng[ng.GID_1.isin(gids)]
    parts.append(ng)                      # DOSE's own polygon wins where it exists
    gids = set(gids) - set(ng.GID_1)
    z = GADM_DIR / f"gadm36_{iso}_gpkg.zip"
    if z.exists():
        with zipfile.ZipFile(z) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".gpkg"))
            tmp = GADM_DIR / "_unz" / name
            if not tmp.exists():
                tmp.parent.mkdir(exist_ok=True)
                zf.extract(name, tmp.parent)
        g = gpd.read_file(tmp, layer=f"gadm36_{iso}_1")[["GID_1", "geometry"]]
        parts.append(g[g.GID_1.isin(gids)])
    out = pd.concat(parts, ignore_index=True).drop_duplicates("GID_1")
    return gpd.GeoDataFrame(out, geometry="geometry", crs="EPSG:4326")


def to_features(g: gpd.GeoDataFrame, scale: int) -> list:
    tol = max(0.001, scale / 111_320 / 4)  # degrees; a quarter of the reduction scale
    g = g.copy()
    # 2D only: DOSE's own polygons carry a Z coordinate, which Earth Engine rejects in mixed GeoJSON
    g["geometry"] = gpd.GeoSeries(shapely.force_2d(g.geometry.values), index=g.index, crs=g.crs).simplify(tol, preserve_topology=True).buffer(0)
    feats = []
    for gid, geom in zip(g.GID_1, g.geometry):
        if geom is None or geom.is_empty:
            continue
        feats.append({"type": "Feature", "properties": {"GID_1": gid}, "geometry": json.loads(gpd.GeoSeries([geom]).to_json())["features"][0]["geometry"]})
    return feats


def chunks(feats: list) -> list:
    out, cur, size = [], [], 0
    for f in feats:
        s = len(json.dumps(f))
        if cur and size + s > MAX_PAYLOAD:
            out.append(cur); cur, size = [], 0
        cur.append(f); size += s
    if cur:
        out.append(cur)
    return out


def main() -> None:
    ee.Initialize(project=os.environ["EE_PROJECT"])
    if DMSP_MODE:
        dmsp = ee.ImageCollection("NOAA/DMSP-OLS/NIGHTTIME_LIGHTS")
        stack = ee.Image.cat([dmsp.filterDate(f"{y}-01-01", f"{y}-12-31").select("stable_lights").mean().rename(f"sl_{y}")
                              for y in YEARS])
    else:
        v21, v22 = ee.ImageCollection("NOAA/VIIRS/DNB/ANNUAL_V21"), ee.ImageCollection("NOAA/VIIRS/DNB/ANNUAL_V22")
        stack = ee.Image.cat([(v21 if y <= 2021 else v22).filterDate(f"{y}-01-01", f"{y}-12-31").first()
                              .select(["median_masked", "average"]).rename([f"mm_{y}", f"av_{y}"]) for y in YEARS])
    reg = dose_regions()
    done = set(pd.read_csv(OUT).GID_1) if OUT.exists() else set()   # regions already extracted
    plan = []
    for iso, grp in reg.groupby("GID_0"):
        todo = set(grp.GID_1) - done
        if not todo:
            continue
        g = polygons(iso, todo)
        plan.append((float(g.geometry.area.sum()), iso, g, len(todo)))
    plan.sort(key=lambda x: x[0])  # smallest first
    print(f"{len(plan)} countries to do ({len(done)} done)", flush=True)
    t0 = time.time()
    for i, (_, iso, g, n_dose) in enumerate(plan):
        scale = COARSE.get(iso, 1000 if DMSP_MODE else 500)  # defaults as in the GAUL extractions
        if len(g) == 0:
            print(f"  [{i + 1}/{len(plan)}] {iso}: no polygons for its {n_dose} DOSE regions, skipped", flush=True)
            continue
        rows, ok = [], True
        for part in chunks(to_features(g, scale)):
            got = None
            for attempt in range(3):
                try:
                    signal.alarm(240 * (attempt + 1))
                    fc = ee.FeatureCollection(part)
                    got = stack.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=scale, crs="EPSG:4326",
                                              tileScale=16 if scale >= 5000 else 4).getInfo()
                    signal.alarm(0)
                    break
                except Exception as e:  # noqa: BLE001
                    signal.alarm(0)
                    print(f"  {iso} attempt {attempt + 1} {type(e).__name__}: {str(e)[:90]}", flush=True)
                    time.sleep(10)
            if got is None:
                ok = False
                break
            for ft in got["features"]:
                p = ft["properties"]
                for y in YEARS:
                    if DMSP_MODE:
                        rows.append({"GID_1": p["GID_1"], "iso3": iso, "year": y, "stable_mean": p.get(f"sl_{y}")})
                    else:
                        rows.append({"GID_1": p["GID_1"], "iso3": iso, "year": y, "medmask_mean": p.get(f"mm_{y}"), "avg_mean": p.get(f"av_{y}")})
        if not ok:
            print(f"  [{i + 1}/{len(plan)}] {iso} FAILED, skipped", flush=True)
            continue
        new = pd.DataFrame(rows)
        new.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print(f"  [{i + 1}/{len(plan)}] {iso} scale {scale}: {new.GID_1.nunique()} of {n_dose} DOSE regions, "
              f"{len(g)} polygons [{time.time() - t0:.0f}s]", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
