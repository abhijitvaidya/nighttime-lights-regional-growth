"""Extract the published US total real GDP row from BEA CAGDP9 (source step).

CAGDP9 line 1 for GeoFIPS 00000 is all-industry real GDP in thousands of chained
2017 dollars. Chained-dollar county values do not add exactly to this total, so
the national aggregation endpoint is also computed against this published series
as a sensitivity (analyze_p4_covid.py).

Output: global_hsw/data/us/us_national_real_gdp.csv (year, gdp_real_thousands_2017usd)
"""
import csv
from pathlib import Path

BASE = Path(__file__).resolve().parent / "data" / "us"
SRC = BASE / "cagdp9" / "CAGDP9__ALL_AREAS_2001_2024.csv"
rows = list(csv.reader(SRC.open(encoding="latin-1")))
head = [h.strip() for h in rows[0]]
us = next(r for r in rows[1:] if r[0].strip().strip('"') == "00000" and r[4].strip() == "1")
with (BASE / "us_national_real_gdp.csv").open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["year", "gdp_real_thousands_2017usd"])
    for h, v in zip(head[8:], us[8:]):
        w.writerow([int(h), int(v)])
print("written", BASE / "us_national_real_gdp.csv")
