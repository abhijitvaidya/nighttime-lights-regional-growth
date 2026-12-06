"""Robustness: rerun the DOSE/VIIRS analyses on the panel that adds the 2013 composite (2013-2019).

The 2013 annual composite was built without the stray-light correction (Elvidge et al. 2021, p. 2), so the
main panel starts in 2014 (p4_config.py). Each script below reads dose_matched_panel_2013.csv and writes its
outputs with a _2013 suffix: results_subnational_2013.json, results_p4_weighting_2013.json,
results_p4_inference_2013.json, results_placebo_2wfe_2013.json and data/placebo_2wfe_draws_2013.csv.
"""
import os
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
env = dict(os.environ, P4_PANEL_START="2013")
for script in ("analyze_subnational_multicountry.py", "analyze_p4_weighting.py",
               "analyze_p4_inference.py", "analyze_placebo_2wfe.py"):
    print(f"--- {script} (2013-2019)", flush=True)
    subprocess.run([sys.executable, str(BASE / script)], env=env, cwd=BASE.parent, check=True)
