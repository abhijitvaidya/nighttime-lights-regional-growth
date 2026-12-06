#!/usr/bin/env python3
"""Robustness: the aggregation endpoints of Table 4 with the panels starting in 2013 (adds the 2013 composite,
built without stray-light correction). Output: output/p4_covid_endpoints_2013.json."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(ROOT / "analyze_p4_covid.py")], env=dict(os.environ, P4_AGG_START="2013"), cwd=ROOT, check=True)
