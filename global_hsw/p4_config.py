"""Shared sample definition for the DOSE/VIIRS panel of the paper.

The main panel starts in 2014: EOG built its 2012 and 2013 annual VNL composites from monthly data without the
stray-light correction (vcmcfg); from 2014 the composites use stray-light-corrected monthly data (vcmslcfg)
(Elvidge et al. 2021, p. 2). Real regional output in this DOSE vintage ends in 2019 for the panel regions.
Setting P4_PANEL_START=2013 selects the robustness panel that adds the 2013 composite; scripts then write their
outputs with a _2013 suffix.
"""
import os
from pathlib import Path

MAIN_START, END, MIN_YEARS = 2014, 2019, 4
START = int(os.environ.get("P4_PANEL_START", str(MAIN_START)))
SUFFIX = "" if START == MAIN_START else f"_{START}"


def panel_path(base: Path) -> Path:
    return Path(base) / f"dose_matched_panel{SUFFIX}.csv"


def out_name(name: str) -> str:
    stem, dot, ext = name.rpartition(".")
    return f"{stem}{SUFFIX}.{ext}" if dot else f"{name}{SUFFIX}"
