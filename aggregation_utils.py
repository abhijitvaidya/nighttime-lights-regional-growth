"""Shared estimators for the paper's subnational aggregation ladders.

The functions operate on balanced level matrices and contain no country-specific
data or assumptions.  Country scripts are responsible for constructing additive
GDP and light measures before calling them.
"""

from __future__ import annotations

import os

import numpy as np


RNG = np.random.default_rng(20260617)


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    variance = np.sum(x * x)
    if variance <= 0:
        return float("nan")
    return float(np.sum(x * (y - y.mean())) / variance)


def growth_decomp(Ylev: np.ndarray, Llev: np.ndarray) -> dict[str, float]:
    """Return pooled, year-demeaned, and common growth relationships.

    ``Ylev`` and ``Llev`` are balanced T-by-N matrices of positive levels.
    """
    log_y = np.log(Ylev)
    log_l = np.log(Llev)
    dy = np.diff(log_y, axis=0)
    dl = np.diff(log_l, axis=0)

    no_yearfe = _slope(dl.ravel(), dy.ravel())
    dy_centered = dy - dy.mean(axis=1, keepdims=True)
    dl_centered = dl - dl.mean(axis=1, keepdims=True)
    yearfe = _slope(dl_centered.ravel(), dy_centered.ravel())
    common = _slope(dl.mean(axis=1), dy.mean(axis=1))

    total_variance = np.var(dl)
    common_variance = np.var(dl.mean(axis=1))
    common_share = (
        float(common_variance / total_variance)
        if total_variance > 0
        else float("nan")
    )
    return {
        "no_yearfe": no_yearfe,
        "yearfe": yearfe,
        "common": common,
        "common_share": common_share,
    }


# First year of the aggregation panels: 2014, as in the DOSE panel, because the 2013 annual VNL composite was
# built without stray-light correction (Elvidge et al. 2021, p. 2). P4_AGG_START=2013 gives the robustness run.
AGG_START = int(os.environ.get("P4_AGG_START", "2014"))


def balanced_levels(df, unit, time, ylev, llev, min_T=6, return_years=False):
    """Return the balanced time window from AGG_START onward that maximises N times T.

    With ``return_years`` the window's years are returned as a fifth element.
    """
    data = df[[unit, time, ylev, llev]].dropna()
    data = data[data[time] >= AGG_START]
    data = data[(data[ylev] > 0) & (data[llev] > 0)]
    years = sorted(data[time].unique())
    best = None
    for start in range(len(years)):
        for end in range(start + min_T - 1, len(years)):
            window = years[start : end + 1]
            subset = data[data[time].isin(window)]
            counts = subset.groupby(unit)[time].nunique()
            keep = counts[counts == len(window)].index
            score = len(keep) * len(window)
            if len(keep) >= 4 and (best is None or score > best[0]):
                best = (score, window, list(keep))
    if best is None:
        raise ValueError("No balanced panel satisfies the requested minimum length")

    _, window, keep = best
    data = data[data[unit].isin(keep) & data[time].isin(window)]
    y_matrix = data.pivot(index=time, columns=unit, values=ylev).values
    l_matrix = data.pivot(index=time, columns=unit, values=llev).values
    if return_years:
        return y_matrix, l_matrix, len(keep), len(window), list(window)
    return y_matrix, l_matrix, len(keep), len(window)


def aggregation_ladder(Ylev, Llev, Glist, R=25, rng=RNG):
    """Estimate growth relationships after random aggregation into G groups."""
    _, n_units = Ylev.shape
    rows = []
    for n_groups in Glist:
        if n_groups > n_units:
            continue
        if n_groups == 1:
            result = growth_decomp(
                Ylev.sum(axis=1, keepdims=True),
                Llev.sum(axis=1, keepdims=True),
            )
            rows.append(
                {
                    "G": 1,
                    "reps": 1,
                    "no_yearfe": result["common"],
                    "yearfe": float("nan"),
                    "common": result["common"],
                    "common_share": 1.0,
                }
            )
            continue

        estimates = {
            key: []
            for key in ("no_yearfe", "yearfe", "common", "common_share")
        }
        for _ in range(R):
            groups = rng.integers(0, n_groups, size=n_units)
            if len(np.unique(groups)) < n_groups:
                groups = np.array(
                    list(range(n_groups))
                    + list(rng.integers(0, n_groups, size=n_units - n_groups))
                )
                rng.shuffle(groups)
            y_grouped = np.column_stack(
                [Ylev[:, groups == group].sum(axis=1) for group in range(n_groups)]
            )
            l_grouped = np.column_stack(
                [Llev[:, groups == group].sum(axis=1) for group in range(n_groups)]
            )
            result = growth_decomp(y_grouped, l_grouped)
            for key in estimates:
                estimates[key].append(result[key])
        rows.append(
            {
                "G": n_groups,
                "reps": R,
                **{
                    key: float(np.nanmean(values))
                    for key, values in estimates.items()
                },
            }
        )
    return rows
