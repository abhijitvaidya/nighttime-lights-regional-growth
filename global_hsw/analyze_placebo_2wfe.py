"""Placebo reassignment test for the pooled level regressions (Section 6, Table 3).

Log regional GDP is regressed on log radiance with three sets of fixed effects:
region effects; region and global-year effects; region and country-year effects.
Each draw reassigns complete radiance histories across regions that share a
country and an identical set of observed years, so that every recipient row
receives a donor value for the same year. No row is dropped and the estimation
sample is the same 6,506 observations in every draw. Within each stratum of two
or more regions the reassignment is a derangement (no region keeps its own
history); regions in single-region strata keep their own history and are
counted in the support report.

The reassignment is a placebo: regional light histories were not randomly
assigned, so this is a diagnostic of how much of each coefficient survives
without region-specific matching, not a Fisher randomisation test.

The same draws also score annual changes: consecutive within-region changes in log
GDP and reassigned log radiance, demeaned within country-year, on fixed support.

The panel window comes from p4_config.py (2014-2019). With P4_PANEL_START=2013 the script reads the
robustness panel, forms the year-pattern strata anew with the same seed, and writes _2013 outputs.

Outputs: results_placebo_2wfe.json, data/placebo_2wfe_draws.csv
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

BASE = Path(__file__).resolve().parent
SEED = 20261026
N_DRAWS = 1999
MODES = [('fe', 'pooled_unit_fe'),
         ('gy', 'pooled_unit_globalyear_fe'),
         ('cy', 'pooled_unit_countryyear_fe')]

import sys
sys.path.insert(0, str(BASE))
from p4_config import out_name, panel_path  # noqa: E402
d = pd.read_csv(panel_path(BASE)).dropna(subset=['log_l', 'log_y_lcu']).reset_index(drop=True)
d['cy'] = (d['iso3'] + '_' + d['year'].astype(str)).astype('category').cat.codes


def fit(df, xcol, mode):
    """mode: 'fe' region FE; 'gy' region + global-year FE; 'cy' region + country-year FE."""
    tcol = 'cy' if mode == 'cy' else 'year'
    P = df.set_index(['GID_1', tcol])[['log_y_lcu', xcol]].sort_index()
    m = PanelOLS(P['log_y_lcu'], P[[xcol]], entity_effects=True,
                 time_effects=(mode != 'fe')).fit()
    return float(m.params[xcol])


# strata: country x identical observed-year pattern
pattern = d.groupby('GID_1')['year'].apply(lambda s: tuple(sorted(s)))
country = d.groupby('GID_1')['iso3'].first()
strata = {}
for unit in pattern.index:
    strata.setdefault((country[unit], pattern[unit]), []).append(unit)
sizes = np.array([len(v) for v in strata.values()])
support = {
    'n_strata': int(len(strata)),
    'n_singleton_strata': int((sizes == 1).sum()),
    'units_in_singleton_strata': int(sizes[sizes == 1].sum()),
    'units_reassigned': int(sizes[sizes > 1].sum()),
    'n_year_patterns': int(pattern.nunique()),
    'countries_with_mixed_patterns': sorted(
        c for c, g in pattern.groupby(country) if g.nunique() > 1),
}

rng = np.random.default_rng(SEED)


def derange(units):
    units = np.asarray(units)
    if len(units) < 2:
        return units
    while True:
        p = rng.permutation(units)
        if not (p == units).any():
            return p


# Annual changes on fixed support: consecutive years within region, demeaned within
# the country-year of the later year (the estimand of the Section 5 headline).
d = d.sort_values(['GID_1', 'year']).reset_index(drop=True)
prev = d.groupby('GID_1')['year'].shift()
cur_idx = np.flatnonzero((d['year'] - prev).eq(1).to_numpy())
prev_idx = cur_idx - 1
grp = pd.factorize(d['cy'].to_numpy()[cur_idx])[0]


ctry = pd.factorize(d['iso3'].to_numpy()[cur_idx])[0]


def annual_slope(x, with_t=False):
    """Annual slope on country-year-demeaned changes; with_t also returns the country-clustered t
    (CR1, G = countries with variation), the statistic Young (2019) recommends for randomization-style
    comparisons because coefficient draws can be more concentrated than the observed estimate's sampling
    distribution."""
    dy = d['log_y_lcu'].to_numpy()[cur_idx] - d['log_y_lcu'].to_numpy()[prev_idx]
    dx = x[cur_idx] - x[prev_idx]
    cnt = np.bincount(grp)
    dy = dy - (np.bincount(grp, dy) / cnt)[grp]
    dx = dx - (np.bincount(grp, dx) / cnt)[grp]
    sxx = (dx * dx).sum()
    b = float((dx * dy).sum() / sxx)
    if not with_t:
        return b
    score = np.bincount(ctry, weights=dx * (dy - b * dx))
    G = int((np.bincount(ctry, weights=dx * dx) > 1e-12).sum())
    return b, float(b / np.sqrt((score ** 2).sum() / sxx ** 2 * G / (G - 1)))


light = d.set_index(['GID_1', 'year'])['log_l']
bases = {m: fit(d, 'log_l', m) for m, _ in MODES}
base_annual, base_annual_t = annual_slope(d['log_l'].to_numpy(), with_t=True)
draws = {m: np.empty(N_DRAWS) for m, _ in MODES}
draws_annual = np.empty(N_DRAWS)
draws_annual_t = np.empty(N_DRAWS)
for k in range(N_DRAWS):
    mapping = {}
    for units in strata.values():
        mapping.update(dict(zip(units, derange(units))))
    donor = d['GID_1'].map(mapping)
    xp = light.reindex(pd.MultiIndex.from_arrays([donor, d['year']])).to_numpy()
    if np.isnan(xp).any():
        raise RuntimeError('reassigned history missing a recipient year')
    sub = d.assign(xp=xp)
    for m, _ in MODES:
        draws[m][k] = fit(sub, 'xp', m)
    draws_annual[k], draws_annual_t[k] = annual_slope(xp, with_t=True)
    if (k + 1) % 200 == 0:
        print(f'  {k + 1}/{N_DRAWS} draws', flush=True)

out = {'n_draws': N_DRAWS, 'seed': SEED, 'first_year': int(d['year'].min()),
       'last_year': int(d['year'].max()), 'n_obs': int(len(d)),
       'n_units': int(d['GID_1'].nunique()), 'n_countries': int(d['iso3'].nunique()),
       'support': support}
for m, key in MODES:
    base, a = bases[m], draws[m]
    out[key] = {'base': base, 'placebo_mean': float(a.mean()), 'placebo_sd': float(a.std()),
                'placebo_share': float(a.mean() / base),
                'q025': float(np.quantile(a, 0.025)), 'q975': float(np.quantile(a, 0.975)),
                'n_at_or_above': int((a >= base).sum()),
                'p_upper': float((1 + (a >= base).sum()) / (N_DRAWS + 1))}
    print(f"{key}: observed={base:+.4f} placebo mean={a.mean():+.4f} "
          f"share={a.mean() / base:.3f} p_upper={out[key]['p_upper']:.3f}", flush=True)
a = draws_annual
out['annual_countryyear_changes'] = {
    'base': base_annual, 'n_changes': int(len(cur_idx)), 'placebo_mean': float(a.mean()),
    'q025': float(np.quantile(a, 0.025)), 'q975': float(np.quantile(a, 0.975)),
    'n_at_or_above': int((a >= base_annual).sum()),
    'p_upper': float((1 + (a >= base_annual).sum()) / (N_DRAWS + 1)),
    't_base_country_cluster': base_annual_t,
    't_q025': float(np.quantile(draws_annual_t, 0.025)), 't_q975': float(np.quantile(draws_annual_t, 0.975)),
    't_n_at_or_above': int((draws_annual_t >= base_annual_t).sum()),
    't_p_upper': float((1 + (draws_annual_t >= base_annual_t).sum()) / (N_DRAWS + 1))}
print(f"annual changes: observed={base_annual:+.4f} placebo mean={a.mean():+.4f} "
      f"95% [{out['annual_countryyear_changes']['q025']:+.4f}, {out['annual_countryyear_changes']['q975']:+.4f}] "
      f"n_at_or_above={out['annual_countryyear_changes']['n_at_or_above']}", flush=True)
out['note'] = ('With fixed recipient rows the three rung statistics are affine '
               'transforms of one another across draws, so the three upper-tail '
               'p-values coincide: the ladder is one matching diagnostic, not three.')
out['draw_correlation'] = {
    'fe_cy': float(np.corrcoef(draws['fe'], draws['cy'])[0, 1]),
    'gy_cy': float(np.corrcoef(draws['gy'], draws['cy'])[0, 1]),
}

with open(BASE / out_name('results_placebo_2wfe.json'), 'w') as f:
    json.dump(out, f, indent=2)
frame = pd.DataFrame({key: draws[m] for m, key in MODES})
frame['annual_countryyear_changes'] = draws_annual
frame['annual_countryyear_changes_t'] = draws_annual_t
frame.to_csv(BASE / 'data' / out_name('placebo_2wfe_draws.csv'), index_label='draw')
print('written:', out_name('results_placebo_2wfe.json'), out_name('placebo_2wfe_draws.csv'), flush=True)
