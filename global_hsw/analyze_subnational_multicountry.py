"""Multi-country sub-national Henderson analysis (DOSE GRP x VIIRS NTL over DOSE's own boundaries).

Reads the GID_1-joined panel (build_dose_matched_panel.py; window from p4_config.py), then for each
country with enough regions runs a common Henderson-style estimation battery:
  - unit + year FE (levels)
  - Henderson growth design (Dlog GDP on Dlog NTL, year FE)  [HEADLINE]
  - long difference (first vs last common year)
  - per-unit growth correlation (median, % positive)
  - block-permutation placebo on the unit-FE level spec -> artefact share

Ranks countries by the growth-design elasticity, pools across countries using
country-by-year effects, and reports continent-level breakdowns.

Output: results_subnational.json (results_subnational_2013.json with P4_PANEL_START=2013)
"""
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
warnings.filterwarnings('ignore')

BASE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(BASE))
from p4_config import out_name, panel_path  # noqa: E402
DOSE = f'{BASE}/data/dose'
rng = np.random.default_rng(42)

# continent lookup for the breakdown
CONT = {
    'Europe': ['ALB','AUT','BEL','BGR','BIH','BLR','CHE','CZE','DEU','DNK','ESP','EST',
               'FIN','FRA','GBR','GRC','HRV','HUN','ITA','LTU','LVA','MKD','NLD','NOR',
               'POL','PRT','ROU','RUS','SRB','SVK','SVN','SWE','UKR','GEO','AZE'],
    'Asia': ['CHN','IDN','IND','IRN','JPN','KAZ','KGZ','KOR','LKA','MNG','MYS','PHL',
             'THA','UZB','VNM'],
    'Americas': ['ARG','BHS','BOL','BRA','CAN','CHL','COL','ECU','MEX','PAN','PER','PRY','USA'],
    'Africa': ['KEN','MAR','MOZ','NGA'],
    'Oceania': ['AUS','NZL'],
}
ISO2CONT = {c: k for k, v in CONT.items() for c in v}

def battery(p, xcol, ycol, min_units=5, placebo=True):
    """p: long panel with columns unit, year, ycol, xcol. Returns dict of specs."""
    p = p.dropna(subset=[xcol, ycol]).copy()
    nu = p['unit'].nunique()
    if nu < min_units:
        return None
    R = {'n_obs': int(len(p)), 'n_units': int(nu)}
    P = p.set_index(['unit', 'year']).sort_index()
    try:
        m = PanelOLS(P[ycol], P[[xcol]], entity_effects=True, time_effects=True).fit(
            cov_type='clustered', cluster_entity=True)
        R['unit_year_fe'] = {'psi': float(m.params[xcol]), 'se': float(m.std_errors[xcol]),
                             'p': float(m.pvalues[xcol])}
    except Exception:
        R['unit_year_fe'] = None
    # Henderson growth design
    g = p.sort_values(['unit', 'year']).copy()
    g['_dy'] = g.groupby('unit')[ycol].diff()
    g['_dx'] = g.groupby('unit')[xcol].diff()
    g['_gap'] = g.groupby('unit')['year'].diff()
    g = g[g['_gap'] == 1].dropna(subset=['_dy', '_dx'])
    if g['unit'].nunique() >= min_units and len(g) > nu + 5:
        G = g.set_index(['unit', 'year']).sort_index()
        try:
            m = PanelOLS(G['_dy'], G[['_dx']], time_effects=True).fit(
                cov_type='clustered', cluster_entity=True)
            R['growth_yearfe'] = {'psi': float(m.params['_dx']), 'se': float(m.std_errors['_dx']),
                                  'p': float(m.pvalues['_dx']), 'n': int(m.nobs)}
        except Exception:
            R['growth_yearfe'] = None
        gc = g.groupby('unit').apply(
            lambda s: stats.pearsonr(s['_dx'], s['_dy'])[0]
            if len(s) >= 3 and s['_dx'].std() > 0 and s['_dy'].std() > 0 else np.nan).dropna()
        if len(gc):
            R['per_unit_growth_corr_median'] = float(gc.median())
            R['per_unit_growth_corr_pos_share'] = float((gc > 0).mean())
    else:
        R['growth_yearfe'] = None
    # long difference
    yrs = sorted(p['year'].unique())
    a = p[p['year'] == yrs[0]].set_index('unit'); b = p[p['year'] == yrs[-1]].set_index('unit')
    com = a.index.intersection(b.index)
    if len(com) >= min_units:
        dy = b.loc[com, ycol] - a.loc[com, ycol]; dx = b.loc[com, xcol] - a.loc[com, xcol]
        ok = dx.notna() & dy.notna()
        if ok.sum() >= min_units:
            ml = sm.OLS(dy[ok], sm.add_constant(pd.DataFrame({'d': dx[ok]}))).fit(cov_type='HC1')
            R['long_diff'] = {'psi': float(ml.params['d']), 'se': float(ml.bse['d']),
                              'n': int(ml.nobs), 'span': f'{yrs[0]}-{yrs[-1]}'}
    # block placebo on unit-FE level spec
    if placebo and R.get('unit_year_fe'):
        wide = p.pivot_table(index='unit', columns='year', values=xcol)
        units = wide.index.to_numpy(); bl = []
        base = None
        try:
            base = float(PanelOLS(P[ycol], P[[xcol]], entity_effects=True).fit().params[xcol])
        except Exception:
            pass
        for _ in range(150):
            perm = wide.set_axis(rng.permutation(units), axis=0).stack().rename('xp').reset_index()
            perm.columns = ['unit', 'year', 'xp']
            mm = p[['unit', 'year', ycol]].merge(perm, on=['unit', 'year']).dropna()
            try:
                bl.append(float(PanelOLS(mm.set_index(['unit', 'year'])[ycol],
                          mm.set_index(['unit', 'year'])[['xp']], entity_effects=True).fit().params['xp']))
            except Exception:
                pass
        if bl and base:
            R['placebo_unit_fe_mean'] = float(np.mean(bl))
            R['placebo_artefact_share'] = float(np.mean(bl) / base) if base else None
    return R

def main():
    # DOSE output joined to radiance over DOSE's own boundaries by GID_1 (build_dose_matched_panel.py)
    m = pd.read_csv(panel_path(BASE))
    print(f'panel: {len(m)} region-years / {m.unit.nunique()} regions / {m.iso3.nunique()} countries, '
          f'{m.year.min()}-{m.year.max()}')

    # per-country (median_masked headline, GDP in constant LCU)
    out = {'meta': {'gdp': 'DOSE constant-2015 LCU total real GRP (pop*grp_pc_lcu_2015)',
                    'ntl': 'VNL median_masked over DOSE region polygons (GADM 3.6 level 1 and DOSE non-GADM), joined by GID_1',
                    'years': [int(m.year.min()), int(m.year.max())],
                    'regions': int(m.unit.nunique()), 'countries': int(m.iso3.nunique())},
           'per_country': {}}
    for iso, grp in m.groupby('iso3'):
        r = battery(grp[['unit', 'year', 'log_y_lcu', 'log_l']].copy(),
                    'log_l', 'log_y_lcu', min_units=5, placebo=True)
        if r:
            r['continent'] = ISO2CONT.get(iso, '?')
            out['per_country'][iso] = r

    # ranking by growth elasticity
    rank = [(iso, v['growth_yearfe']['psi'], v['n_units'],
             v.get('placebo_artefact_share'), v['continent'])
            for iso, v in out['per_country'].items() if v.get('growth_yearfe')]
    rank.sort(key=lambda x: x[1])
    print('\n=== PER-COUNTRY HENDERSON GROWTH ELASTICITY (ascending) ===')
    print(f"{'iso':<5}{'growth_psi':>11}{'n_units':>9}{'placebo%':>10}  continent")
    for iso, psi, nu, pl, ct in rank:
        pls = f'{pl:.0%}' if pl is not None else '  -'
        print(f'{iso:<5}{psi:>+11.3f}{nu:>9}{pls:>10}  {ct}')
    out['ranking_growth'] = [{'iso3': iso, 'growth_psi': round(psi, 4), 'n_units': nu,
                              'placebo_artefact_share': round(pl, 3) if pl is not None else None,
                              'continent': ct} for iso, psi, nu, pl, ct in rank]

    # pooled multi-country: country x year FE (within-country, year-demeaned)
    m['cy'] = m['iso3'] + '_' + m['year'].astype(str)
    pooled = {}
    P = m.set_index(['unit', 'year']).sort_index()
    try:
        # levels: unit FE + country-year FE absorbed via dummies on log_y residualization
        mod = PanelOLS(P['log_y_lcu'], P[['log_l']], entity_effects=True, time_effects=True).fit(
            cov_type='clustered', cluster_entity=True)
        pooled['unit_and_year_fe'] = {'psi': float(mod.params['log_l']),
                                      'se': float(mod.std_errors['log_l']), 'n': int(mod.nobs)}
    except Exception as e:
        pooled['unit_and_year_fe'] = None
    # pooled growth design with country-year FE
    g = m.sort_values(['unit', 'year']).copy()
    g['_dy'] = g.groupby('unit')['log_y_lcu'].diff()
    g['_dx'] = g.groupby('unit')['log_l'].diff()
    g['_gap'] = g.groupby('unit')['year'].diff()
    g = g[g['_gap'] == 1].dropna(subset=['_dy', '_dx'])
    g['cy'] = g['iso3'] + '_' + g['year'].astype(str)
    # absorb country-year FE by demeaning within cy
    for c in ['_dy', '_dx']:
        g[c + '_d'] = g[c] - g.groupby('cy')[c].transform('mean')
    Gp = g.set_index(['unit', 'year']).sort_index()
    try:
        mod = PanelOLS(Gp['_dy_d'], Gp[['_dx_d']]).fit(cov_type='clustered', cluster_entity=True)
        pooled['growth_countryyear_fe'] = {'psi': float(mod.params['_dx_d']),
                                           'se': float(mod.std_errors['_dx_d']), 'n': int(mod.nobs)}
    except Exception:
        pooled['growth_countryyear_fe'] = None
    out['pooled'] = pooled
    print('\n=== POOLED MULTI-COUNTRY ===')
    for k, v in pooled.items():
        if v: print(f"  {k:<26} psi={v['psi']:+.3f} (se {v['se']:.3f}, n {v['n']})")

    # by-continent growth design (country-year FE within continent)
    bycont = {}
    for cont, isos in CONT.items():
        sub = g[g['iso3'].isin(isos)]
        if sub['unit'].nunique() < 8:
            continue
        Gs = sub.set_index(['unit', 'year']).sort_index()
        try:
            mod = PanelOLS(Gs['_dy_d'], Gs[['_dx_d']]).fit(cov_type='clustered', cluster_entity=True)
            bycont[cont] = {'psi': float(mod.params['_dx_d']), 'se': float(mod.std_errors['_dx_d']),
                            'n_units': int(sub['unit'].nunique()), 'n': int(mod.nobs)}
        except Exception:
            pass
    out['by_continent_growth'] = bycont
    print('\n=== BY CONTINENT (growth design, country-year FE) ===')
    for k, v in bycont.items():
        print(f"  {k:<10} psi={v['psi']:+.3f} (se {v['se']:.3f}, {v['n_units']} units, n {v['n']})")

    with open(BASE / out_name('results_subnational.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print('\nwritten:', out_name('results_subnational.json'))

if __name__ == '__main__':
    main()
