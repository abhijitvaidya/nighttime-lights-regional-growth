"""Eurostat NUTS2 freshness/robustness layer (2014-2024). Eurostat current-price
NUTS2 GDP (MIO_NAC) x VIIRS median_masked over exact GISCO NUTS2 boundaries,
joined by EXACT NUTS code. For the growth design with COUNTRY-YEAR fixed effects
the national GDP deflator is absorbed, so current-price GDP yields the real
within-country elasticity with no deflation.

This adds: (i) a different, official, high-quality GDP source (robustness vs DOSE),
(ii) longer panels (10 yrs vs DOSE's 6), (iii) recency to 2024, (iv) ZERO
boundary/name-matching error. Compares to the DOSE European result.

Outputs: results_nuts_eurostat.json, nuts2_panel.csv
"""
import json, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
warnings.filterwarnings('ignore')

BASE = Path(__file__).resolve().parent
EU = f'{BASE}/data/eurostat'

def parse_val(x):
    if not isinstance(x, str):
        return np.nan
    x = x.strip()
    if x.startswith(':') or x == '':
        return np.nan
    x = re.sub(r'[a-zA-Z]', '', x).replace(':', '').strip()  # strip flags (e, p, b, d, ...)
    try:
        return float(x)
    except Exception:
        return np.nan

def load_gdp():
    df = pd.read_csv(f'{EU}/nama_10r_2gdp.tsv', sep='\t', dtype=str)
    key = df.columns[0]
    meta = df[key].str.split(',', expand=True)
    meta.columns = ['freq', 'unit', 'geo']
    df = pd.concat([meta, df.drop(columns=[key])], axis=1)
    df = df[(df['freq'] == 'A') & (df['unit'] == 'MIO_NAC')].copy()
    df = df[df['geo'].str.len() == 4]  # NUTS2
    ycols = [c for c in df.columns if c.strip().isdigit() and 2014 <= int(c.strip()) <= 2024]
    long = df.melt(id_vars=['geo'], value_vars=ycols, var_name='year', value_name='gdp')
    long['year'] = long['year'].str.strip().astype(int)
    long['gdp'] = long['gdp'].map(parse_val)
    long = long.dropna(subset=['gdp'])
    long = long[long['gdp'] > 0]
    long = long.rename(columns={'geo': 'nuts_id'})
    long['country'] = long['nuts_id'].str[:2]
    return long

def main():
    gdp = load_gdp()
    ntl = pd.read_csv(f'{EU}/nuts2_ntl.csv', dtype={'nuts_id': str})
    m = gdp.merge(ntl, on=['nuts_id', 'year'], how='inner')
    m = m[(m['gdp'] > 0) & (m['medmask_mean'] > 0)].copy()
    m['log_y'] = np.log(m['gdp']); m['log_l'] = np.log(m['medmask_mean'])
    m['log_l_av'] = np.where(m['avg_mean'] > 0, np.log(m['avg_mean']), np.nan)
    m['unit'] = m['nuts_id']
    # require >=6 years/region
    n = m.groupby('unit')['year'].nunique()
    m = m[m['unit'].isin(n[n >= 6].index)].copy()
    m.to_csv(f'{BASE}/nuts2_panel.csv', index=False)
    print(f'NUTS2 panel: {len(m)} region-years / {m.unit.nunique()} regions / '
          f'{m.country.nunique()} countries / {m.year.min()}-{m.year.max()}')

    out = {'meta': {'gdp': 'Eurostat nama_10r_2gdp MIO_NAC current price; VIIRS median_masked; '
                    'exact GISCO NUTS2 boundaries; country-year FE absorbs deflator'}}

    def pooled(df, xcol, tag):
        P = df.dropna(subset=[xcol]).set_index(['unit', 'year']).sort_index()
        lev = PanelOLS(P['log_y'], P[[xcol]], entity_effects=True, time_effects=True).fit(
            cov_type='clustered', cluster_entity=True)
        g = df.dropna(subset=[xcol]).sort_values(['unit', 'year']).copy()
        g['_dy'] = g.groupby('unit')['log_y'].diff(); g['_dx'] = g.groupby('unit')[xcol].diff()
        g['_gap'] = g.groupby('unit')['year'].diff(); g = g[g['_gap'] == 1].dropna(subset=['_dy', '_dx'])
        g['cy'] = g['country'] + '_' + g['year'].astype(str)
        for c in ['_dy', '_dx']:
            g[c + '_d'] = g[c] - g.groupby('cy')[c].transform('mean')
        G = g.set_index(['unit', 'year']).sort_index()
        grw = PanelOLS(G['_dy_d'], G[['_dx_d']]).fit(cov_type='clustered', cluster_entity=True)
        # GDP is in current national currency: country-year effects absorb national price levels and inflation
        Q = df.dropna(subset=[xcol]).assign(cy=lambda t: (t['country'] + '_' + t['year'].astype(str)).astype('category').cat.codes)
        Q = Q.set_index(['unit', 'cy']).sort_index()
        levcy = PanelOLS(Q['log_y'], Q[[xcol]], entity_effects=True, time_effects=True).fit(
            cov_type='clustered', clusters=pd.DataFrame({'c': pd.factorize(Q['country'])[0]}, index=Q.index))
        return {'levels_unit_year_fe': {'psi': float(lev.params[xcol]), 'se': float(lev.std_errors[xcol]), 'n': int(lev.nobs)},
                'levels_unit_countryyear_fe': {'psi': float(levcy.params[xcol]), 'se_country': float(levcy.std_errors[xcol]), 'n': int(levcy.nobs)},
                'growth_countryyear_fe': {'psi': float(grw.params['_dx_d']), 'se': float(grw.std_errors['_dx_d']), 'n': int(grw.nobs)}}, g

    res_mm, gmm = pooled(m, 'log_l', 'median_masked')
    res_av, _ = pooled(m, 'log_l_av', 'average')
    out['pooled_median_masked'] = res_mm
    out['pooled_average'] = res_av

    # block placebo on levels (median_masked)
    rng = np.random.default_rng(42)
    wide = m.pivot_table(index='unit', columns='year', values='log_l')
    units = wide.index.to_numpy()
    P = m.set_index(['unit', 'year']).sort_index()
    base = float(PanelOLS(P['log_y'], P[['log_l']], entity_effects=True).fit().params['log_l'])
    bl = []
    for _ in range(200):
        perm = wide.set_axis(rng.permutation(units), axis=0).stack().rename('xp').reset_index()
        perm.columns = ['unit', 'year', 'xp']
        mm2 = m[['unit', 'year', 'log_y']].merge(perm, on=['unit', 'year']).dropna()
        try:
            bl.append(float(PanelOLS(mm2.set_index(['unit', 'year'])['log_y'],
                      mm2.set_index(['unit', 'year'])[['xp']], entity_effects=True).fit().params['xp']))
        except Exception:
            pass
    out['placebo'] = {'unit_fe_base': base, 'placebo_mean': float(np.mean(bl)),
                      'artefact_share': float(np.mean(bl) / base)}

    # per-country growth elasticity
    percountry = {}
    for c, grp in m.groupby('country'):
        if grp['unit'].nunique() < 5:
            continue
        g = grp.sort_values(['unit', 'year']).copy()
        g['_dy'] = g.groupby('unit')['log_y'].diff(); g['_dx'] = g.groupby('unit')['log_l'].diff()
        g['_gap'] = g.groupby('unit')['year'].diff(); g = g[g['_gap'] == 1].dropna(subset=['_dy', '_dx'])
        if g['unit'].nunique() < 5 or len(g) < g['unit'].nunique() + 5:
            continue
        G = g.set_index(['unit', 'year']).sort_index()
        try:
            mod = PanelOLS(G['_dy'], G[['_dx']], time_effects=True).fit(cov_type='clustered', cluster_entity=True)
            percountry[c] = {'psi': round(float(mod.params['_dx']), 4), 'se': round(float(mod.std_errors['_dx']), 4),
                             'n_units': int(g['unit'].nunique())}
        except Exception:
            pass
    out['per_country'] = dict(sorted(percountry.items(), key=lambda kv: kv[1]['psi']))

    with open(f'{BASE}/results_nuts_eurostat.json', 'w') as f:
        json.dump(out, f, indent=2)

    print('\n=== EUROSTAT NUTS2 (2014-2024, exact boundaries) ===')
    print(f"median_masked  levels  psi={res_mm['levels_unit_year_fe']['psi']:+.3f} (se {res_mm['levels_unit_year_fe']['se']:.3f}, n {res_mm['levels_unit_year_fe']['n']})")
    print(f"median_masked  growth  psi={res_mm['growth_countryyear_fe']['psi']:+.3f} (se {res_mm['growth_countryyear_fe']['se']:.3f}, n {res_mm['growth_countryyear_fe']['n']})")
    print(f"average        growth  psi={res_av['growth_countryyear_fe']['psi']:+.3f} (se {res_av['growth_countryyear_fe']['se']:.3f})")
    print(f"placebo artefact share (levels): {out['placebo']['artefact_share']:.0%}")
    # compare to DOSE Europe
    try:
        D = json.load(open(f'{BASE}/results_subnational.json'))
        de = D['by_continent_growth'].get('Europe')
        if de:
            print(f"\nDOSE Europe growth (2014-2019, GAUL match): psi={de['psi']:+.3f} (se {de['se']:.3f}, {de['n_units']}u)")
        print(f"Eurostat Europe growth (2014-2024, exact NUTS): psi={res_mm['growth_countryyear_fe']['psi']:+.3f} (se {res_mm['growth_countryyear_fe']['se']:.3f}, {m.unit.nunique()}u)")
    except Exception:
        pass
    print('\nwritten: results_nuts_eurostat.json, nuts2_panel.csv')

if __name__ == '__main__':
    main()
