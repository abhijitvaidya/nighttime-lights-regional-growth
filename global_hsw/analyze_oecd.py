"""OECD freshness layer: Japan / Canada / Korea REAL regional GDP (OECD Regional
DF_GDP_ROPI, national-currency constant prices) x VIIRS median_masked, 2014-2023.
Matches OECD region names to GAUL admin-1 (TL2 for Canada=provinces; TL3 for
Japan=47 prefectures, Korea=17 regions). Growth design (year FE), levels, placebo.
Compares to the DOSE 2014-2019 result for these countries.

Outputs: results_oecd.json
"""
import json, re, unicodedata, warnings
from pathlib import Path
from difflib import SequenceMatcher
import numpy as np, pandas as pd
from linearmodels.panel import PanelOLS
warnings.filterwarnings('ignore'); rng = np.random.default_rng(42)
BASE = Path(__file__).resolve().parent

def norm(s):
    if not isinstance(s, str): return ''
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    s = re.sub(r'\(.*?\)', ' ', s)
    for w in ['prefecture', 'province', 'region', 'do', 'si', 'ken', 'fu', 'to', 'the']:
        s = re.sub(r'\b' + w + r'\b', ' ', s)
    s = re.sub(r'[^a-z0-9]', '', s)
    for suf in ['do', 'ken', 'prefecture']:
        if s.endswith(suf) and len(s) > len(suf) + 3: s = s[:-len(suf)]
    return s

def best(d, pool):
    if d in pool: return d, 1.0
    b, bs = None, 0.0
    # sorted: ties go to the alphabetically first candidate, independent of hash order
    for c in sorted(pool):
        if not c: continue
        if len(d) >= 4 and len(c) >= 4 and (d in c or c in d):
            sc = 0.90 + 0.10 * min(len(d), len(c)) / max(len(d), len(c))
        else:
            sc = SequenceMatcher(None, d, c).ratio()
        if sc > bs: b, bs = c, sc
    return (b, bs) if bs >= 0.84 else (None, bs)

gdp = pd.read_csv(f'{BASE}/data/oecd/oecd_gdp_real.csv', low_memory=False)
gdp = gdp[(gdp.MEASURE == 'GDP') & (gdp.UNIT_MEASURE == 'XDC')].copy()
ntl = pd.read_csv(f'{BASE}/data/oecd/oecd_ntl.csv')
LEVEL = {'CAN': 'TL2', 'JPN': 'TL3', 'KOR': 'TL3'}

def battery(m, tag):
    P = m.set_index(['unit', 'year']).sort_index()
    lev = PanelOLS(P['ly'], P[['ll']], entity_effects=True, time_effects=True).fit(cov_type='clustered', cluster_entity=True)
    g = m.sort_values(['unit', 'year']).copy()
    g['dy'] = g.groupby('unit')['ly'].diff(); g['dx'] = g.groupby('unit')['ll'].diff()
    g['gp'] = g.groupby('unit')['year'].diff(); g = g[g.gp == 1].dropna(subset=['dy', 'dx'])
    G = g.set_index(['unit', 'year']).sort_index()
    grw = PanelOLS(G['dy'], G[['dx']], time_effects=True).fit(cov_type='clustered', cluster_entity=True)
    # growth placebo
    wide = g.pivot_table(index='unit', columns='year', values='dx'); units = wide.index.to_numpy(); bl = []
    for _ in range(200):
        perm = wide.set_axis(rng.permutation(units), axis=0).stack().rename('xp').reset_index()
        perm.columns = ['unit', 'year', 'xp']
        mm = g[['unit', 'year', 'dy']].merge(perm, on=['unit', 'year']).dropna()
        try:
            M = mm.set_index(['unit', 'year']).sort_index()
            bl.append(float(PanelOLS(M['dy'], M[['xp']], time_effects=True).fit().params['xp']))
        except Exception: pass
    return {'n_units': int(m.unit.nunique()), 'n_obs': int(len(m)), 'years': f'{int(m.year.min())}-{int(m.year.max())}',
            'levels': {'psi': float(lev.params['ll']), 'se': float(lev.std_errors['ll'])},
            'growth': {'psi': float(grw.params['dx']), 'se': float(grw.std_errors['dx']), 'n': int(grw.nobs)},
            'placebo_growth_share': float(np.mean(bl) / grw.params['dx']) if grw.params['dx'] else None}

out = {'meta': {'gdp': 'OECD DF_GDP_ROPI real GDP (XDC constant prices); VIIRS median_masked; 2014-2023'}}
allm = []
for iso in ['JPN', 'CAN', 'KOR']:
    gg = gdp[(gdp.COUNTRY == iso) & (gdp.TERRITORIAL_LEVEL == LEVEL[iso])].copy()
    gg['nn'] = gg['Reference area'].map(norm)
    gg = gg.rename(columns={'TIME_PERIOD': 'year', 'OBS_VALUE': 'gdp'})[['nn', 'year', 'gdp']]
    gg = gg[(gg.year >= 2014) & (gg.year <= 2023) & (gg.gdp > 0)]
    nn = ntl[ntl.iso3 == iso].copy(); nn['nn'] = nn['adm1_name'].map(norm)
    nn = nn.groupby(['nn', 'year'])['medmask_mean'].mean().reset_index()
    # crosswalk gdp-name -> gaul-name
    pool = set(x for x in nn['nn'].unique() if x)
    xw = {}
    for d in gg['nn'].unique():
        mt, sc = best(d, pool - set(xw.values()))
        if mt: xw[d] = mt
    gg['gn'] = gg['nn'].map(xw)
    m = gg.dropna(subset=['gn']).merge(nn.rename(columns={'nn': 'gn'}), on=['gn', 'year'], how='inner')
    m = m[(m.gdp > 0) & (m.medmask_mean > 0)].copy()
    m['ly'] = np.log(m.gdp); m['ll'] = np.log(m.medmask_mean); m['unit'] = m['gn']; m['iso'] = iso
    n = m.groupby('unit')['year'].nunique(); m = m[m.unit.isin(n[n >= 6].index)]
    out[iso] = battery(m, iso)
    out[iso]['matched'] = f"{m.unit.nunique()}/{gg['nn'].nunique()}"
    allm.append(m)
    print(f"{iso}: matched {m.unit.nunique()}/{gg['nn'].nunique()} regions, {out[iso]['years']}, "
          f"growth psi={out[iso]['growth']['psi']:+.3f} (se {out[iso]['growth']['se']:.3f}), "
          f"levels {out[iso]['levels']['psi']:+.3f}, growth-placebo {out[iso]['placebo_growth_share']:.0%}")

# pooled 3-country growth with country-year FE
M = pd.concat(allm)
g = M.sort_values(['unit', 'year']).copy()
g['dy'] = g.groupby('unit')['ly'].diff(); g['dx'] = g.groupby('unit')['ll'].diff()
g['gp'] = g.groupby('unit')['year'].diff(); g = g[g.gp == 1].dropna(subset=['dy', 'dx'])
g['cy'] = g['iso'] + '_' + g['year'].astype(str)
for c in ['dy', 'dx']: g[c + 'd'] = g[c] - g.groupby('cy')[c].transform('mean')
G = g.set_index(['unit', 'year']).sort_index()
pm = PanelOLS(G['dyd'], G[['dxd']]).fit(cov_type='clustered', cluster_entity=True)
out['pooled_growth_countryyear_fe'] = {'psi': float(pm.params['dxd']), 'se': float(pm.std_errors['dxd']), 'n': int(pm.nobs)}
print(f"\nPOOLED (JPN+CAN+KOR) growth, country-year FE: psi={pm.params['dxd']:+.3f} (se {pm.std_errors['dxd']:.3f}, n {int(pm.nobs)})")
json.dump(out, open(f'{BASE}/results_oecd.json', 'w'), indent=2)
print('written results_oecd.json')
