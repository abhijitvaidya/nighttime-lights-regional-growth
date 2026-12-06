"""DMSP-era sub-national Henderson analysis (DOSE GRP x DMSP-OLS stable_lights,
1992-2013) — the within-sensor test of whether the sub-national growth-elasticity
collapse is VIIRS-specific. Mirrors analyze_subnational_multicountry.py
(DOSE boundaries joined by GID_1, same battery), then prints a DMSP-vs-VIIRS era comparison.

Outputs: results_subnational_dmsp.json
"""
import json, re, unicodedata, warnings
from pathlib import Path
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
warnings.filterwarnings('ignore')

BASE = Path(__file__).resolve().parent
DOSE = f'{BASE}/data/dose'
rng = np.random.default_rng(42)

_WORDS = ['province', 'prov', 'region', 'regiao', 'regione', 'departamento',
          'department', 'district', 'state', 'territory', 'governorate',
          'prefecture', 'voivodeship', 'county', 'canton', 'metropolitan',
          'autonomous', 'municipality', 'city of', 'the', 'rep', 'republic',
          'administrative', 'unit', 'not', 'available']
_SUFFIX = ['sheng', 'shi', 'laen', 'respublika', 'oblasti', 'oblast', 'okrug',
           'kray', 'krai', 'kraje', 'kraj', 'aokrug', 'rep', 'len', 'amt']

def norm(s):
    if not isinstance(s, str):
        return ''
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    s = re.sub(r'\(.*?\)', ' ', s)
    for w in _WORDS:
        s = re.sub(r'\b' + w + r'\b', ' ', s)
    s = re.sub(r'[^a-z0-9]', '', s)
    for suf in _SUFFIX:
        if s.endswith(suf) and len(s) > len(suf) + 3:
            s = s[:-len(suf)]
    return s

def best_match(dnorm, cand_norms):
    if dnorm in cand_norms:
        return dnorm, 1.0
    best, bs = None, 0.0
    # sorted: ties go to the alphabetically first candidate, independent of hash order
    for c in sorted(cand_norms):
        if not c:
            continue
        if len(dnorm) >= 4 and len(c) >= 4 and (dnorm in c or c in dnorm):
            score = 0.90 + 0.10 * (min(len(dnorm), len(c)) / max(len(dnorm), len(c)))
        else:
            score = SequenceMatcher(None, dnorm, c).ratio()
        if score > bs:
            best, bs = c, score
    return (best, bs) if bs >= 0.86 else (None, bs)

def build_dose_dmsp():
    d = pd.read_csv(f'{DOSE}/DOSE_V2.14.csv', low_memory=False)
    d['grp_real_lcu'] = d['pop'] * d['grp_pc_lcu_2015']
    p = d[(d['year'] >= 1992) & (d['year'] <= 2013) & (d['grp_real_lcu'] > 0)].dropna(subset=['grp_real_lcu']).copy()
    n = p.groupby('GID_1')['year'].nunique()
    p = p[p['GID_1'].isin(n[n >= 6].index)].copy()
    p['iso3'] = p['GID_0']; p['name_norm'] = p['region'].map(norm)
    p['log_y_lcu'] = np.log(p['grp_real_lcu'])
    return p[['iso3', 'GID_1', 'region', 'name_norm', 'year', 'log_y_lcu']]

def battery(p, xcol, ycol, min_units=5, placebo=True):
    p = p.dropna(subset=[xcol, ycol]).copy()
    nu = p['unit'].nunique()
    if nu < min_units:
        return None
    R = {'n_obs': int(len(p)), 'n_units': int(nu)}
    P = p.set_index(['unit', 'year']).sort_index()
    try:
        m = PanelOLS(P[ycol], P[[xcol]], entity_effects=True, time_effects=True).fit(
            cov_type='clustered', cluster_entity=True)
        R['unit_year_fe'] = {'psi': float(m.params[xcol]), 'se': float(m.std_errors[xcol]), 'p': float(m.pvalues[xcol])}
    except Exception:
        R['unit_year_fe'] = None
    g = p.sort_values(['unit', 'year']).copy()
    g['_dy'] = g.groupby('unit')[ycol].diff(); g['_dx'] = g.groupby('unit')[xcol].diff()
    g['_gap'] = g.groupby('unit')['year'].diff()
    g = g[g['_gap'] == 1].dropna(subset=['_dy', '_dx'])
    if g['unit'].nunique() >= min_units and len(g) > nu + 5:
        G = g.set_index(['unit', 'year']).sort_index()
        try:
            m = PanelOLS(G['_dy'], G[['_dx']], time_effects=True).fit(cov_type='clustered', cluster_entity=True)
            R['growth_yearfe'] = {'psi': float(m.params['_dx']), 'se': float(m.std_errors['_dx']),
                                  'p': float(m.pvalues['_dx']), 'n': int(m.nobs)}
        except Exception:
            R['growth_yearfe'] = None
        gc = g.groupby('unit').apply(lambda s: stats.pearsonr(s['_dx'], s['_dy'])[0]
                                     if len(s) >= 3 and s['_dx'].std() > 0 and s['_dy'].std() > 0 else np.nan).dropna()
        if len(gc):
            R['per_unit_growth_corr_median'] = float(gc.median())
            R['per_unit_growth_corr_pos_share'] = float((gc > 0).mean())
    else:
        R['growth_yearfe'] = None
    if placebo and R.get('unit_year_fe'):
        wide = p.pivot_table(index='unit', columns='year', values=xcol)
        units = wide.index.to_numpy(); bl = []
        try:
            base = float(PanelOLS(P[ycol], P[[xcol]], entity_effects=True).fit().params[xcol])
        except Exception:
            base = None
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
    dose = build_dose_dmsp()
    # DMSP over DOSE's own boundaries, joined by GID_1 (extract_dose_gadm_ntl.py --dmsp)
    ntl = pd.read_csv(f'{DOSE}/dose_gadm_dmsp.csv').dropna(subset=['stable_mean'])
    m = dose.merge(ntl[['GID_1', 'year', 'stable_mean']], on=['GID_1', 'year'], how='inner')
    m = m[m['stable_mean'] > 0].copy()
    m['log_l'] = np.log(m['stable_mean']); m['unit'] = m['GID_1']
    print(f"DMSP matched panel: {len(m)} region-years / {m.unit.nunique()} regions / {m.iso3.nunique()} countries / "
          f"{m.year.min()}-{m.year.max()}")

    out = {'meta': {'sensor': 'DMSP-OLS stable_lights', 'years': '1992-2013',
                    'gdp': 'DOSE constant-2015 LCU total real GRP',
                    'n_region_years': int(len(m)), 'n_regions': int(m.unit.nunique()),
                    'n_countries': int(m.iso3.nunique())}, 'per_country': {}}
    for iso, grp in m.groupby('iso3'):
        r = battery(grp[['unit', 'year', 'log_y_lcu', 'log_l']].copy(), 'log_l', 'log_y_lcu')
        if r:
            out['per_country'][iso] = r
    rank = sorted([(iso, v['growth_yearfe']['psi'], v['n_units'], v.get('placebo_artefact_share'))
                   for iso, v in out['per_country'].items() if v.get('growth_yearfe')], key=lambda x: x[1])
    out['ranking_growth'] = [{'iso3': i, 'growth_psi': round(p, 4), 'n_units': n,
                              'placebo_artefact_share': round(pl, 3) if pl is not None else None}
                             for i, p, n, pl in rank]

    # pooled
    P = m.set_index(['unit', 'year']).sort_index()
    lev = PanelOLS(P['log_y_lcu'], P[['log_l']], entity_effects=True, time_effects=True).fit(
        cov_type='clustered', cluster_entity=True)
    g = m.sort_values(['unit', 'year']).copy()
    g['_dy'] = g.groupby('unit')['log_y_lcu'].diff(); g['_dx'] = g.groupby('unit')['log_l'].diff()
    g['_gap'] = g.groupby('unit')['year'].diff(); g = g[g['_gap'] == 1].dropna(subset=['_dy', '_dx'])
    g['cy'] = g['iso3'] + '_' + g['year'].astype(str)
    for c in ['_dy', '_dx']:
        g[c + '_d'] = g[c] - g.groupby('cy')[c].transform('mean')
    G = g.set_index(['unit', 'year']).sort_index()
    grw = PanelOLS(G['_dy_d'], G[['_dx_d']]).fit(cov_type='clustered', cluster_entity=True)
    # country clustering (the level at which the country-year effects are removed; MacKinnon, Nielsen and Webb 2023)
    cc = pd.Series(pd.factorize(g['iso3'])[0], index=G.index)
    grw_c = PanelOLS(G['_dy_d'], G[['_dx_d']]).fit(cov_type='clustered', clusters=cc)
    out['pooled'] = {'unit_and_year_fe': {'psi': float(lev.params['log_l']), 'se': float(lev.std_errors['log_l']), 'n': int(lev.nobs)},
                     'growth_countryyear_fe': {'psi': float(grw.params['_dx_d']), 'se': float(grw.std_errors['_dx_d']),
                                               'se_country_cluster': float(grw_c.std_errors['_dx_d']),
                                               'n_countries': int(g['iso3'].nunique()), 'n': int(grw.nobs)}}

    pls = [r['placebo_artefact_share'] for r in out['ranking_growth'] if r['placebo_artefact_share'] is not None]
    neg = sum(1 for r in out['ranking_growth'] if r['growth_psi'] < 0)
    out['summary'] = {'n_countries': len(rank), 'n_negative_growth': neg,
                      'placebo_median': float(np.median(pls)) if pls else None}

    with open(f'{BASE}/results_subnational_dmsp.json', 'w') as f:
        json.dump(out, f, indent=2)

    # ---- DMSP vs VIIRS era comparison ----
    V = json.load(open(f'{BASE}/results_subnational.json'))
    print('\n' + '=' * 64)
    print('DMSP-ERA (1992-2013)  vs  VIIRS-ERA (2014-2019) — same DOSE regions')
    print('=' * 64)
    print(f"{'':<26}{'DMSP':>16}{'VIIRS':>16}")
    def row(label, dv, vv):
        print(f"{label:<26}{dv:>16}{vv:>16}")
    row('pooled growth psi', f"{out['pooled']['growth_countryyear_fe']['psi']:+.3f}",
        f"{V['pooled']['growth_countryyear_fe']['psi']:+.3f}")
    row('  (se)', f"{out['pooled']['growth_countryyear_fe']['se']:.3f}",
        f"{V['pooled']['growth_countryyear_fe']['se']:.3f}")
    row('pooled levels psi', f"{out['pooled']['unit_and_year_fe']['psi']:+.3f}",
        f"{V['pooled']['unit_and_year_fe']['psi']:+.3f}")
    row('countries (neg growth)', f"{out['summary']['n_countries']} ({neg})",
        f"{len(V['ranking_growth'])} ({sum(1 for r in V['ranking_growth'] if r['growth_psi']<0)})")
    row('placebo median', f"{out['summary']['placebo_median']:.0%}",
        f"{np.median([r['placebo_artefact_share'] for r in V['ranking_growth'] if r['placebo_artefact_share'] is not None]):.0%}")
    # India & US in both
    di = {r['iso3']: r['growth_psi'] for r in out['ranking_growth']}
    vi = {r['iso3']: r['growth_psi'] for r in V['ranking_growth']}
    for c in ['IND', 'USA', 'CHN', 'BRA', 'MEX']:
        if c in di and c in vi:
            row(f'{c} growth psi', f"{di[c]:+.3f}", f"{vi[c]:+.3f}")
    print('\nwritten: results_subnational_dmsp.json')

if __name__ == '__main__':
    main()
