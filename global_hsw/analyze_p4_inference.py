"""Country-level inference for the annual regional coefficients (Section 5).

The headline annual coefficients in results_p4_weighting.json cluster by region.
Regional changes within a country share national shocks and accounting methods,
so this script adds, on the same country-year-demeaned changes:

- country-clustered CR1 standard errors with t(G-1) reference;
- a restricted wild-cluster bootstrap-t over countries (Webb six-point weights);
- a two one-sided equivalence test against +/-0.05;
- the estimate without countries whose regional accounts use a non-calendar year;
- the estimate without annual changes that end in a year DOSE flags as a structural change
  (new source, boundary change, or join to an earlier DOSE version);
- jackknife (CV3) standard errors from the leave-one-country-out estimates, wild-cluster
  bootstrap equivalence tests at +/-0.05 and a wild-cluster bootstrap-t 90 percent interval
  (MacKinnon, Nielsen and Webb 2023), cluster sizes and partial leverage by country;
- the mean within-country-year Spearman rank correlation of regional light and GDP growth;
- single-region countries contribute no variation after country-year demeaning, so the main
  estimates use the identifying countries and G counts only those;
- country-clustered standard errors for the three level specifications of Table 3;
- country clustering for the exact-boundary Eurostat NUTS2 annual coefficient.

Output: results_p4_inference.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
from scipy import stats
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p4_config import out_name, panel_path  # noqa: E402

BASE = Path(__file__).resolve().parent
SEED = 20261026
B = 9999
BOUND = 0.05
# Regional accounts on a non-calendar year: India and Japan (April-March),
# New Zealand (year to March), Australia (July-June), Iran (Persian year).
NONCALENDAR = ['AUS', 'IND', 'IRN', 'JPN', 'NZL']
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def growth_panel(d, unit, group, ly, lx):
    d = d.sort_values([unit, 'year']).copy()
    d['dy'] = d.groupby(unit)[ly].diff()
    d['dx'] = d.groupby(unit)[lx].diff()
    d['gap'] = d.groupby(unit)['year'].diff()
    d = d[d['gap'].eq(1)].dropna(subset=['dy', 'dx']).copy()
    for c in ['dy', 'dx']:
        d[c + '_d'] = d[c] - d.groupby([group, 'year'])[c].transform('mean')
    d['w'] = d[group].map(1.0 / d.groupby(group).size())
    return d


def clustered(d, group, weighted=False):
    model = (sm.WLS(d['dy_d'], d[['dx_d']], weights=d['w']) if weighted
             else sm.OLS(d['dy_d'], d[['dx_d']]))
    f = model.fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d[group])[0]})
    G = int(d[group].nunique())
    psi, se = float(f.params['dx_d']), float(f.bse['dx_d'])
    tcrit90 = stats.t.ppf(0.95, G - 1)
    tcrit95 = stats.t.ppf(0.975, G - 1)
    p_lower = 1 - stats.t.cdf((psi + BOUND) / se, G - 1)
    p_upper = stats.t.cdf((psi - BOUND) / se, G - 1)
    return {'psi': psi, 'se': se, 'G': G, 'n': int(f.nobs),
            'p_t_G_minus_1': float(2 * (1 - stats.t.cdf(abs(psi / se), G - 1))),
            'ci95': [psi - tcrit95 * se, psi + tcrit95 * se],
            'ci90': [psi - tcrit90 * se, psi + tcrit90 * se],
            'tost_bound': BOUND, 'tost_p': float(max(p_lower, p_upper))}


def wild_cluster(d, group, weighted=False, rng=None):
    """Restricted (psi = 0) wild-cluster bootstrap-t; no intercept after demeaning."""
    y = d['dy_d'].to_numpy()
    x = d['dx_d'].to_numpy()
    g = pd.factorize(d[group])[0]
    G = g.max() + 1
    w = d['w'].to_numpy() if weighted else np.ones_like(y)
    sxx = (w * x * x).sum()

    def tstat(yv):
        b = (w * x * yv).sum() / sxx
        score = np.bincount(g, weights=w * x * (yv - b * x), minlength=G)
        return b / np.sqrt((score ** 2).sum() / sxx ** 2 * G / (G - 1))

    t0 = tstat(y)
    ts = np.array([tstat(y * rng.choice(WEBB, G)[g]) for _ in range(B)])
    return {'t': float(t0), 'p_two_sided': float((np.abs(ts) >= abs(t0)).mean()),
            'B': B, 'G': int(G), 'weights': 'Webb six-point', 'null': 'restricted, psi = 0'}



def jackknife(d, group, weighted=False):
    """CV3: leave-one-cluster-out estimates; variance (G-1)/G * sum (b_(g) - b)^2."""
    def est(df):
        w = df['w'] if weighted else 1.0
        return float((w * df['dx_d'] * df['dy_d']).sum() / (w * df['dx_d'] ** 2).sum())
    b = est(d)
    gs = sorted(d[group].unique())
    loo = np.array([est(d[d[group] != c]) for c in gs])
    G = len(gs)
    se = float(np.sqrt((G - 1) / G * ((loo - b) ** 2).sum()))
    t90 = stats.t.ppf(0.95, G - 1)
    p_lower = 1 - stats.t.cdf((b + BOUND) / se, G - 1)
    p_upper = stats.t.cdf((b - BOUND) / se, G - 1)
    return {'psi': b, 'se_cv3': se, 'G': G, 'ci90': [b - t90 * se, b + t90 * se],
            'tost_p': float(max(p_lower, p_upper)), 'loo_min': float(loo.min()), 'loo_max': float(loo.max())}


def wild_tost(d, group, weighted=False, rng=None):
    """Wild-cluster bootstrap (Webb weights) equivalence test and bootstrap-t 90 percent interval.

    Each one-sided test imposes its null (psi = -BOUND or psi = +BOUND) on the bootstrap DGP; the
    interval uses unrestricted residuals and percentile-t critical values."""
    y = d['dy_d'].to_numpy(); x = d['dx_d'].to_numpy()
    g = pd.factorize(d[group])[0]; G = g.max() + 1
    w = d['w'].to_numpy() if weighted else np.ones_like(y)
    sxx = (w * x * x).sum()

    def b_se(yv):
        b = (w * x * yv).sum() / sxx
        score = np.bincount(g, weights=w * x * (yv - b * x), minlength=G)
        return b, np.sqrt((score ** 2).sum() / sxx ** 2 * G / (G - 1))

    b0, se0 = b_se(y)
    V = rng.choice(WEBB, size=(B, G))
    out = {}
    for name, null in (('lower', -BOUND), ('upper', BOUND)):
        e = y - null * x
        ts = np.empty(B)
        for k in range(B):
            bk, sk = b_se(null * x + e * V[k][g])
            ts[k] = (bk - null) / sk
        t0 = (b0 - null) / se0
        out[name] = float((ts >= t0).mean()) if name == 'lower' else float((ts <= t0).mean())
    e = y - b0 * x
    tu = np.empty(B)
    for k in range(B):
        bk, sk = b_se(b0 * x + e * V[k][g])
        tu[k] = (bk - b0) / sk
    q05, q95 = np.quantile(tu, [0.05, 0.95])
    return {'tost_p': max(out['lower'], out['upper']), 'p_lower': out['lower'], 'p_upper': out['upper'],
            'ci90_bootstrap_t': [float(b0 - q95 * se0), float(b0 - q05 * se0)], 'B': B, 'weights': 'Webb six-point'}


def leverage(d, group):
    """Cluster sizes and partial leverage of each cluster for the single regressor (sum x^2 share)."""
    sizes = d.groupby(group).size()
    lev = (d['dx_d'] ** 2).groupby(d[group]).sum() / (d['dx_d'] ** 2).sum()
    top = lev.sort_values(ascending=False).head(5)
    return {'cluster_size_min': int(sizes.min()), 'cluster_size_median': float(sizes.median()),
            'cluster_size_max': int(sizes.max()), 'largest_cluster': str(sizes.idxmax()),
            'max_partial_leverage': float(lev.max()), 'max_leverage_cluster': str(lev.idxmax()),
            'mean_partial_leverage': float(lev.mean()),
            'top5_leverage': {str(k): float(v) for k, v in top.items()}}


def rank_correlation(g, rng, min_regions=5):
    """Mean within-country-year Spearman correlation of regional light and GDP growth.

    Country-years need at least min_regions regions and variation in both changes; correlations are
    averaged over years within country, then over countries (equal country weight); 95 percent interval
    from resampling countries."""
    rows = []
    for (c, t), q in g.groupby(['iso3', 'year']):
        if len(q) >= min_regions and q['dx'].std() > 0 and q['dy'].std() > 0:
            rows.append((c, t, stats.spearmanr(q['dx'], q['dy'])[0]))
    r = pd.DataFrame(rows, columns=['iso3', 'year', 'rho'])
    by_c = r.groupby('iso3')['rho'].mean()
    boot = np.array([rng.choice(by_c.to_numpy(), len(by_c)).mean() for _ in range(B)])
    return {'mean': float(by_c.mean()), 'median': float(by_c.median()), 'n_countries': int(len(by_c)),
            'n_country_years': int(len(r)), 'share_countries_positive': float((by_c > 0).mean()),
            'ci95_country_resampled': [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            'min_regions': min_regions}

def level_rungs(d):
    d = d.copy()
    d['cy'] = (d['iso3'] + '_' + d['year'].astype(str)).astype('category').cat.codes
    out = {}
    for mode, key in [('fe', 'pooled_unit_fe'), ('gy', 'pooled_unit_globalyear_fe'),
                      ('cy', 'pooled_unit_countryyear_fe')]:
        tcol = 'cy' if mode == 'cy' else 'year'
        P = d.set_index(['GID_1', tcol]).sort_index()
        mod = PanelOLS(P['log_y_lcu'], P[['log_l']], entity_effects=True,
                       time_effects=(mode != 'fe'))
        region = mod.fit(cov_type='clustered', cluster_entity=True)
        country = mod.fit(cov_type='clustered',
                          clusters=pd.DataFrame({'c': pd.factorize(P['iso3'])[0]}, index=P.index))
        G = int(d['iso3'].nunique())
        psi, se_c = float(country.params['log_l']), float(country.std_errors['log_l'])
        out[key] = {'psi': psi, 'se_region': float(region.std_errors['log_l']),
                    'se_country': se_c,
                    'p_country_t_G_minus_1': float(2 * (1 - stats.t.cdf(abs(psi / se_c), G - 1)))}
    return out


def main():
    rng = np.random.default_rng(SEED)
    dose = pd.read_csv(panel_path(BASE)).dropna(subset=['log_l', 'log_y_lcu'])
    g = growth_panel(dose, 'GID_1', 'iso3', 'log_y_lcu', 'log_l')
    regions = g.groupby('iso3')['GID_1'].nunique()
    single = sorted(regions[regions == 1].index)

    out = {'panel': {'n_changes': int(len(g)), 'n_regions': int(g['GID_1'].nunique()),
                     'n_countries': int(g['iso3'].nunique()),
                     'single_region_countries': single,
                     'single_region_changes': int(g['iso3'].isin(single).sum()),
                     'effective_countries': int(g['iso3'].nunique() - len(single)),
                     'effective_regions': int(g.loc[~g['iso3'].isin(single), 'GID_1'].nunique())}}
    covered = g.copy()
    g = g[~g['iso3'].isin(single)].copy()   # identifying countries only
    g['w'] = g['iso3'].map(1.0 / g.groupby('iso3').size())
    out['panel']['n_countries_covered'] = int(covered['iso3'].nunique())
    out['leverage'] = leverage(g, 'iso3')
    out['rank_correlation'] = rank_correlation(g, rng)
    for label, weighted in [('region_weighted', False), ('equal_country_weighted', True)]:
        out[label] = {'region_cluster_se': float(
                          sm.OLS(g['dy_d'], g[['dx_d']]).fit(
                              cov_type='cluster',
                              cov_kwds={'groups': pd.factorize(g['GID_1'])[0]}).bse['dx_d'])
                      if not weighted else float(
                          sm.WLS(g['dy_d'], g[['dx_d']], weights=g['w']).fit(
                              cov_type='cluster',
                              cov_kwds={'groups': pd.factorize(g['GID_1'])[0]}).bse['dx_d']),
                      'country_cluster': clustered(g, 'iso3', weighted),
                      'jackknife_cv3': jackknife(g, 'iso3', weighted),
                      'wild_cluster': wild_cluster(g, 'iso3', weighted, rng),
                      'wild_cluster_equivalence': wild_tost(g, 'iso3', weighted, rng)}

    calendar = g[~g['iso3'].isin(NONCALENDAR)]
    out['excluding_noncalendar_accounts'] = {
        'excluded': NONCALENDAR,
        'changes_excluded': int(g['iso3'].isin(NONCALENDAR).sum()),
        **clustered(calendar, 'iso3')}

    # Drop annual changes ending in a DOSE structural-change year, then demean again within country-year.
    raw = dose.sort_values(['GID_1', 'year']).copy()
    raw['dy'] = raw.groupby('GID_1')['log_y_lcu'].diff(); raw['dx'] = raw.groupby('GID_1')['log_l'].diff()
    raw = raw[raw.groupby('GID_1')['year'].diff().eq(1)].dropna(subset=['dy', 'dx'])
    kept = raw[raw['StructChange'].fillna(0).eq(0)].copy()
    for c in ['dy', 'dx']:
        kept[c + '_d'] = kept[c] - kept.groupby(['iso3', 'year'])[c].transform('mean')
    kept = kept[kept.groupby('iso3')['GID_1'].transform('nunique') > 1]
    out['excluding_dose_structural_changes'] = {
        'changes_dropped': int(raw['StructChange'].fillna(0).ne(0).sum()),
        'by_code': {str(int(k)): int(v) for k, v in raw.loc[raw['StructChange'].fillna(0).ne(0), 'StructChange'].value_counts().items()},
        **clustered(kept, 'iso3')}

    out['level_rungs'] = level_rungs(dose)

    eu = pd.read_csv(f'{BASE}/nuts2_panel.csv')
    eu = eu[eu['gdp'] > 0]
    ge = growth_panel(eu, 'unit', 'country', 'log_y', 'log_l')
    out['eurostat_nuts2_masked'] = {**clustered(ge, 'country'),
                                    'wild_cluster': wild_cluster(ge, 'country', False, rng)}

    cov = covered.copy()
    out['region_weighted_all_covered_countries'] = {**clustered(cov, 'iso3')}

    with open(BASE / out_name('results_p4_inference.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
