"""NUTS3 -> NUTS1 -> country aggregation ladders for Germany, Italy and France on
directly-measured Eurostat regional GDP (deflated). Germany (400 Kreise) is the
detailed fourth ladder; Italy and France are the robustness cluster. Same estimator
as us_ladder / brazil_ladder: total luminosity = mean radiance * polygon area.
Lights join to GDP by exact NUTS code (no name-matching).

Output: output/eu_ladder_results.json  {DE:{...}, IT:{...}, FR:{...}}
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from aggregation_utils import aggregation_ladder, balanced_levels, growth_decomp
BASE = Path(__file__).resolve().parent
EU = f'{BASE}/global_hsw/data/eurostat'

gdp = pd.read_csv(f'{EU}/eu_nuts3_gdp.csv')
ntl = pd.read_csv(f'{EU}/eu_nuts3_ntl.csv').dropna(subset=['medmask_mean', 'area_m2'])
ntl['country'] = ntl['nuts_id'].str[:2]
ntl['totlum'] = ntl['medmask_mean'] * ntl['area_m2']

GLISTS = {
    'DE': [None, 256, 192, 128, 96, 64, 48, 32, 24, 16, 12, 8, 4, 2, 1],
    'IT': [None, 96, 64, 48, 32, 24, 16, 12, 8, 4, 2, 1],
    'FR': [None, 96, 64, 48, 32, 24, 16, 12, 8, 4, 2, 1],
}
NAMES = {'DE': 'Germany', 'IT': 'Italy', 'FR': 'France'}
out = {}

for c in ('DE', 'IT', 'FR'):
    gc = gdp[gdp.country == c][['nuts_id', 'year', 'gdp_real']]
    nc = ntl[ntl.country == c][['nuts_id', 'year', 'totlum']]
    m = gc.merge(nc, on=['nuts_id', 'year'], how='inner')
    m = m[(m['gdp_real'] > 0) & (m['totlum'] > 0)]
    matched = m['nuts_id'].nunique()
    n_gdp = gc['nuts_id'].nunique()

    Yl, Ll, n, t = balanced_levels(m, 'nuts_id', 'year', 'gdp_real', 'totlum', min_T=6)
    glist = [g if g is not None else n for g in GLISTS[c]]
    ladder = aggregation_ladder(Yl, Ll, glist, R=20)

    # natural nesting NUTS3 -> NUTS1 -> country on the balanced set
    m['nuts1'] = m['nuts_id'].str[:3]
    cnt = m.groupby('nuts_id')['year'].nunique()
    full = cnt[cnt == m['year'].nunique()].index
    mb = m[m['nuts_id'].isin(full)]
    def nat(df, col):
        g = df.groupby([col, 'year']).agg(gdp_real=('gdp_real', 'sum'),
                                          totlum=('totlum', 'sum')).reset_index()
        Y, L, nn, tt = balanced_levels(g, col, 'year', 'gdp_real', 'totlum', min_T=6)
        return growth_decomp(Y, L), nn
    d1, n1 = nat(mb, 'nuts1')
    dn = growth_decomp(Yl.sum(axis=1, keepdims=True), Ll.sum(axis=1, keepdims=True))

    out[c] = {
        'name': NAMES[c], 'N_nuts3': n, 'T': t,
        'matched_units': int(matched), 'n_gdp_units': int(n_gdp),
        'match_rate': round(matched / n_gdp, 4),
        'random_ladder': ladder,
        'natural': {
            'nuts3': {'N': n, **growth_decomp(Yl, Ll)},
            'nuts1': {'N': n1, **d1},
            'country': {'N': 1, 'common': dn['no_yearfe']},
        },
    }
    finest = out[c]['natural']['nuts3']['no_yearfe']
    nat_c = out[c]['natural']['country']['common']
    print(f"\n=== {NAMES[c]} (N={n} NUTS3, T={t}, match {matched}/{n_gdp}) ===")
    print(f"{'G':>6} {'no_yearFE':>10} {'yearFE':>9} {'commonShare':>12}")
    for r in ladder:
        yf = r['yearfe'] if not (isinstance(r['yearfe'], float) and np.isnan(r['yearfe'])) else float('nan')
        print(f"{r['G']:>6} {r['no_yearfe']:>10.3f} {yf:>9.3f} {r['common_share']:>12.3f}")
    print(f"natural: nuts3 {finest:.3f} / nuts1 {d1['no_yearfe']:.3f} (N={n1}) / country {nat_c:.3f}; "
          f"reliability finest/national = {finest/nat_c:.3f}")

with open(f'{BASE}/output/eu_ladder_results.json', 'w') as f:
    json.dump(out, f, indent=2)
print('\nwritten: output/eu_ladder_results.json')
