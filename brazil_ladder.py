"""Brazil municipality -> state -> country aggregation ladder.

The analysis uses directly measured, deflated IBGE municipal GDP. It tests
whether the scale gradient appears where local GDP is measured bottom-up.

Estimator matches us_ladder.py: total luminosity = mean_radiance * municipality area
(proportional to the additive radiance sum). GAUL level-2 lights are name-matched to IBGE
municipal GDP on (state UF, accent-stripped municipality name); the match rate is reported.

Output: output/brazil_ladder_results.json
"""
import json, re, unicodedata
from pathlib import Path
import numpy as np, pandas as pd
from aggregation_utils import aggregation_ladder, balanced_levels, growth_decomp
BASE = Path(__file__).resolve().parent
BR = f'{BASE}/global_hsw/data/brazil'


def norm(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode('ascii')
    return re.sub(r'[^a-z0-9]', '', s.lower())


# GAUL ADM1_NAME (accent-stripped) -> UF
ADM1_UF = {norm(k): v for k, v in {
    'Acre':'AC','Alagoas':'AL','Amapa':'AP','Amazonas':'AM','Bahia':'BA','Ceara':'CE',
    'Distrito Federal':'DF','Espirito Santo':'ES','Goias':'GO','Maranhao':'MA',
    'Mato Grosso':'MT','Mato Grosso do Sul':'MS','Minas Gerais':'MG','Para':'PA',
    'Paraiba':'PB','Parana':'PR','Pernambuco':'PE','Piaui':'PI','Rio de Janeiro':'RJ',
    'Rio Grande do Norte':'RN','Rio Grande do Sul':'RS','Rondonia':'RO','Roraima':'RR',
    'Santa Catarina':'SC','Sao Paulo':'SP','Sergipe':'SE','Tocantins':'TO'}.items()}

# ---- lights: GAUL level-2 -> total luminosity per (uf, muni name) ----
ntl = pd.read_csv(f'{BR}/brazil_muni_ntl.csv')
ntl = ntl.dropna(subset=['medmask_mean', 'area_m2'])
ntl['uf'] = ntl['adm1_name'].map(lambda x: ADM1_UF.get(norm(x)))
ntl['key'] = ntl['adm2_name'].map(norm)
ntl['totlum_mm'] = ntl['medmask_mean'] * ntl['area_m2']
ntl['totlum_av'] = ntl['avg_mean'].fillna(0) * ntl['area_m2']
unmapped_states = sorted(ntl[ntl['uf'].isna()]['adm1_name'].unique())
ntl = ntl.dropna(subset=['uf'])
# GAUL may split a municipality into several same-name polygons: sum luminosity + area
lg = (ntl.groupby(['uf', 'key', 'year'])
        .agg(totlum_mm=('totlum_mm', 'sum'), totlum_av=('totlum_av', 'sum'),
             area_m2=('area_m2', 'sum')).reset_index())

# ---- GDP: IBGE municipal real ----
gdp = pd.read_csv(f'{BR}/brazil_pib_muni.csv')
gdp['key'] = gdp['name'].map(norm)

# ---- name crosswalk on (uf, key) ----
xw = gdp[['code7', 'uf', 'key']].drop_duplicates()
dup = xw.groupby(['uf', 'key']).size()
ambiguous = dup[dup > 1].index                       # same normalized name twice in a UF
xw = xw[~xw.set_index(['uf', 'key']).index.isin(ambiguous)]
gdp_keys = set(map(tuple, xw[['uf', 'key']].values))
ntl_keys = set(map(tuple, lg[['uf', 'key']].drop_duplicates().values))
matched = gdp_keys & ntl_keys

merged = (lg.merge(xw, on=['uf', 'key'], how='inner')
            .merge(gdp[['code7', 'year', 'pib_real']], on=['code7', 'year'], how='inner'))
merged = merged[(merged['pib_real'] > 0) & (merged['totlum_mm'] > 0)]

report = {
    'gaul_muni_units': int(lg[['uf', 'key']].drop_duplicates().shape[0]),
    'ibge_muni_units': int(gdp.code7.nunique()),
    'ambiguous_names_dropped': int(len(ambiguous)),
    'unmapped_gaul_states': unmapped_states,
    'matched_units': int(len(matched)),
    'match_rate_vs_ibge': round(len(matched) / gdp.code7.nunique(), 4),
}
print('CROSSWALK:', json.dumps(report, indent=2))

# ---- balanced municipality rectangle ----
Yl, Ll, n, t = balanced_levels(merged, 'code7', 'year', 'pib_real', 'totlum_mm', min_T=6)
print(f'\nBrazil balanced municipality panel: N={n} municipalities, T={t} years')
out = {'crosswalk': report, 'N_muni': n, 'T': t}

# (i) random-partition ladder
Glist = [n, 4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]
ladder = aggregation_ladder(Yl, Ll, Glist, R=20)
out['random_ladder'] = ladder
print(f"\n{'G':>6} {'no_yearFE':>10} {'yearFE':>9} {'common':>8} {'commonShare':>12}")
for r in ladder:
    yf = r['yearfe'] if not (isinstance(r['yearfe'], float) and np.isnan(r['yearfe'])) else float('nan')
    print(f"{r['G']:>6} {r['no_yearfe']:>10.3f} {yf:>9.3f} {r['common']:>8.3f} {r['common_share']:>12.3f}")

# (ii) NATURAL nesting: municipalities -> actual states (UF) -> country
def nat_levels(df, groupcol):
    g = (df.groupby([groupcol, 'year']).agg(pib_real=('pib_real', 'sum'),
                                            totlum_mm=('totlum_mm', 'sum')).reset_index())
    Y, L, nn, tt = balanced_levels(g, groupcol, 'year', 'pib_real', 'totlum_mm', min_T=6)
    return Y, L, nn, tt

# state totals from the SAME balanced municipalities (fixed composition)
d = merged[['code7', 'uf', 'year', 'pib_real', 'totlum_mm']].dropna()
d = d[(d['pib_real'] > 0) & (d['totlum_mm'] > 0)]
# keep only municipalities present in all sampled years
cnt = d.groupby('code7')['year'].nunique()
full = cnt[cnt == d['year'].nunique()].index
db = d[d['code7'].isin(full)]

Ys, Ls, ns, ts = nat_levels(db, 'uf')
ds = growth_decomp(Ys, Ls)
dn = growth_decomp(Yl.sum(axis=1, keepdims=True), Ll.sum(axis=1, keepdims=True))
out['natural'] = {
    'municipality': {'N': n, **growth_decomp(Yl, Ll)},
    'state': {'N': ns, **ds},
    'country': {'N': 1, 'common': dn['no_yearfe']},
}
print('\nNATURAL nesting (directly-measured IBGE GDP):')
print(f"  municipality (N={n}): no_yearFE={out['natural']['municipality']['no_yearfe']:.3f}  "
      f"yearFE={out['natural']['municipality']['yearfe']:.3f}  "
      f"commonShare={out['natural']['municipality']['common_share']:.3f}")
print(f"  state (N={ns}): no_yearFE={ds['no_yearfe']:.3f}  yearFE={ds['yearfe']:.3f}  "
      f"commonShare={ds['common_share']:.3f}")
print(f"  country (N=1): national time-series elasticity = {dn['common']:.3f}")

with open(f'{BASE}/output/brazil_ladder_results.json', 'w') as f:
    json.dump(out, f, indent=2)
print('\nwritten: output/brazil_ladder_results.json')
