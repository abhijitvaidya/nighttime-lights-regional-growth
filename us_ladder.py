"""
US county -> state -> country aggregation ladder, using DIRECTLY-MEASURED BEA GDP.
The US county panel stores radiance MEANS (not additive); we form total luminosity =
mean_radiance * county_land_area (Census 2023 Gazetteer ALAND), which is proportional to the
radiance sum and therefore additive across counties. The resulting ladder tests whether the
scale gradient appears with directly measured local GDP.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from aggregation_utils import aggregation_ladder, balanced_levels, growth_decomp
BASE = Path(__file__).resolve().parent

# county land area (ALAND, m^2) by integer FIPS
gaz_path = BASE / 'global_hsw' / 'data' / 'us' / '2023_Gaz_counties_national.txt'
if not gaz_path.exists():
    raise SystemExit(
        'Missing 2023_Gaz_counties_national.txt. Download the 2023 county '
        'Gazetteer from the US Census Bureau and place it in '
        'global_hsw/data/us/. See DATA_SOURCES.md.'
    )
gaz = pd.read_csv(gaz_path, sep='\t')
gaz.columns = [c.strip() for c in gaz.columns]
gaz['unit'] = gaz['GEOID'].astype(int)
area = gaz.set_index('unit')['ALAND'].to_dict()

cp = pd.read_csv(f'{BASE}/global_hsw/data/us/us_county_panel.csv')
cp['aland'] = cp['unit'].map(area)
cp = cp.dropna(subset=['aland'])
cp['totlum'] = cp['medmask_mean'] * cp['aland']      # proportional to radiance sum (additive)
cp['state_fips'] = (cp['unit'] // 1000).astype(int)   # county FIPS -> state
cp = cp[(cp['gdp'] > 0) & (cp['totlum'] > 0)]

# balanced county rectangle
Yl, Ll, n, t = balanced_levels(cp, 'unit', 'year', 'gdp', 'totlum', min_T=6)
print(f'US balanced county panel: N={n} counties, T={t} years')

out = {'N_counties': n, 'T': t}

# (i) random-partition smooth ladder
Glist = [n, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]
ladder = aggregation_ladder(Yl, Ll, Glist, R=20)
out['random_ladder'] = ladder
print(f"\n{'G':>6} {'no_yearFE':>10} {'yearFE':>9} {'common':>8} {'commonShare':>12}")
for r in ladder:
    yf = r['yearfe'] if not (isinstance(r['yearfe'], float) and np.isnan(r['yearfe'])) else float('nan')
    print(f"{r['G']:>6} {r['no_yearfe']:>10.3f} {yf:>9.3f} {r['common']:>8.3f} {r['common_share']:>12.3f}")

# (ii) NATURAL nesting: counties -> actual states -> country
def nat_levels(df, groupcol):
    g = (df.groupby([groupcol, 'year']).agg(gdp=('gdp', 'sum'), totlum=('totlum', 'sum')).reset_index())
    Y, L, nn, tt = balanced_levels(g, groupcol, 'year', 'gdp', 'totlum', min_T=6)
    return Y, L, nn, tt, g

Ys, Ls, ns, ts, _ = nat_levels(cp, 'state_fips')
ds = growth_decomp(Ys, Ls)
# country = sum of the balanced counties each year (fixed composition)
dn = growth_decomp(Yl.sum(axis=1, keepdims=True), Ll.sum(axis=1, keepdims=True))
out['natural'] = {
    'county': {'N': n, **growth_decomp(Yl, Ll)},
    'state':  {'N': ns, **ds},
    'country': {'N': 1, 'common': dn['no_yearfe']},
}
print('\nNATURAL nesting (directly-measured BEA GDP):')
print(f"  county  (N={n}):  no_yearFE={out['natural']['county']['no_yearfe']:.3f}  "
      f"yearFE={out['natural']['county']['yearfe']:.3f}  commonShare={out['natural']['county']['common_share']:.3f}")
print(f"  state   (N={ns}):  no_yearFE={ds['no_yearfe']:.3f}  yearFE={ds['yearfe']:.3f}  "
      f"commonShare={ds['common_share']:.3f}")
print(f"  country (N=1):   national time-series elasticity = {dn['common']:.3f}")

with open(f'{BASE}/output/us_ladder_results.json', 'w') as f:
    json.dump(out, f, indent=2)
print('\nwritten: output/us_ladder_results.json')
