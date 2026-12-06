"""Build the DOSE sub-national GDP panel for the multi-country Henderson study.

DOSE V2.14 (May 2026): 83 countries, GADM admin-1 (GID_1), 1953-2019. We use CONSTANT-PRICE
total real GRP = pop * grp_pc_lcu_2015 (constant 2015 local currency -> removes
FX noise for within-region growth) and also keep a constant-2015-USD total for
cross-country pooling. Filter to 2013-2020 (the overlap with annual VIIRS VNL,
whose first full year is 2013), require >=4 years per region. Real output in this
DOSE vintage ends in 2019 for the matched regions.

Emits a normalized admin-1 name (`name_norm`) and ISO3 (`iso3`) so the NTL
extraction (GAUL level1) can be matched on country+name.

Outputs: data/dose/dose_panel.csv  (region-year, with log totals + match keys)
         data/dose/dose_regions.csv (unique iso3 x region for the GEE matcher)
"""
import os as _os_root
_ROOT = _os_root.path.dirname(_os_root.path.dirname(_os_root.path.abspath(__file__)))
import re
import unicodedata
import numpy as np
import pandas as pd

BASE = f"{_ROOT}/global_hsw/data/dose"

def norm(s):
    """Aggressive name normalizer: strip accents, lowercase, drop admin words
    and non-alnum, so GAUL and DOSE admin-1 names line up."""
    if not isinstance(s, str):
        return ''
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    s = s.lower()
    # drop common admin-type words that one source includes and the other omits
    for w in ['province', 'prov', 'region', 'regiao', 'regione', 'departamento',
              'department', 'district', 'state', 'territory', 'governorate',
              'prefecture', 'oblast', 'voivodeship', 'county', 'canton',
              'metropolitan', 'autonomous', 'municipality', 'city of', 'the']:
        s = re.sub(r'\b' + w + r'\b', '', s)
    s = re.sub(r'[^a-z0-9]', '', s)
    return s

d = pd.read_csv(f'{BASE}/DOSE_V2.14.csv', low_memory=False)

# constant-price real totals
d['grp_real_lcu'] = d['pop'] * d['grp_pc_lcu_2015']      # constant 2015 local
d['grp_real_usd'] = d['pop'] * d['grp_pc_usd_2015']      # constant 2015 USD

panel = d[(d['year'] >= 2013) & (d['year'] <= 2020)].copy()
panel = panel[(panel['grp_real_lcu'] > 0) & panel['grp_real_lcu'].notna()]

# require >= 4 usable years per region
n = panel.groupby('GID_1')['year'].nunique()
keep = n[n >= 4].index
panel = panel[panel['GID_1'].isin(keep)].copy()

panel['iso3'] = panel['GID_0']
panel['name_norm'] = panel['region'].map(norm)
panel['log_y_lcu'] = np.log(panel['grp_real_lcu'])
panel['log_y_usd'] = np.log(panel['grp_real_usd'])

# StructChange (DOSE V2 Table 3; V2.14 also flags rebasings with 1): 1 = new data source, 2 = administrative boundary change, 3 = series joined to an earlier DOSE version
out = panel[['iso3', 'GID_1', 'region', 'name_norm', 'year',
             'grp_real_lcu', 'grp_real_usd', 'log_y_lcu', 'log_y_usd', 'pop', 'StructChange']]
out.to_csv(f'{BASE}/dose_panel.csv', index=False)

regions = panel[['iso3', 'GID_1', 'region', 'name_norm']].drop_duplicates('GID_1')
regions.to_csv(f'{BASE}/dose_regions.csv', index=False)

print(f'DOSE panel: {len(out)} region-years | {out.GID_1.nunique()} regions | '
      f'{out.iso3.nunique()} countries | years {out.year.min()}-{out.year.max()}')
print(f'regions/country (top):')
print(regions.groupby('iso3').size().sort_values(ascending=False).head(12).to_string())
print(f'\ncountries: {sorted(regions.iso3.unique())}')
