"""US county analysis panel: BEA real GDP by county joined to VIIRS radiance.

BEA CAGDP9 (real GDP in chained 2017 dollars, line code 1, all industries)
is reshaped to county-years for 2014-2024 and joined by five-digit FIPS to the
county radiance extracted by extract_us_ntl.py (VNL V2 median-masked and
average bands over Census TIGER/2018 counties). Counties need at least six
years with positive GDP and masked radiance.

Inputs:  data/us/cagdp9/CAGDP9__ALL_AREAS_2001_2024.csv (BEA download, not bundled)
         data/us/us_county_ntl.csv
Output:  data/us/us_county_panel.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

US = Path(__file__).resolve().parent / 'data' / 'us'


def num(x):
    try:
        return float(str(x).replace(',', '').strip())
    except Exception:
        return np.nan


def bea_long(path, fips_transform):
    d = pd.read_csv(path, dtype=str, encoding='latin-1', on_bad_lines='skip')
    d = d[d['LineCode'] == '1'].copy()
    d['fips'] = d['GeoFIPS'].str.strip().str.strip('"').str.strip()
    d['fips'] = d['fips'].map(fips_transform)
    d = d[d['fips'].notna()]
    yrs = [c for c in d.columns if c.isdigit() and 2014 <= int(c) <= 2024]
    long = d.melt(id_vars=['fips', 'GeoName'], value_vars=yrs, var_name='year', value_name='gdp')
    long['year'] = long['year'].astype(int)
    long['gdp'] = long['gdp'].map(num)
    return long.dropna(subset=['gdp'])


def build(gdp, ntl):
    p = gdp.merge(ntl, on=['fips', 'year'], how='inner')
    p = p[(p['gdp'] > 0) & (p['medmask_mean'] > 0)].copy()
    p['log_y'] = np.log(p['gdp'])
    p['log_l'] = np.log(p['medmask_mean'])
    p['log_l_av'] = np.where(p['avg_mean'] > 0, np.log(p['avg_mean']), np.nan)
    ny = p.groupby('fips')['year'].nunique()
    p = p[p['fips'].isin(ny[ny >= 6].index)]
    return p.rename(columns={'fips': 'unit'})


if __name__ == '__main__':
    # county GeoFIPS: five digits not ending in 000 (state and national rows end in 000)
    county_gdp = bea_long(US / 'cagdp9' / 'CAGDP9__ALL_AREAS_2001_2024.csv',
                          lambda f: f if len(f) == 5 and f[2:] != '000' else None)
    county_ntl = pd.read_csv(US / 'us_county_ntl.csv', dtype={'fips': str})
    county_ntl['fips'] = county_ntl['fips'].str.zfill(5)
    cp = build(county_gdp, county_ntl)
    cp.to_csv(US / 'us_county_panel.csv', index=False)
    print(f'written: data/us/us_county_panel.csv ({cp.unit.nunique()} counties, {len(cp)} rows)')
