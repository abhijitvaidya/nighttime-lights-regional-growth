"""NUTS3 regional GDP for Germany, Italy and France from Eurostat (nama_10r_3gdp,
current prices MIO_EUR), deflated to real 2015 EUR by each country's national GDP
deflator (World Bank NY.GDP.DEFL.ZS). Directly-measured regional-accounts GDP; the
extra ladder countries (US, Brazil, then DE/IT/FR) for the multi-country sub-national analysis.

Eurostat regional accounts publish current-price GDP; there is no constant-price NUTS3
volume series, so (as for Brazil) each country is deflated by its single national
deflator, which leaves cross-region (year-FE) variation untouched.

Output: global_hsw/data/eurostat/eu_nuts3_gdp.csv (nuts_id, country, year, gdp_nom, gdp_real)
"""
import os as _os_root
_ROOT = _os_root.path.dirname(_os_root.path.abspath(__file__))
import json, time, urllib.request
import pandas as pd

BASE = f"{_ROOT}/global_hsw/data/eurostat"
YEARS = list(range(2013, 2024))
COUNTRIES = ('DE', 'IT', 'FR')
WB = {'DE': 'DEU', 'IT': 'ITA', 'FR': 'FRA'}


def fetch(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.loads(r.read().decode('utf-8'))
        except Exception as e:
            print(f'   retry {k+1}: {type(e).__name__} {str(e)[:60]}', flush=True)
            time.sleep(6)
    raise RuntimeError(f'failed: {url}')


def parse_jsonstat(d):
    """Return {(geo, year): value} from a Eurostat JSON-stat response."""
    ids = d['id']; sizes = d['size']
    idx = {dim: d['dimension'][dim]['category']['index'] for dim in ids}
    inv = {dim: {v: k for k, v in idx[dim].items()} for dim in ids}
    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]
    gpos, tpos = ids.index('geo'), ids.index('time')
    out = {}
    for lin, val in d['value'].items():
        lin = int(lin); rem = lin; coord = []
        for i in range(len(sizes)):
            coord.append(rem // strides[i]); rem %= strides[i]
        geo = inv['geo'][coord[gpos]]; yr = inv['time'][coord[tpos]]
        out[(geo, yr)] = val
    return out


# ---- Eurostat NUTS3 GDP, one call per year (all geos) ----
rows = []
for y in YEARS:
    url = ('https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/'
           f'nama_10r_3gdp?format=JSON&unit=MIO_EUR&time={y}')
    d = fetch(url)
    vals = parse_jsonstat(d)
    n = 0
    for (geo, yr), v in vals.items():
        if v is None or len(geo) != 5 or geo[:2] not in COUNTRIES:
            continue                      # keep only 5-char NUTS3 codes for our countries
        rows.append({'nuts_id': geo, 'country': geo[:2], 'year': int(yr), 'gdp_nom': float(v)})
        n += 1
    print(f'  {y}: {n} NUTS3 GDP values', flush=True)

g = pd.DataFrame(rows)

# ---- national GDP deflators (World Bank), base 2015 = 1 ----
defl_idx = {}
for c, iso in WB.items():
    wb = fetch(f'https://api.worldbank.org/v2/country/{iso}/indicator/'
               'NY.GDP.DEFL.ZS?format=json&date=2010:2024&per_page=100')
    dd = {int(r['date']): float(r['value']) for r in wb[1] if r['value'] is not None}
    base = dd[2015]
    defl_idx[c] = {y: dd[y] / base for y in dd}

g['defl'] = g.apply(lambda r: defl_idx[r['country']].get(r['year']), axis=1)
g['gdp_real'] = g['gdp_nom'] / g['defl']
g = g.dropna(subset=['gdp_real'])
g.to_csv(f'{BASE}/eu_nuts3_gdp.csv', index=False)
for c in COUNTRIES:
    sub = g[g.country == c]
    print(f'{c}: {sub.nuts_id.nunique()} NUTS3, {sub.year.min()}-{sub.year.max()}, '
          f'{len(sub)} rows')
print(f'written -> {BASE}/eu_nuts3_gdp.csv')
