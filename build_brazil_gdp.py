"""Brazil municipal GDP panel from IBGE SIDRA (table 5938, PIB municipal, current prices)
deflated to real R$ by the national GDP deflator (World Bank NY.GDP.DEFL.ZS, base 2015).

IBGE publishes municipal GDP only in current prices; sub-national deflators do not exist,
so the standard regional-accounts practice is to deflate every municipality by the single
national implicit deflator. A common national factor leaves cross-municipality (year-FE)
variation untouched and only removes common inflation from the no-year-FE / national rungs.

Key: IBGE 7-digit municipality code (D1C); first two digits = UF (state) code.
Output: global_hsw/data/brazil/brazil_pib_muni.csv  (code7, uf, name, year, pib_nom, pib_real)
"""
import os as _os_root
_ROOT = _os_root.path.dirname(_os_root.path.abspath(__file__))
import json, time, urllib.request
import pandas as pd

BASE = f"{_ROOT}/global_hsw/data/brazil"
YEARS = list(range(2013, 2024))          # 2013-2023, aligns with VIIRS annual V21/V22
UF = {11:'RO',12:'AC',13:'AM',14:'RR',15:'PA',16:'AP',17:'TO',21:'MA',22:'PI',23:'CE',
      24:'RN',25:'PB',26:'PE',27:'AL',28:'SE',29:'BA',31:'MG',32:'ES',33:'RJ',35:'SP',
      41:'PR',42:'SC',43:'RS',50:'MS',51:'MT',52:'GO',53:'DF'}


def fetch(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.loads(r.read().decode('utf-8'))
        except Exception as e:
            print(f'   retry {k+1}: {type(e).__name__} {str(e)[:60]}', flush=True)
            time.sleep(6)
    raise RuntimeError(f'failed: {url}')


# ---- IBGE municipal GDP, one call per year (5.5k municipalities each) ----
rows = []
for y in YEARS:
    url = f'https://apisidra.ibge.gov.br/values/t/5938/n6/all/v/37/p/{y}'
    d = fetch(url)
    for rec in d[1:]:                      # rec[0] is the header dict
        v = rec['V']
        if v in (None, '...', '-', '..'):
            continue
        code = int(rec['D1C'])
        rows.append({'code7': code, 'uf': UF.get(code // 100000, '??'),
                     'name': rec['D1N'].rsplit(' - ', 1)[0],
                     'year': y, 'pib_nom': float(v)})     # Mil Reais (current)
    print(f'  {y}: {sum(1 for r in rows if r["year"]==y)} municipalities', flush=True)

g = pd.DataFrame(rows)

# ---- national GDP deflator (World Bank), base = 2015 = 100 ----
wb = fetch('https://api.worldbank.org/v2/country/BRA/indicator/'
           'NY.GDP.DEFL.ZS?format=json&date=2010:2024&per_page=100')
defl = {int(r['date']): float(r['value']) for r in wb[1] if r['value'] is not None}
base = defl[2015]
defl_idx = {y: defl[y] / base for y in defl}                # 2015 = 1.0
g['defl'] = g['year'].map(defl_idx)
g['pib_real'] = g['pib_nom'] / g['defl']                    # real R$ (2015 prices)

g = g.dropna(subset=['pib_real'])
g.to_csv(f'{BASE}/brazil_pib_muni.csv', index=False)
print(f'\nwritten {len(g)} rows, {g.code7.nunique()} municipalities, '
      f'years {g.year.min()}-{g.year.max()} -> {BASE}/brazil_pib_muni.csv')
print('deflator index (2015=1):', {y: round(defl_idx[y], 3) for y in YEARS})
