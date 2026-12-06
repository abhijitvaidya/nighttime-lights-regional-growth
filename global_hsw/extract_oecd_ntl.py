"""GAUL level-1 annual VIIRS (median_masked + average) for Japan, Canada, Korea,
2014-2023, for the OECD freshness layer. Same stacked/area-tiered pattern.
Output: data/oecd/oecd_ntl.csv (iso3, adm1_name, year, medmask_mean, avg_mean)
"""
import os as _os_root
_ROOT = _os_root.path.dirname(_os_root.path.dirname(_os_root.path.abspath(__file__)))
import os, re, signal, socket, time
import ee, pandas as pd

BASE = f"{_ROOT}/global_hsw/data/oecd"
os.makedirs(BASE, exist_ok=True)
OUT = f'{BASE}/oecd_ntl.csv'
YEARS = list(range(2014, 2024))
ISO2GAUL = {'JPN': 126, 'CAN': 46, 'KOR': 202}
COARSE = {'CAN': 12000}

class TO(Exception): pass
signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TO()))
socket.setdefaulttimeout(420)
ee.Initialize(project=os.environ['EE_PROJECT'])
V21 = ee.ImageCollection('NOAA/VIIRS/DNB/ANNUAL_V21'); V22 = ee.ImageCollection('NOAA/VIIRS/DNB/ANNUAL_V22')
def yr_img(y):
    c = V21 if y <= 2021 else V22
    return c.filterDate(f'{y}-01-01', f'{y}-12-31').first().select(['median_masked','average']).rename([f'mm_{y}',f'av_{y}'])
stack = ee.Image.cat([yr_img(y) for y in YEARS]); reducer = ee.Reducer.mean()
LEVEL1 = ee.FeatureCollection('FAO/GAUL/2015/level1')

def parse(props, iso):
    series={}
    for k,v in props.items():
        m=re.match(r'(mm|av)_(\d{4})$',k)
        if m: series.setdefault(int(m.group(2)),{})[m.group(1)]=v
    return [{'iso3':iso,'adm1_name':props.get('ADM1_NAME'),'year':y,
             'medmask_mean':d.get('mm'),'avg_mean':d.get('av')} for y,d in sorted(series.items())]

rows=[]; done=set()
if os.path.exists(OUT):
    prev=pd.read_csv(OUT); rows=prev.to_dict('records'); done=set(prev['iso3'].unique())
for iso in [i for i in ISO2GAUL if i not in done]:
    scale=COARSE.get(iso,500); sub=LEVEL1.filter(ee.Filter.eq('ADM0_CODE',ISO2GAUL[iso])); got=None
    for a in range(3):
        try:
            signal.alarm(180*(a+1)); ts=16 if scale>=5000 else 4
            got=stack.reduceRegions(collection=sub,reducer=reducer,scale=scale,crs='EPSG:4326',tileScale=ts).getInfo()
            signal.alarm(0); break
        except Exception as e:
            signal.alarm(0)
            if a==2: print(f'{iso} FAIL {e}',flush=True)
            else: time.sleep(8)
    if got is None: continue
    for ft in got['features']: rows.extend(parse(ft['properties'],iso))
    pd.DataFrame(rows).to_csv(OUT,index=False)
    print(f'{iso}: {len(got["features"])} adm1',flush=True)
print(f'DONE {len(rows)} rows -> {OUT}',flush=True)
