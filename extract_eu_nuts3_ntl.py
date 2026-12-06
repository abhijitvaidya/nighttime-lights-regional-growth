"""NUTS3 annual VIIRS extraction (median_masked + average + polygon area) for Germany,
Italy and France, 2013-2023, for the the multi-country sub-national analysis aggregation ladders. GISCO NUTS3 exact
geometries built client-side into ee.Features, joined to Eurostat GDP by exact NUTS
code (zero name-matching). Same estimator as us_ladder / brazil_ladder: total luminosity
= mean radiance * polygon area. Chunked reduceRegions, SIGALRM watchdog, checkpointed.

Output: global_hsw/data/eurostat/eu_nuts3_ntl.csv
  (nuts_id, year, medmask_mean, avg_mean, area_m2)
"""
import os as _os_root
_ROOT = _os_root.path.dirname(_os_root.path.abspath(__file__))
import os, re, json, signal, socket, time
import ee
import pandas as pd

BASE = f"{_ROOT}/global_hsw/data/eurostat"
GEOJSON = f'{BASE}/nuts_rg_20m_2021.geojson'
OUT = f'{BASE}/eu_nuts3_ntl.csv'
YEARS = list(range(2013, 2024))
COUNTRIES = ('DE', 'IT', 'FR')
CHUNK = 40

class TO(Exception):
    pass
signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TO()))
socket.setdefaulttimeout(420)
ee.Initialize(project=os.environ['EE_PROJECT'])

V21 = ee.ImageCollection('NOAA/VIIRS/DNB/ANNUAL_V21')
V22 = ee.ImageCollection('NOAA/VIIRS/DNB/ANNUAL_V22')
def yr_img(y):
    c = V21 if y <= 2021 else V22
    return (c.filterDate(f'{y}-01-01', f'{y}-12-31').first()
            .select(['median_masked', 'average']).rename([f'mm_{y}', f'av_{y}']))
stack = ee.Image.cat([yr_img(y) for y in YEARS])


def load_features():
    d = json.load(open(GEOJSON))
    feats = []
    for f in d['features']:
        p = f['properties']
        if p.get('LEVL_CODE') != 3:
            continue
        nid = p['NUTS_ID']
        if nid[:2] not in COUNTRIES:
            continue
        feats.append((nid, f['geometry']))
    return feats


def parse(props):
    nid = props.get('NUTS_ID')
    series = {}
    for k, v in props.items():
        m = re.match(r'(mm|av)_(\d{4})$', k)
        if m:
            series.setdefault(int(m.group(2)), {})[m.group(1)] = v
    return [{'nuts_id': nid, 'year': y, 'medmask_mean': dd.get('mm'),
             'avg_mean': dd.get('av'), 'area_m2': props.get('area_m2')}
            for y, dd in sorted(series.items())]


def run():
    feats = load_features()
    done = set(); rows = []
    if os.path.exists(OUT):
        prev = pd.read_csv(OUT); rows = prev.to_dict('records'); done = set(prev['nuts_id'].unique())
    todo = [(nid, g) for nid, g in feats if nid not in done]
    chunks = [todo[i:i + CHUNK] for i in range(0, len(todo), CHUNK)]
    print(f'NUTS3 DE/IT/FR: {len(feats)} regions, {len(todo)} to do, {len(chunks)} chunks', flush=True)
    t0 = time.time()
    for ci, ch in enumerate(chunks):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g), {'NUTS_ID': nid}) for nid, g in ch])
        fc = fc.map(lambda f: f.set('area_m2', f.geometry().area(maxError=100)))
        got = None
        for attempt in range(3):
            try:
                signal.alarm(150 * (attempt + 1))
                got = stack.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=500,
                                          crs='EPSG:4326', tileScale=4).getInfo()
                signal.alarm(0); break
            except Exception as e:
                signal.alarm(0)
                if attempt == 2:
                    print(f'  chunk {ci} FAIL {type(e).__name__}: {str(e)[:70]}', flush=True)
                else:
                    time.sleep(8)
        if got is None:
            continue
        for ft in got['features']:
            rows.extend(parse(ft['properties']))
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(f'  chunk {ci+1}/{len(chunks)} [{time.time()-t0:.0f}s]', flush=True)
    df = pd.DataFrame(rows)
    print(f'DONE: {len(df)} rows / {df.nuts_id.nunique()} NUTS3 -> {OUT}', flush=True)


if __name__ == '__main__':
    run()
