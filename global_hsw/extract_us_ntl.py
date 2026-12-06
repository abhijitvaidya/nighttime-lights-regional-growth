"""US county + state annual VNL extraction (median_masked + average), 2013-2024,
for the US county panel. TIGER/2018 boundaries (GEOID = FIPS, joins
directly to BEA). Stacked annual bands (12 yrs x 2 bands = 24) so one
reduceRegions per chunk returns all years. Counties are small (no giant-geometry
problem); chunk by 250. States: one call. SIGALRM watchdog, checkpointed.

Outputs: data/us/us_county_ntl.csv, data/us/us_state_ntl.csv
"""
import os, re, signal, socket, sys, time
import ee
import pandas as pd

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'us')
YEARS = list(range(2013, 2025))

class TO(Exception):
    pass
signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TO()))
socket.setdefaulttimeout(300)
ee.Initialize(project=os.environ['EE_PROJECT'])

V21 = ee.ImageCollection('NOAA/VIIRS/DNB/ANNUAL_V21')
V22 = ee.ImageCollection('NOAA/VIIRS/DNB/ANNUAL_V22')
def yr_img(y):
    c = V21 if y <= 2021 else V22
    return (c.filterDate(f'{y}-01-01', f'{y}-12-31').first()
            .select(['median_masked', 'average'])
            .rename([f'mm_{y}', f'av_{y}']))
stack = ee.Image.cat([yr_img(y) for y in YEARS])
reducer = ee.Reducer.mean()

def parse(props, geoid_key):
    fips = props.get(geoid_key)
    out = []
    series = {}
    for k, v in props.items():
        m = re.match(r'(mm|av)_(\d{4})$', k)
        if m:
            series.setdefault(int(m.group(2)), {})[m.group(1)] = v
    for y, d in sorted(series.items()):
        out.append({'fips': fips, 'year': y,
                    'medmask_mean': d.get('mm'), 'avg_mean': d.get('av')})
    return out

def run(fc, geoid_key, chunk, out_csv, scale, label):
    ids = sorted(fc.aggregate_array(geoid_key).getInfo())
    done = set()
    rows = []
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv, dtype={'fips': str})
        rows = prev.to_dict('records')
        done = set(prev['fips'].unique())
    todo = [i for i in ids if i not in done]
    chunks = [todo[i:i+chunk] for i in range(0, len(todo), chunk)]
    print(f'{label}: {len(ids)} units, {len(todo)} to do, {len(chunks)} chunks', flush=True)
    t0 = time.time()
    for ci, ch in enumerate(chunks):
        sub = fc.filter(ee.Filter.inList(geoid_key, ch))
        got = None
        for attempt in range(3):
            try:
                signal.alarm(120 * (attempt + 1))
                got = stack.reduceRegions(collection=sub, reducer=reducer, scale=scale,
                                          crs='EPSG:4326', tileScale=4).getInfo()
                signal.alarm(0)
                break
            except Exception as e:
                signal.alarm(0)
                if attempt == 2:
                    print(f'{label} chunk {ci} FAIL {type(e).__name__}', flush=True)
                else:
                    time.sleep(8)
        if got is None:
            continue
        for ft in got['features']:
            rows.extend(parse(ft['properties'], geoid_key))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f'{label} chunk {ci+1}/{len(chunks)}  [{time.time()-t0:.0f}s]', flush=True)
    print(f'{label} DONE: {len(rows)} rows -> {out_csv}', flush=True)

if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'both'
    states = ee.FeatureCollection('TIGER/2018/States')
    counties = ee.FeatureCollection('TIGER/2018/Counties')
    if which in ('state', 'both'):
        run(states, 'GEOID', 56, f'{BASE}/us_state_ntl.csv', 500, 'STATE')
    if which in ('county', 'both'):
        run(counties, 'GEOID', 250, f'{BASE}/us_county_ntl.csv', 500, 'COUNTY')
