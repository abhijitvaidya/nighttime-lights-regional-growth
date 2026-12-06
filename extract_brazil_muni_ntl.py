"""Municipal (GAUL level-2) annual VNL extraction for Brazil's aggregation ladder.

Same estimator as us_ladder.py: reduceRegions MEAN of median_masked and average bands
(mean radiance is scale-robust), plus each municipality's geometry area (m^2). Total
luminosity = mean_radiance * area is proportional to the additive radiance sum, so it
aggregates cleanly up the municipality -> state -> country ladder.

Tiled by state (ADM1_CODE, <=853 municipalities each) with a SIGALRM watchdog and
per-state checkpointing; coarse scale for the giant Amazon states.

Output: global_hsw/data/brazil/brazil_muni_ntl.csv
  (adm1_code, adm1_name, adm2_code, adm2_name, area_m2, year, medmask_mean, avg_mean)
"""
import os as _os_root
_ROOT = _os_root.path.dirname(_os_root.path.abspath(__file__))
import os, re, signal, socket, time
import ee
import pandas as pd

BASE = f"{_ROOT}/global_hsw/data/brazil"
OUT = f'{BASE}/brazil_muni_ntl.csv'
YEARS = list(range(2013, 2024))          # 2013-2023
BRA = 37                                  # GAUL ADM0_CODE for Brazil
# coarse scale (m) for giant-geometry Amazon states; default 500 elsewhere
COARSE = {'Amazonas': 2000, 'ParÃ¡': 2000, 'Para': 2000, 'Pará': 2000,
          'Mato Grosso': 1500, 'Amazonas ': 2000}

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
LEVEL2 = ee.FeatureCollection('FAO/GAUL/2015/level2').filter(ee.Filter.eq('ADM0_CODE', BRA))


def parse(props):
    series = {}
    for k, v in props.items():
        m = re.match(r'(mm|av)_(\d{4})$', k)
        if m:
            series.setdefault(int(m.group(2)), {})[m.group(1)] = v
    rows = []
    for y, dd in sorted(series.items()):
        rows.append({'adm1_code': props.get('ADM1_CODE'), 'adm1_name': props.get('ADM1_NAME'),
                     'adm2_code': props.get('ADM2_CODE'), 'adm2_name': props.get('ADM2_NAME'),
                     'area_m2': props.get('area_m2'), 'year': y,
                     'medmask_mean': dd.get('mm'), 'avg_mean': dd.get('av')})
    return rows


def run():
    # distinct state codes
    states = LEVEL2.aggregate_array('ADM1_CODE').distinct().getInfo()
    states = sorted(set(states))
    done_states = set()
    rows = []
    if os.path.exists(OUT):
        prev = pd.read_csv(OUT)
        rows = prev.to_dict('records')
        done_states = set(prev['adm1_code'].unique())
    todo = [s for s in states if s not in done_states]
    print(f'{len(states)} states, {len(todo)} to do', flush=True)
    t0 = time.time()
    for i, sc in enumerate(todo):
        sub = LEVEL2.filter(ee.Filter.eq('ADM1_CODE', sc))
        sub = sub.map(lambda f: f.set('area_m2', f.geometry().area(maxError=100)))
        got = None
        for attempt in range(3):
            try:
                signal.alarm(200 * (attempt + 1))
                got = stack.reduceRegions(collection=sub, reducer=ee.Reducer.mean(),
                                          scale=500, crs='EPSG:4326', tileScale=8).getInfo()
                signal.alarm(0)
                break
            except Exception as e:
                signal.alarm(0)
                if attempt == 2:
                    # retry once coarse for giant states
                    try:
                        signal.alarm(300)
                        got = stack.reduceRegions(collection=sub, reducer=ee.Reducer.mean(),
                                                  scale=2000, crs='EPSG:4326', tileScale=8).getInfo()
                        signal.alarm(0)
                    except Exception as e2:
                        signal.alarm(0)
                        print(f'  state {sc} FAIL {type(e2).__name__}: {str(e2)[:70]}', flush=True)
                else:
                    time.sleep(8)
        if got is None:
            continue
        nr = 0
        aname = None
        for ft in got['features']:
            r = parse(ft['properties'])
            rows.extend(r); nr += 1
            aname = ft['properties'].get('ADM1_NAME')
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(f'  [{i+1}/{len(todo)}] state {sc} ({aname}): {nr} municipalities '
              f'[{time.time()-t0:.0f}s]', flush=True)
    df = pd.DataFrame(rows)
    print(f'DONE: {len(df)} rows / {df.adm2_code.nunique()} municipalities -> {OUT}', flush=True)


if __name__ == '__main__':
    run()
