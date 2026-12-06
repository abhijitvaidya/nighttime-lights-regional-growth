"""Contiguous-aggregation variant of the US county ladder (Section 7.1).

The random-partition ladder shuffles counties into groups regardless of
geography. A natural question is whether geographically CONTIGUOUS groupings
(which preserve correlated regional shocks) climb the same way. Here groups
are grown by BFS on the county adjacency graph from random seeds.

Inputs: global_hsw/data/us/us_county_panel.csv, Census 2023 Gazetteer (ALAND,
downloaded if absent), Census county adjacency file (downloaded if absent).
Method mirrors us_ladder.py: totlum = medmask_mean * ALAND (additive), balanced
county rectangle, aggregate to G contiguous groups (25 reps), estimate
no-year-FE growth elasticity, year-FE variant, and the common-variance share.

Output: output/contiguous_ladder_results.json
"""
import json
import warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
BASE = Path(__file__).resolve().parent
rng=np.random.default_rng(11)

GAZ = BASE / 'global_hsw' / 'data' / 'us' / '2023_Gaz_counties_national.txt'
ADJ = BASE / 'global_hsw' / 'data' / 'us' / 'county_adjacency2023.txt'
for path in [GAZ, ADJ]:
    if not path.exists():
        raise SystemExit(f'Missing public Census input: {path}. See DATA_SOURCES.md.')

gaz=pd.read_csv(GAZ,sep='\t');gaz.columns=[c.strip() for c in gaz.columns]
area=gaz.set_index(gaz['GEOID'].astype(int))['ALAND'].to_dict()

adj=pd.read_csv(ADJ,sep='|',header=0)
adj.columns=[c.strip() for c in adj.columns]
c1=[c for c in adj.columns if 'GEOID' in c.upper()]
a,b=c1[0],c1[1]
edges={}
for x,y in zip(adj[a].astype(int),adj[b].astype(int)):
    if x!=y:
        edges.setdefault(x,set()).add(y);edges.setdefault(y,set()).add(x)
print(f'adjacency: {len(edges)} counties with neighbours',flush=True)

cp=pd.read_csv(f'{BASE}/global_hsw/data/us/us_county_panel.csv')
cp['aland']=cp['unit'].map(area);cp=cp.dropna(subset=['aland'])
cp['totlum']=cp['medmask_mean']*cp['aland']
cp=cp[(cp['gdp']>0)&(cp['totlum']>0)]
# balanced rectangle (>=6 years per county, common years)
cnt=cp.groupby('unit')['year'].nunique()
keep=cnt[cnt==cnt.max()].index
cpb=cp[cp['unit'].isin(keep)]
yrs=sorted(cpb['year'].unique())
piv_y=cpb.pivot_table(index='unit',columns='year',values='gdp')
piv_l=cpb.pivot_table(index='unit',columns='year',values='totlum')
common=piv_y.dropna().index.intersection(piv_l.dropna().index)
common=[u for u in common if u in edges]
piv_y=piv_y.loc[common];piv_l=piv_l.loc[common]
units=list(common);N=len(units);T=piv_y.shape[1]
print(f'balanced contiguous panel: N={N}, T={T}',flush=True)
uset=set(units)
nbr={u:[v for v in edges[u] if v in uset] for u in units}

def contiguous_partition(G):
    """Grow G contiguous groups by multi-seed BFS."""
    seeds=list(rng.choice(units,size=G,replace=False))
    assign={s:i for i,s in enumerate(seeds)}
    frontier=[[s] for s in seeds]
    active=True
    while active:
        active=False
        order=list(rng.permutation(G))
        for gi in order:
            newf=[]
            for u in frontier[gi]:
                for v in nbr[u]:
                    if v not in assign:
                        assign[v]=gi;newf.append(v);active=True
            frontier[gi]=newf
    un=[u for u in units if u not in assign]
    for u in un:  # islands: attach to random group
        assign[u]=int(rng.integers(G))
    return assign

Y=np.log(piv_y.to_numpy());L=np.log(piv_l.to_numpy())
def ladder_metrics(assign,G):
    gy=np.zeros((G,T));gl=np.zeros((G,T))
    idx=np.array([assign[u] for u in units])
    for gi in range(G):
        m=idx==gi
        if m.sum()==0: return None
        gy[gi]=np.log(np.exp(Y[m]).sum(axis=0));gl[gi]=np.log(np.exp(L[m]).sum(axis=0))
    dy=np.diff(gy,axis=1);dl=np.diff(gl,axis=1)
    vx=(dl-dl.mean())**2
    psi=float((( (dl-dl.mean())*(dy-dy.mean) ) if False else np.sum((dl-dl.mean())*(dy-dy.mean()))/np.sum(vx)))
    # year-FE variant: demean each year across groups
    dyf=dy-dy.mean(axis=0,keepdims=True);dlf=dl-dl.mean(axis=0,keepdims=True)
    psif=float(np.sum(dlf*dyf)/np.sum(dlf**2)) if np.sum(dlf**2)>0 else np.nan
    # common-variance share of light growth
    com=dl.mean(axis=0,keepdims=True)
    share=float(1-np.sum((dl-com)**2)/np.sum((dl-dl.mean())**2))
    return psi,psif,share

GS=[len(units),1024,256,64,16,4,1]
res=[]
for G in GS:
    if G>=len(units):
        assign={u:i for i,u in enumerate(units)};r=ladder_metrics(assign,len(units))
        res.append({'G':len(units),'psi':r[0],'psi_yearfe':r[1],'common_share':r[2],'reps':1})
        print(f'G={len(units):>5} psi {r[0]:+.3f} yearfe {r[1]:+.3f} common {r[2]:.2f}',flush=True)
        continue
    if G==1:
        gy=np.log(np.exp(Y).sum(axis=0));gl=np.log(np.exp(L).sum(axis=0))
        dy=np.diff(gy);dl=np.diff(gl)
        psi=float(np.sum((dl-dl.mean())*(dy-dy.mean()))/np.sum((dl-dl.mean())**2))
        res.append({'G':1,'psi':psi,'psi_yearfe':None,'common_share':1.0,'reps':1})
        print(f'G=    1 psi {psi:+.3f} (national)',flush=True)
        continue
    ps=[];pf=[];cs=[]
    for _ in range(25):
        r=ladder_metrics(contiguous_partition(G),G)
        if r: ps.append(r[0]);pf.append(r[1]);cs.append(r[2])
    res.append({'G':G,'psi':float(np.mean(ps)),'psi_yearfe':float(np.nanmean(pf)),
                'common_share':float(np.mean(cs)),'reps':len(ps)})
    print(f'G={G:>5} psi {np.mean(ps):+.3f} yearfe {np.nanmean(pf):+.3f} common {np.mean(cs):.2f}',flush=True)

json.dump({'N':N,'T':T,'contiguous_ladder':res},open(f'{BASE}/output/contiguous_ladder_results.json','w'),indent=2)
print('written: output/contiguous_ladder_results.json')
