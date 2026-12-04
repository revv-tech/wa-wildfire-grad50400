"""Merge the Colab notebook's cohort discipline with the local gridMET clip.

Takes from the notebook: the DSCVR_DT + DSCVR_TM local-timestamp construction, the
event-class / acreage / chronology / closure exclusions, and the d-2 weather convention
(gridMET's most recent days are preliminary and get revised, so d-1 may not have been
*available* at report time).

Takes from the local pipeline: weather read from clipped CONUS files on disk, so the
whole cohort can be joined without ~136k requests to a server that throttles.

Reports the candidate cohort (no closure requirement) AND the primary cohort, because
the closure filter is not missing-at-random.
"""
import os, glob, json, calendar
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from netCDF4 import Dataset

GM=os.path.join(ROOT, 'data/gridmet')
SRC=os.path.join(ROOT, 'data/dnr/dnr_fire_statistics_2008_present.csv')
OUTD=os.path.join(ROOT, 'data/joined')
STATS=os.path.join(ROOT, 'analysis/out/merge_stats.json')
VARS=['erc','bi','fm100','fm1000','vpd','tmmx','rmin','vs','pr']
LAG=2            # notebook convention: latest weather day = report date - 2
THRESH=100.0
TZ='America/Los_Angeles'
os.makedirs(OUTD,exist_ok=True)

def ok(v,y):
    p=f'{GM}/{v}_{y}.nc'
    if not os.path.exists(p): return False
    import datetime as _dt
    exp=366 if calendar.isleap(y) else 365
    partial=(y==_dt.date.today().year)
    try:
        with Dataset(p) as nc:
            nd=len(nc.dimensions['day'])
            if nd<300 if partial else nd!=exp: return False
            return np.ptp(nc['lat'][:])>1.0 and np.ptp(nc['day'][:])>290
    except Exception: return False

years=sorted({int(os.path.basename(f)[:-3].rsplit('_',1)[1]) for f in glob.glob(f'{GM}/*.nc')})
complete=[y for y in years if all(ok(v,y) for v in VARS)]
print(f"gridMET complete seasons: {complete}")

# ---- notebook's timestamp construction ----
f=pd.read_csv(SRC,low_memory=False)
f['DSCVR_utc_raw']=pd.to_datetime(pd.to_numeric(f.DSCVR_DT,errors='coerce'),unit='ms',utc=True)
for p in ('CONTROL','FIRE_OUT'):
    f[p+'_utc_raw']=pd.to_datetime(pd.to_numeric(f[p+'_DT'],errors='coerce'),unit='ms',utc=True)
def combine(prefix):
    date_text=f[prefix+'_utc_raw'].dt.tz_convert(TZ).dt.strftime('%Y-%m-%d')
    tt=f[prefix+'_TM'].fillna('').astype(str).str.strip().str.replace(r'\.0$','',regex=True).str.zfill(4)
    valid=tt.str.fullmatch(r'(?:[01]\d|2[0-3])[0-5]\d') & f[prefix+'_TM'].notna()
    naive=pd.to_datetime((date_text+' '+tt.str[:2]+':'+tt.str[2:]).where(valid),errors='coerce')
    return naive.dt.tz_localize(TZ,ambiguous='NaT',nonexistent='NaT').dt.tz_convert('UTC')
f['discovery_proxy_utc']=combine('DSCVR')
f['CONTROL_combined_utc']=combine('CONTROL'); f['FIRE_OUT_combined_utc']=combine('FIRE_OUT')
f['acres_numeric']=pd.to_numeric(f.ACRES_BURNED,errors='coerce')
local=f.discovery_proxy_utc.dt.tz_convert(TZ)
f['discovery_year']=local.dt.year
f['coordinate_valid']=f.LAT_COORD.between(45.4,49.1)&f.LON_COORD.between(-125.0,-116.8)

# ---- notebook's exclusion rules ----
chron=(f.CONTROL_utc_raw.lt(f.DSCVR_utc_raw)|f.FIRE_OUT_utc_raw.lt(f.DSCVR_utc_raw)|
       f.CONTROL_combined_utc.lt(f.discovery_proxy_utc)|f.FIRE_OUT_combined_utc.lt(f.discovery_proxy_utc))
dupe_key=(local.dt.strftime('%Y-%m-%d')+'|'+f.LAT_COORD.round(3).astype(str)+'|'+
          f.LON_COORD.round(3).astype(str)+'|'+f.acres_numeric.astype(str))
strict_dupe=dupe_key.duplicated(keep='first')
closure=f.FIRE_OUT_combined_utc.notna()&f.FIRE_OUT_combined_utc.ge(f.discovery_proxy_utc)
checks={'weather_season_unavailable':~f.discovery_year.isin(complete),
        'event_class_not_accepted':~f.FIREEVNT_CLASS_LABEL_NM.isin(['WF','Classified']),
        'acreage_missing_negative_or_zero':~(np.isfinite(f.acres_numeric)&f.acres_numeric.gt(0)),
        'invalid_location':~f.coordinate_valid,
        'invalid_discovery_timestamp':f.discovery_proxy_utc.isna(),
        'strict_duplicate_unresolved':strict_dupe,
        'chronology_requires_review':chron}
flags=pd.DataFrame(checks,index=f.index)
running=pd.Series(True,index=f.index); att=[]
for r,bad in checks.items():
    n=int((running&bad).sum()); running&=~bad
    att.append({'rule':r,'newly_excluded':n,'remaining':int(running.sum())})
att.append({'rule':'missing_valid_closure_proxy','newly_excluded':int((running&~closure).sum()),
            'remaining':int((running&closure).sum())})
print("\nattrition:"); print(pd.DataFrame(att).to_string(index=False))

candidate=f[running].copy()                 # notebook's "candidate": no closure requirement
cohort=f[running&closure].copy()            # notebook's "primary cohort"

# ---- weather join from local files, at d-LAG ----
def join(tab):
    out=[]
    for y in sorted(tab.discovery_year.unique()):
        ty=tab[tab.discovery_year==y]
        with Dataset(f'{GM}/erc_{y}.nc') as nc:
            lat=nc['lat'][:].astype(float); lon=nc['lon'][:].astype(float); nd=len(nc.dimensions['day'])
        def nr(a,v,desc=False):
            b=a[::-1] if desc else a
            i=np.clip(np.searchsorted(b,v),1,len(b)-1)
            i=np.where(np.abs(v-b[i-1])<=np.abs(v-b[i]),i-1,i)
            return (len(a)-1-i) if desc else i
        ri=nr(lat,ty.LAT_COORD.values,True); ci=nr(lon,ty.LON_COORD.values)
        tol=1/24.0*1.5
        good=(np.abs(lat[ri]-ty.LAT_COORD.values)<tol)&(np.abs(lon[ci]-ty.LON_COORD.values)<tol)
        doy=ty.discovery_proxy_utc.dt.tz_convert(TZ).dt.day_of_year.values-1
        d=doy-LAG
        good&= (d>=0)&(doy<nd)
        ty=ty[good]; ri=ri[good]; ci=ci[good]; d=d[good]
        if not len(ty): continue
        cube={}
        for v in VARS:
            with Dataset(f'{GM}/{v}_{y}.nc') as nc:
                n=[k for k in nc.variables if nc.variables[k].ndim==3][0]
                cube[v]=nc[n][:,ri.min():ri.max()+1,ci.min():ci.max()+1].filled(np.nan)
        rr=ri-ri.min(); cc=ci-ci.min()
        o=pd.DataFrame({'incident_key':'DNR-'+ty.INCIDENT_ID.astype(str),
                        'discovery_proxy_utc':ty.discovery_proxy_utc.values,
                        'year':y,'month':ty.discovery_proxy_utc.dt.tz_convert(TZ).dt.month.values,
                        'lat':ty.LAT_COORD.values,'lon':ty.LON_COORD.values,
                        'county':ty.COUNTY_LABEL_NM.values,'region':ty.REGION_NAME.values,
                        'event_class':ty.FIREEVNT_CLASS_LABEL_NM.values,
                        'acres':ty.acres_numeric.values})
        for v in VARS: o[v]=cube[v][d,rr,cc]
        w7=np.empty(len(ty)); p30=np.empty(len(ty))
        for i,(dd,r,c) in enumerate(zip(d,rr,cc)):
            w7[i]=np.nanmean(cube['vpd'][max(0,dd-6):dd+1,r,c])
            p30[i]=np.nansum(cube['pr'][max(0,dd-29):dd+1,r,c])
        o['vpd_mean_7d']=w7; o['precip_sum_30d']=p30
        o['reaches_100_acres']=(o.acres>=THRESH).astype(int)
        out.append(o)
    return pd.concat(out,ignore_index=True)

def auc(s,y):
    m=np.isfinite(s); s,y=s[m],y[m]
    if y.sum()==0: return np.nan
    o=np.argsort(s,kind='mergesort'); s2,y2=s[o],y[o]
    r=np.empty(len(s2)); i=0
    while i<len(s2):
        j=i
        while j+1<len(s2) and s2[j+1]==s2[i]: j+=1
        r[i:j+1]=(i+j)/2+1; i=j+1
    P,N=y2.sum(),(1-y2).sum()
    return float((r[y2==1].sum()-P*(P+1)/2)/(P*N))
FEATS=VARS+['vpd_mean_7d','precip_sum_30d']

S={'gridmet_seasons':complete,'weather_lag_days':LAG,'attrition':att}
for name,tab in (('candidate_no_closure',candidate),('primary_with_closure',cohort)):
    J=join(tab)
    J.to_csv(f'{OUTD}/merged_{name}.csv',index=False)
    a={fe:round(max(auc(J[fe].values.astype(float),J.reaches_100_acres.values),
                    1-auc(J[fe].values.astype(float),J.reaches_100_acres.values)),3) for fe in FEATS}
    mr=J.groupby('month').reaches_100_acres.mean()
    base=round(auc(J.month.map(mr).values.astype(float),J.reaches_100_acres.values),3)
    S[name]={'rows':int(len(J)),'positives':int(J.reaches_100_acres.sum()),
             'rate_pct':round(100*J.reaches_100_acres.mean(),2),
             'oriented_auc':a,'month_only_auc':base,'output':f'merged_{name}.csv'}
    print(f"\n=== {name} ===")
    print(f"  rows {len(J):,}  positives {int(J.reaches_100_acres.sum())} ({100*J.reaches_100_acres.mean():.2f}%)")
    for fe,v in sorted(a.items(),key=lambda x:-x[1]): print(f"    {fe:16} {v}")
    print(f"    month-only baseline {base}")

# closure filter: is it missing-at-random?
ck=set(cohort.INCIDENT_ID); dropped=candidate[~candidate.INCIDENT_ID.isin(ck)]
S['closure_filter_bias']={'dropped_rows':int(len(dropped)),
    'dropped_positives':int((dropped.acres_numeric>=THRESH).sum()),
    'dropped_rate_pct':round(100*(dropped.acres_numeric>=THRESH).mean(),2) if len(dropped) else None,
    'retained_rate_pct':round(100*(cohort.acres_numeric>=THRESH).mean(),2)}
print(f"\n=== closure filter ===\n  {S['closure_filter_bias']}")
json.dump(S,open(STATS,'w'),indent=1,default=str)
print(f"\nwrote {STATS}")
