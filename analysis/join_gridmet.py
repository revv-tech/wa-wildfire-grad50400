"""Join WA DNR fire records to gridMET weather at the fire's location and discovery date.

Produces the modelling table for the project, plus the suitability evidence the
Checkpoint-1 writeup needs (does weather separate large fires from small ones?).

Runs on whatever years are COMPLETE on disk, so it can be re-run as downloads finish.
gridMET lat is DESCENDING; dates in the DNR CSV are epoch milliseconds.
"""
import os, glob, json, calendar, sys
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from netCDF4 import Dataset

GM=os.path.join(ROOT, 'data/gridmet')
SRC=os.path.join(ROOT, 'data/dnr/dnr_fire_statistics_2008_present.csv')
OUTD=os.path.join(ROOT, 'data/joined')
STATS=os.path.join(ROOT, 'analysis/out/join_stats.json')
VARS=['erc','bi','fm100','fm1000','vpd','tmmx','rmin','vs','pr']
THRESH=100.0
os.makedirs(OUTD, exist_ok=True)

def ok(v,y):
    p=f'{GM}/{v}_{y}.nc'
    if not os.path.exists(p): return False
    import datetime as _dt
    exp=366 if calendar.isleap(y) else 365
    partial = (y == _dt.date.today().year)   # current year is still accumulating
    try:
        with Dataset(p) as nc:
            nd=len(nc.dimensions['day'])
            if nd < 300 if partial else nd != exp: return False
            return np.ptp(nc['lat'][:])>1.0 and np.ptp(nc['day'][:])>290
    except Exception:
        return False

def ndays(y):
    with Dataset(f'{GM}/erc_{y}.nc') as nc:
        return len(nc.dimensions['day'])

years=sorted({int(os.path.basename(f)[:-3].rsplit('_',1)[1]) for f in glob.glob(f'{GM}/*.nc')})
complete=[y for y in years if all(ok(v,y) for v in VARS)]
print(f"years on disk: {years}")
print(f"COMPLETE years (all {len(VARS)} vars valid): {complete}")
if not complete:
    print("no complete year yet — nothing to join"); sys.exit(0)

df=pd.read_csv(SRC, low_memory=False)
df['dt']=pd.to_datetime(pd.to_numeric(df['DSCVR_DT'],errors='coerce'),unit='ms',errors='coerce')
df['year']=df['dt'].dt.year
fires=df[df['year'].isin(complete)].copy()
print(f"fires in those years: {len(fires):,}")

rows=[]; fail={'off_grid':0,'bad_date_or_no_prior_day':0}
for y in complete:
    fy=fires[fires['year']==y].copy()
    with Dataset(f'{GM}/erc_{y}.nc') as nc:
        lat=nc['lat'][:].astype(float); lon=nc['lon'][:].astype(float)
    # lat descending -> searchsorted needs the reversed axis
    def nearest(arr, vals, desc=False):
        a = arr[::-1] if desc else arr
        i = np.clip(np.searchsorted(a, vals), 1, len(a)-1)
        i = np.where(np.abs(vals-a[i-1]) <= np.abs(vals-a[i]), i-1, i)
        return (len(arr)-1-i) if desc else i
    ri=nearest(lat, fy['LAT_COORD'].values, desc=True)
    ci=nearest(lon, fy['LON_COORD'].values, desc=False)
    # reject fires farther than one cell from the nearest centre
    tol=1/24.0*1.5
    good=(np.abs(lat[ri]-fy['LAT_COORD'].values)<tol)&(np.abs(lon[ci]-fy['LON_COORD'].values)<tol)
    fail['off_grid']+=int((~good).sum())
    doy=fy['dt'].dt.day_of_year.values-1
    # Weather is read from the day BEFORE the report, so day 0 has no usable predictor.
    dgood=(doy>=1)&(doy<ndays(y))   # actual array length, so a partial current year is safe
    fail['bad_date_or_no_prior_day']+=int((~dgood).sum())
    keep=good&dgood
    fy=fy[keep]; ri=ri[keep]; ci=ci[keep]; doy=doy[keep]
    if not len(fy): continue

    cube={}
    for v in VARS:
        with Dataset(f'{GM}/{v}_{y}.nc') as nc:
            name=[k for k in nc.variables if nc.variables[k].ndim==3][0]
            cube[v]=nc[name][:, ri.min():ri.max()+1, ci.min():ci.max()+1].filled(np.nan)
    rr=ri-ri.min(); cc=ci-ci.min()

    out=pd.DataFrame({'OBJECTID':fy['OBJECTID'].values,'date':fy['dt'].dt.date.astype(str).values,
                      'year':y,'month':fy['dt'].dt.month.values,
                      'lat':fy['LAT_COORD'].values,'lon':fy['LON_COORD'].values,
                      'county':fy['COUNTY_LABEL_NM'].values,'region':fy['REGION_NAME'].values,
                      'cause':fy['FIREGCAUSE_LABEL_NM'].values,
                      'acres':fy['ACRES_BURNED'].values})
    # LEAKAGE CONTROL. Every gridMET variable is a whole-day aggregate (daily max temp,
    # daily accumulated precip, ...) and the median fire is reported at 15:00, so the
    # report-day value embeds hours that follow the report -- including rain that fell
    # afterwards and suppressed the fire. All features are therefore read from day d-1,
    # and every antecedent window ends at d-1, making them strictly knowable at report time.
    prev = doy - 1
    for v in VARS:
        out[v]=cube[v][prev, rr, cc]
    w7=np.empty(len(fy)); p30=np.empty(len(fy)); ercp=np.empty(len(fy))
    clamp=np.zeros(len(fy),dtype=bool)
    for i,(d,r,c) in enumerate(zip(prev,rr,cc)):     # d is already the prior day
        s7=max(0,d-6); s30=max(0,d-29)
        clamp[i] = (d-29)<0
        w7[i]=np.nanmean(cube['vpd'][s7:d+1,r,c])
        p30[i]=np.nansum(cube['pr'][s30:d+1,r,c])
        series=cube['erc'][:d+1,r,c]
        ercp[i]=np.nan if not np.isfinite(series).any() else (
            100.0*np.nanmean(series<=cube['erc'][d,r,c]))
    out['vpd_mean_7d']=w7; out['precip_sum_30d']=p30; out['erc_pct_to_date']=ercp
    out['antecedent_clamped']=clamp
    rows.append(out)

J=pd.concat(rows,ignore_index=True)
J['large']=(J['acres']>=THRESH).astype(int)
tag=f"{min(complete)}_{max(complete)}" if len(complete)>1 else str(complete[0])
path=f'{OUTD}/fires_gridmet_{tag}.csv'
J.to_csv(path,index=False)

def auc(score, y):
    m=np.isfinite(score)
    s,yy=score[m],y[m]
    if yy.sum()==0 or (1-yy).sum()==0: return np.nan
    o=np.argsort(s,kind='mergesort'); s2=s[o]; y2=yy[o]
    rank=np.empty(len(s2),float); i=0
    while i<len(s2):
        j=i
        while j+1<len(s2) and s2[j+1]==s2[i]: j+=1
        rank[i:j+1]=(i+j)/2.0+1.0; i=j+1
    np_,nn=y2.sum(),(1-y2).sum()
    return float((rank[y2==1].sum()-np_*(np_+1)/2)/(np_*nn))

FEATS=VARS+['vpd_mean_7d','precip_sum_30d','erc_pct_to_date']
S={'leakage_control':'all weather features read from day d-1; antecedent windows end at d-1',
   'complete_years':complete,'fires_considered':int(len(fires)),
   'joined':int(len(J)),'join_rate_pct':round(100*len(J)/max(len(fires),1),2),
   'failures':fail,'antecedent_clamped':int(J['antecedent_clamped'].sum()),
   'positives':int(J['large'].sum()),
   'positive_rate_pct':round(100*J['large'].mean(),2),'output':path}
raw={f:auc(J[f].values.astype(float),J['large'].values) for f in FEATS}
S['univariate_auc']={f:round(v,3) for f,v in raw.items()}
# fuel moisture and humidity run the other way: low values mean high danger, so a raw
# AUC below 0.5 is a direction artifact, not absence of signal. Orient all to >=0.5.
S['univariate_auc_oriented']={f:round(max(v,1-v),3) for f,v in raw.items()}
S['direction']={f:('higher=larger' if v>=0.5 else 'lower=larger') for f,v in raw.items()}
mr=J.groupby('month')['large'].mean()
S['month_only_auc_in_sample']=round(auc(J['month'].map(mr).values.astype(float),J['large'].values),3)
S['by_class']={}
for f in FEATS:
    g=J.groupby('large')[f]
    S['by_class'][f]={'small_median':round(float(g.median().get(0,np.nan)),2),
                      'large_median':round(float(g.median().get(1,np.nan)),2)}
json.dump(S,open(STATS,'w'),indent=1)

print(f"\njoined {len(J):,} / {len(fires):,} fires ({S['join_rate_pct']}%)  failures={fail}")
print(f"positives >= {THRESH:.0f} ac: {S['positives']:,} ({S['positive_rate_pct']}%)")
print(f"\n{'feature':18} {'rawAUC':>7} {'oriented':>9}  {'small med':>10} {'large med':>10}  direction")
for f in sorted(FEATS, key=lambda x: -S['univariate_auc_oriented'][x]):
    b=S['by_class'][f]
    print(f"  {f:16} {S['univariate_auc'][f]:>7} {S['univariate_auc_oriented'][f]:>9}  "
          f"{b['small_median']:>10} {b['large_median']:>10}  {S['direction'][f]}")
print(f"\nmonth-only baseline AUC (in-sample, optimistic): {S['month_only_auc_in_sample']}")
print("  -> weather beats seasonality alone" if max(S['univariate_auc_oriented'].values())
      > S['month_only_auc_in_sample'] else "  -> weather does NOT beat seasonality alone")
print(f"wrote {path}\nwrote {STATS}")
