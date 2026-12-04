"""Profile the WA DNR fire record for the Checkpoint-1 data evaluation.

Target problem: at report time, will a fire reach >=100 acres?
Analysis window is 2012-2024, matching available gridMET coverage.
"""
import json, collections
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

SRC=os.path.join(ROOT, 'data/dnr/dnr_fire_statistics_2008_present.csv')
OUT=os.path.join(ROOT, 'analysis/out/dnr_stats.json')
W0, W1 = 2012, 2026
THRESH = 100.0

# cause labels that carry no usable signal
UNUSABLE = {'Undetermine','Undetermined','Unknown','UNKNOWN','Under Investigation',
            'DNR NOT RESPONSIBLE','Miscellaneous',''}

df = pd.read_csv(SRC, low_memory=False)
S = {'rows': len(df), 'cols': df.shape[1]}

oid = df['OBJECTID'].astype(int)
S['objectid'] = {'min': int(oid.min()), 'max': int(oid.max()),
                 'unique': bool(oid.is_unique),
                 'gaps': int(len(set(range(oid.min(), oid.max()+1)) - set(oid)))}

# ArcGIS hands back dates as epoch MILLISECONDS, not strings
for c in ('DSCVR_DT','CONTROL_DT','FIRE_OUT_DT'):
    df[c+'_d'] = pd.to_datetime(pd.to_numeric(df[c], errors='coerce'), unit='ms', errors='coerce')
df['year']  = df['DSCVR_DT_d'].dt.year
df['month'] = df['DSCVR_DT_d'].dt.month

S['dates'] = {'parsed': int(df['DSCVR_DT_d'].notna().sum()),
              'unparsed': int(df['DSCVR_DT_d'].isna().sum()),
              'min': str(df['DSCVR_DT_d'].min().date()),
              'max': str(df['DSCVR_DT_d'].max().date())}
S['per_year']  = {int(k): int(v) for k, v in df['year'].value_counts().sort_index().items()}
S['per_month'] = {int(k): int(v) for k, v in df['month'].value_counts().sort_index().items()}
S['stray_pre_2008'] = int((df['year'] < 2008).sum())

# --- analysis window ---
w = df[(df['year'] >= W0) & (df['year'] <= W1)].copy()
S['window'] = {'from': W0, 'to': W1, 'rows': len(w), 'seasons': int(w['year'].nunique())}

ac = w['ACRES_BURNED']
S['acres'] = {'present': int(ac.notna().sum()), 'missing': int(ac.isna().sum()),
              'zero': int((ac == 0).sum()),
              **{k: float(np.round(v, 3)) for k, v in
                 zip(('min','p25','median','p75','p90','p99','max'),
                     ac.quantile([0, .25, .5, .75, .9, .99, 1]).values)},
              'mean': float(round(ac.mean(), 2))}
S['positives'] = {}
for t in (10, 100, 300, 1000):
    n = int((ac >= t).sum())
    S['positives'][t] = {'n': n, 'rate_pct': round(100*n/len(w), 3)}

# positives per season -- does every CV fold have enough events?
pos_by_year = w.assign(pos=ac >= THRESH).groupby('year')['pos'].agg(['sum','size'])
S['positives_by_season'] = {int(y): {'pos': int(r['sum']), 'n': int(r['size']),
                                     'rate_pct': round(100*r['sum']/r['size'], 2)}
                            for y, r in pos_by_year.iterrows()}

# --- cause usability ---
cz = w['FIREGCAUSE_LABEL_NM'].fillna('')
bad = cz.isin(UNUSABLE)
S['cause'] = {'unusable_n': int(bad.sum()), 'unusable_pct': round(100*bad.mean(), 1),
              'usable_n': int((~bad).sum()),
              'counts': {str(k): int(v) for k, v in cz.value_counts().head(20).items()}}

# --- coordinates ---
la, lo = w['LAT_COORD'], w['LON_COORD']
inwa = la.between(45.4, 49.1) & lo.between(-124.9, -116.8)
S['coords'] = {'in_wa_bbox': int(inwa.sum()), 'in_wa_bbox_pct': round(100*inwa.mean(), 2),
               'missing': int((la.isna() | lo.isna()).sum()),
               'outside_bbox': int((~inwa).sum()),
               'lat_range': [float(la.min()), float(la.max())],
               'lon_range': [float(lo.min()), float(lo.max())]}

# --- fields that support features / duration ---
S['fields'] = {
  'DSCVR_TM_pct': round(100*w['DSCVR_TM'].notna().mean(), 1),
  'CONTROL_DT_pct': round(100*w['CONTROL_DT_d'].notna().mean(), 1),
  'FIRE_OUT_DT_pct': round(100*w['FIRE_OUT_DT_d'].notna().mean(), 1),
  'SITE_ELEV_pct': round(100*w['SITE_ELEV'].notna().mean(), 1),
  'COUNTY_pct': round(100*w['COUNTY_LABEL_NM'].notna().mean(), 1),
  'REGION_pct': round(100*w['REGION_NAME'].notna().mean(), 1),
}
dur = (w['CONTROL_DT_d'] - w['DSCVR_DT_d']).dt.total_seconds()/86400
S['duration_days'] = {'n': int(dur.notna().sum()),
                      'median': float(np.round(dur.median(), 2)),
                      'negative': int((dur < 0).sum())}

# --- duplicates: same day, same ~400m cell ---
k = (w['DSCVR_DT_d'].dt.date.astype(str) + '|' +
     la.round(2).astype(str) + '|' + lo.round(2).astype(str))
vc = k.value_counts()
S['near_duplicates'] = {'groups_gt1': int((vc > 1).sum()),
                        'rows_involved': int(vc[vc > 1].sum()),
                        'max_group': int(vc.max())}

# --- county concentration, for the spatial-block CV argument ---
cc = w['COUNTY_LABEL_NM'].value_counts()
S['counties'] = {'n': int(cc.size), 'top10': {str(a): int(b) for a, b in cc.head(10).items()}}
pc = w.assign(pos=ac >= THRESH).groupby('COUNTY_LABEL_NM')['pos'].sum().sort_values(ascending=False)
S['top_counties_by_large_fires'] = {str(a): int(b) for a, b in pc.head(10).items()}

json.dump(S, open(OUT, 'w'), indent=1)

# ---- readable dump ----
def h(t): print(f"\n{'='*64}\n{t}\n{'='*64}")
h("FILE")
print(f"  rows {S['rows']:,}  cols {S['cols']}  OBJECTID {S['objectid']['min']}..{S['objectid']['max']}"
      f"  unique={S['objectid']['unique']}  gaps={S['objectid']['gaps']}")
print(f"  dates parsed {S['dates']['parsed']:,}/{S['rows']:,}  range {S['dates']['min']} .. {S['dates']['max']}")
print(f"  stray pre-2008 records: {S['stray_pre_2008']}")
h(f"ANALYSIS WINDOW {W0}-{W1}")
print(f"  fires {S['window']['rows']:,} across {S['window']['seasons']} seasons")
h("TARGET: ACRES_BURNED")
a = S['acres']
print(f"  present {a['present']:,}  zero-acre {a['zero']:,}")
print(f"  min {a['min']}  p25 {a['p25']}  median {a['median']}  p75 {a['p75']}  p90 {a['p90']}  p99 {a['p99']}  max {a['max']:,.0f}")
print("  positive class by threshold:")
for t, v in S['positives'].items():
    print(f"     >= {t:>4} ac : {v['n']:>6,}  ({v['rate_pct']:.2f}%)")
h(f"POSITIVES PER SEASON (>= {THRESH:.0f} ac)")
for y, v in S['positives_by_season'].items():
    print(f"  {y}  {v['pos']:>4} / {v['n']:>5}  ({v['rate_pct']:.2f}%)")
h("CAUSE FIELD")
print(f"  unusable {S['cause']['unusable_n']:,} ({S['cause']['unusable_pct']}%)   usable {S['cause']['usable_n']:,}")
for kk, vv in list(S['cause']['counts'].items())[:12]:
    print(f"     {(kk or '(blank)')[:32]:32} {vv:,}")
h("COORDINATES / FIELDS")
c = S['coords']
print(f"  inside WA bbox {c['in_wa_bbox']:,} ({c['in_wa_bbox_pct']}%)  missing {c['missing']}  outside {c['outside_bbox']}")
for kk, vv in S['fields'].items(): print(f"  {kk:18} {vv}%")
print(f"  containment duration: n={S['duration_days']['n']:,} median {S['duration_days']['median']}d  negative {S['duration_days']['negative']}")
h("NEAR-DUPLICATES (same day, ~same 0.01deg cell)")
print(f"  groups>1 {S['near_duplicates']['groups_gt1']:,}  rows involved {S['near_duplicates']['rows_involved']:,}  largest {S['near_duplicates']['max_group']}")
h("GEOGRAPHY")
print(f"  counties {S['counties']['n']}")
print("  top counties by LARGE fires:")
for kk, vv in S['top_counties_by_large_fires'].items(): print(f"     {kk:22} {vv}")
print(f"\nwrote {OUT}")
