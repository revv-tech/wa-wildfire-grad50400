"""Temporal and spatial validation protocol (Step 3, proposal 3B).

Defines and runs the splits that model proposals 4A and 4B must be scored under,
so the protocol is testable before either model exists.

Design decisions taken here, with reasons, because the write-up has to state them:

1. Binary classification on `reaches_100_acres`. The label is already committed in
   the merged CSVs and Steps 1-2 are written around it.
2. Season 2026 is kept in the cohort file but excluded from every fold. The DNR
   pull ends 2026-11-02, so 2026 acreage and closure dates are not final and some
   2026 labels are therefore still wrong. Thin is survivable; mislabelled is not.
3. Temporal = expanding-window forward chaining. Train on every season up to t-1,
   test on season t, minimum 5 training seasons. Never trains on the future.
4. Spatial = grouped folds by county (groups balanced on positive count, since
   county positive rates run from 0.25% to 11.7%) and leave-one-region-out as the
   coarser robustness check.
5. Scorers are deliberately not models. The month-of-year rate is fitted on the
   training fold; the single-feature scores are not fitted at all, only oriented
   on the training fold. They establish the floor that 4A and 4B must clear.
6. The primary cohort is the headline; the candidate cohort re-runs everything as
   a sensitivity check, because the closure filter is not missing-at-random.
"""
import json
import time
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

D = os.path.join(ROOT, 'data/joined')
OUT = os.path.join(ROOT, 'analysis/out/validation_splits.json')
EXCLUDE_SEASONS = (2026,)
MIN_TRAIN_SEASONS = 5
N_COUNTY_FOLDS = 5
THIN_FOLD = 10          # fewer positives than this and a fold estimate is noise
FEATS = ['fm1000', 'erc']
RECALL_TARGET = 0.80    # section 10.3's target; threshold is picked on train to hit it

# County and region are deliberately absent: under the spatial protocol a held-out
# county never appears in training, so encoding geography is useless on unseen groups.
# lat/lon supply the "location" that section 12 asks for.
X_COLS = ['erc', 'bi', 'fm100', 'fm1000', 'vpd', 'tmmx', 'rmin', 'vs', 'pr',
          'vpd_mean_7d', 'precip_sum_30d', 'month', 'lat', 'lon']

# shortcut: fixed hyperparameters, not the per-fold search sections 12-13 describe,
# to fit the Step 5 deadline. Upgrade to an inner search on the last training season.
MODELS = {
    'gbt': lambda: HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, min_samples_leaf=20, random_state=0),
    'logreg': lambda: make_pipeline(
        StandardScaler(),
        LogisticRegression(penalty='l2', C=1.0, class_weight='balanced',
                           max_iter=1000, random_state=0)),
}


def auc(s, y):
    """Identical to merge_cohort_weather.auc so figures stay comparable."""
    m = np.isfinite(s); s, y = s[m], y[m]
    if y.sum() == 0 or (1 - y).sum() == 0: return np.nan
    o = np.argsort(s, kind='mergesort'); s2, y2 = s[o], y[o]
    r = np.empty(len(s2)); i = 0
    while i < len(s2):
        j = i
        while j + 1 < len(s2) and s2[j + 1] == s2[i]: j += 1
        r[i:j + 1] = (i + j) / 2 + 1; i = j + 1
    P, N = y2.sum(), (1 - y2).sum()
    return float((r[y2 == 1].sum() - P * (P + 1) / 2) / (P * N))


def avg_precision(s, y):
    """Area under precision-recall. 3A wants this; AUC flatters a 2.7% base rate."""
    m = np.isfinite(s); s, y = s[m], y[m]
    if y.sum() == 0: return np.nan
    o = np.argsort(-s, kind='mergesort'); y2 = y[o]
    tp = np.cumsum(y2)
    prec = tp / np.arange(1, len(y2) + 1)
    return float((prec * y2).sum() / y2.sum())


def threshold_at_recall(scores, y, target=RECALL_TARGET):
    """Lowest cutoff on THIS fold's scores reaching `target` recall.

    Called on the training fold only, so the operating point never sees held-out data.
    """
    m = np.isfinite(scores)
    s, yy = scores[m], y[m]
    if yy.sum() == 0: return np.inf
    o = np.argsort(-s, kind='mergesort')
    hit = np.cumsum(yy[o]) / yy.sum()
    i = int(np.argmax(hit >= target))         # first index reaching the target
    return float(s[o][i])


def scorers(train, test):
    """name -> {test, train, fit_s}. Oriented or fitted on the training fold only."""
    ytr = train.reaches_100_acres.values
    out = {}

    rate = train.groupby('month').reaches_100_acres.mean()
    fallback = train.reaches_100_acres.mean()
    out['month_only'] = {
        'test': test.month.map(rate).fillna(fallback).values.astype(float),
        'train': train.month.map(rate).fillna(fallback).values.astype(float),
        'fit_s': 0.0}

    for f in FEATS:
        sign = 1.0 if auc(train[f].values.astype(float), ytr) >= 0.5 else -1.0
        out[f] = {'test': sign * test[f].values.astype(float),
                  'train': sign * train[f].values.astype(float), 'fit_s': 0.0}

    Xtr, Xte = train[X_COLS].values, test[X_COLS].values
    # section 12 specifies sample weighting for imbalance; logreg uses class_weight instead
    w = np.where(ytr == 1, (ytr == 0).sum() / max((ytr == 1).sum(), 1), 1.0)
    for name, build in MODELS.items():
        model = build()
        t0 = time.perf_counter()
        model.fit(Xtr, ytr, **({'sample_weight': w} if name == 'gbt' else {}))
        fit_s = time.perf_counter() - t0
        out[name] = {'test': model.predict_proba(Xte)[:, 1],
                     'train': model.predict_proba(Xtr)[:, 1], 'fit_s': fit_s}
    return out


def evaluate(train, test, label, extra):
    y, ytr = test.reaches_100_acres.values, train.reaches_100_acres.values
    row = {'fold': label, 'n_train': int(len(train)), 'n_test': int(len(test)),
           'pos_test': int(y.sum()), 'thin': bool(y.sum() < THIN_FOLD), **extra}
    for name, d in scorers(train, test).items():
        s = d['test']
        assert np.isfinite(s).any(), f'{name} produced no finite scores on {label}'
        a = auc(s, y)
        row[f'auc_{name}'] = round(a, 3) if np.isfinite(a) else None
        row[f'ap_{name}'] = round(avg_precision(s, y), 4) if y.sum() else None

        thr = threshold_at_recall(d['train'], ytr)
        if np.isfinite(thr) and ytr.sum():
            got = ((d['train'] >= thr) & (ytr == 1)).sum() / ytr.sum()
            assert got >= RECALL_TARGET - 1e-9, f'{name} train recall {got:.3f} on {label}'
        flag = np.isfinite(s) & (s >= thr)
        row[f'thr_{name}'] = round(thr, 4) if np.isfinite(thr) else None
        row[f'rec_{name}'] = round(float((flag & (y == 1)).sum() / y.sum()), 3) if y.sum() else None
        row[f'prec_{name}'] = round(float((y[flag] == 1).mean()), 4) if flag.sum() else 0.0
        row[f'fit_s_{name}'] = round(d['fit_s'], 3)
        # raw counts so section 21 can state the operational load a dispatcher sees.
        # Added after a Check-In #2 peer review asked for alerts and misses per 100
        # fires rather than rates alone.
        row[f'tp_{name}'] = int((flag & (y == 1)).sum())
        row[f'fp_{name}'] = int((flag & (y == 0)).sum())
        row[f'fn_{name}'] = int((~flag & (y == 1)).sum())
    return row


def operational(rows, cols):
    """Pooled confusion counts, expressed per 100 reported fires."""
    out = {}
    n = sum(r['n_test'] for r in rows)
    for c in cols:
        tp = sum(r[f'tp_{c}'] for r in rows)
        fp = sum(r[f'fp_{c}'] for r in rows)
        fn = sum(r[f'fn_{c}'] for r in rows)
        out[c] = {'large_fires': tp + fn, 'caught': tp, 'missed': fn, 'false_alarms': fp,
                  'alerts_per_100': round(100 * (tp + fp) / n, 1),
                  'caught_per_100': round(100 * tp / n, 2),
                  'missed_per_100': round(100 * fn / n, 2),
                  'false_alarms_per_catch': round(fp / tp, 1) if tp else None}
    return out


def temporal_folds(df):
    seasons = sorted(df.year.unique())
    rows = []
    for i, t in enumerate(seasons):
        if i < MIN_TRAIN_SEASONS: continue
        train, test = df[df.year < t], df[df.year == t]
        assert train.year.max() < test.year.min(), 'temporal fold trains on the future'
        rows.append(evaluate(train, test, str(t), {'train_seasons': f'{seasons[0]}-{t-1}'}))
    return rows


def balanced_county_groups(df, k):
    """Greedy: hand each county to the fold holding the fewest positives so far."""
    pos = df.groupby('county').reaches_100_acres.sum().sort_values(ascending=False)
    load = [0] * k; assign = {}
    for county, p in pos.items():
        j = int(np.argmin(load)); assign[county] = j; load[j] += int(p)
    return assign


def spatial_folds(df):
    rows = []
    assign = balanced_county_groups(df, N_COUNTY_FOLDS)
    fold_of = df.county.map(assign)
    for j in range(N_COUNTY_FOLDS):
        test = df[fold_of == j]; train = df[fold_of != j]
        assert not set(test.county) & set(train.county), 'county leaked across folds'
        rows.append(evaluate(train, test, f'county-fold-{j+1}',
                             {'n_counties': int(test.county.nunique())}))
    for r in sorted(df.region.dropna().unique()):
        test = df[df.region == r]; train = df[df.region != r]
        if not test.reaches_100_acres.sum(): continue
        rows.append(evaluate(train, test, f'region:{r}',
                             {'n_counties': int(test.county.nunique())}))
    return rows


def summarise(rows, keys):
    """Across folds, reported as a spread. A single mean hides the thin folds."""
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if r.get(k) is not None], dtype=float)
        solid = np.array([r[k] for r in rows
                          if r.get(k) is not None and not r['thin']], dtype=float)
        out[k] = {'mean': round(v.mean(), 3), 'min': round(v.min(), 3),
                  'max': round(v.max(), 3), 'n_folds': len(v),
                  'mean_excl_thin': round(solid.mean(), 3) if len(solid) else None}
    return out


def run(name):
    df = pd.read_csv(f'{D}/merged_{name}.csv')
    n_before = len(df)
    df = df[~df.year.isin(EXCLUDE_SEASONS)].copy()
    temporal, spatial = temporal_folds(df), spatial_folds(df)

    cov = sum(r['n_test'] for r in spatial if r['fold'].startswith('county-fold'))
    assert cov == len(df), f'county folds cover {cov} of {len(df)} rows'

    cols = ['month_only'] + FEATS + list(MODELS)
    keys = [f'{m}_{s}' for m in ('auc', 'ap', 'prec', 'rec') for s in cols]
    res = {'rows_in_file': n_before, 'rows_evaluated': len(df),
           'excluded_seasons': list(EXCLUDE_SEASONS),
           'temporal_folds': temporal, 'spatial_folds': spatial,
           'temporal_summary': summarise(temporal, keys),
           'county_summary': summarise([r for r in spatial
                                        if r['fold'].startswith('county-fold')], keys),
           'region_summary': summarise([r for r in spatial
                                        if r['fold'].startswith('region:')], keys)}

    print(f"\n{'='*72}\n{name}: {len(df):,} rows evaluated "
          f"({n_before - len(df):,} excluded as season {EXCLUDE_SEASONS[0]})")
    for title, rows in (('TEMPORAL (forward chaining)', temporal),
                        ('SPATIAL (county folds, then leave-one-region-out)', spatial)):
        print(f"\n  {title}")
        print(f"    {'fold':<20}{'n_test':>7}{'pos':>5}  "
              + ''.join(f'{s:>12}' for s in cols))
        for r in rows:
            flag = ' *' if r['thin'] else '  '
            print(f"    {r['fold']:<20}{r['n_test']:>7}{r['pos_test']:>5}{flag}"
                  + ''.join(f"{r[f'auc_{s}']:>12}" for s in cols))
    print("\n    * fewer than %d positives: treat the fold as a spread, not a point"
          % THIN_FOLD)
    for lbl, key in (('temporal', 'temporal_summary'), ('county', 'county_summary'),
                     ('region', 'region_summary')):
        s = res[key]
        print(f"\n  {lbl:<9}" + ''.join(f'{c:>12}' for c in cols))
        for m, nm in (('auc', 'mean AUC'), ('ap', 'mean PR-AUC'),
                      ('rec', 'mean recall'), ('prec', 'mean prec.')):
            print(f"    {nm:<13}" + ''.join(f"{s[f'{m}_{c}']['mean']:>12}" for c in cols))
    fits = {m: round(float(np.mean([r[f'fit_s_{m}'] for r in temporal + spatial])), 2)
            for m in MODELS}
    print(f"\n  mean fit seconds per fold: {fits}")
    res['mean_fit_seconds'] = fits

    op = operational(temporal, cols)
    res['operational_temporal'] = op
    print(f"\n  OPERATIONAL LOAD, pooled over the 13 forward-chained seasons")
    print(f"    {'':<12}{'large':>8}{'caught':>8}{'missed':>8}{'alerts':>9}"
          f"{'alerts':>9}{'false/':>9}")
    print(f"    {'':<12}{'fires':>8}{'':>8}{'':>8}{'raised':>9}{'per 100':>9}{'catch':>9}")
    for c in cols:
        o = op[c]
        print(f"    {c:<12}{o['large_fires']:>8}{o['caught']:>8}{o['missed']:>8}"
              f"{o['caught'] + o['false_alarms']:>9}{o['alerts_per_100']:>9}"
              f"{o['false_alarms_per_catch'] if o['false_alarms_per_catch'] is not None else '-':>9}")
    # wall-clock varies run to run; keeping it per fold would make the committed
    # JSON non-reproducible, so only the mean is published
    for r in temporal + spatial:
        for k in [k for k in r if k.startswith('fit_s_')]: r.pop(k)
    return res


if __name__ == '__main__':
    allres = {n: run(n) for n in ('primary_with_closure', 'candidate_no_closure')}
    json.dump(allres, open(OUT, 'w'), indent=1)
    print(f"\nwrote {OUT}")
