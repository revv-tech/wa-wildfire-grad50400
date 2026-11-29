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
import numpy as np, pandas as pd

D = '/Users/revvro/Git/ProjectCheckpoint1/data/joined'
OUT = '/Users/revvro/Git/ProjectCheckpoint1/analysis/out/validation_splits.json'
EXCLUDE_SEASONS = (2026,)
MIN_TRAIN_SEASONS = 5
N_COUNTY_FOLDS = 5
THIN_FOLD = 10          # fewer positives than this and a fold estimate is noise
FEATS = ['fm1000', 'erc']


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


def scorers(train, test):
    """Each returns test-set scores, oriented using the training fold only."""
    out = {}
    rate = train.groupby('month').reaches_100_acres.mean()
    out['month_only'] = test.month.map(rate).fillna(train.reaches_100_acres.mean()).values.astype(float)
    for f in FEATS:
        sign = 1.0 if auc(train[f].values.astype(float), train.reaches_100_acres.values) >= 0.5 else -1.0
        out[f] = sign * test[f].values.astype(float)
    return out


def evaluate(train, test, label, extra):
    y = test.reaches_100_acres.values
    row = {'fold': label, 'n_train': int(len(train)), 'n_test': int(len(test)),
           'pos_test': int(y.sum()), 'thin': bool(y.sum() < THIN_FOLD), **extra}
    for name, s in scorers(train, test).items():
        row[f'auc_{name}'] = round(auc(s, y), 3) if np.isfinite(auc(s, y)) else None
        row[f'ap_{name}'] = round(avg_precision(s, y), 4) if y.sum() else None
    return row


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

    keys = [f'auc_{s}' for s in ['month_only'] + FEATS]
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
        print(f"    {'fold':<22}{'n_test':>7}{'pos':>5}  "
              + ''.join(f'{s:>12}' for s in ['month_only'] + FEATS))
        for r in rows:
            flag = ' *' if r['thin'] else '  '
            print(f"    {r['fold']:<22}{r['n_test']:>7}{r['pos_test']:>5}{flag}"
                  + ''.join(f"{r[f'auc_{s}']:>12}" for s in ['month_only'] + FEATS))
    print("\n    * fewer than %d positives: treat the fold as a spread, not a point"
          % THIN_FOLD)
    for lbl, key in (('temporal', 'temporal_summary'), ('county', 'county_summary'),
                     ('region', 'region_summary')):
        s = res[key]
        print(f"\n  {lbl} mean AUC   " + '   '.join(
            f"{k.replace('auc_','')} {s[k]['mean']} [{s[k]['min']}-{s[k]['max']}]" for k in keys))
    return res


if __name__ == '__main__':
    allres = {n: run(n) for n in ('primary_with_closure', 'candidate_no_closure')}
    json.dump(allres, open(OUT, 'w'), indent=1)
    print(f"\nwrote {OUT}")
