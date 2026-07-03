"""Run all 4 pipelines on the two new datasets (arrhythmia_test, ALOI_test).

Usage:
    python run_new_datasets.py                    # run all methods on all datasets
    python run_new_datasets.py arrhythmia         # run all methods on arrhythmia only
    python run_new_datasets.py aloi               # run all methods on ALOI only
    python run_new_datasets.py arrhythmia baseline p1 p3  # selective methods
"""
import sys, json, time, os, warnings
sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
import hdbscan
from nan_bench import compute_lambda
from glosh_corrected import glosh_corrected
from pipeline1_shared_kdtree import SharedKDTreeAutoGlosh

DATASETS = {
    'arrhythmia': 'dataset_new/arrhythmia_test.csv',
    'aloi':       'dataset_new/ALOI_test.csv',
    'aloi_nodup': 'dataset_new/ALOI_withoutdupl_norm.csv',
}
JF = 'new_datasets_results.json'


def load(path, limit=None):
    df = pd.read_csv(path)
    if limit is not None:
        df = df.iloc[:limit]
    if str(df.columns[0]).startswith('Unnamed') or df.columns[0] == '':
        df = df.drop(columns=df.columns[0])
    for col in ['outlier', 'id']:
        if col in df.columns:
            df = df.drop(columns=col)
    X = df.iloc[:, :-1].values.astype(np.float64)
    y = df.iloc[:, -1].values.astype(int)
    return X, y


def pn(scores, y):
    no = int(y.sum())
    return float(y[np.argsort(scores)[-no:]].sum() / no) if no else 0.0


def run_baseline(X, y):
    t0 = time.perf_counter()
    lam = compute_lambda(X, 'M4')[0]
    m = int(max(2, min(lam, len(X) - 1)))
    cl = hdbscan.HDBSCAN(algorithm='generic', alpha=1.0, approx_min_span_tree=False,
                         gen_min_span_tree=True, metric='euclidean',
                         min_cluster_size=m, min_samples=m).fit(X)
    scores = glosh_corrected(cl)
    return {'lam': int(lam), 'pn': round(pn(scores, y), 4), 'time': round(time.perf_counter() - t0, 4)}


P1 = SharedKDTreeAutoGlosh()
_P2 = None
_P3 = None


def _get_p2():
    global _P2
    if _P2 is None:
        from pipeline2_hnsw_fishdbc import HnswFishdbcAutoGlosh
        _P2 = HnswFishdbcAutoGlosh()
    return _P2


def _get_p3():
    global _P3
    if _P3 is None:
        from pipeline3_hnsw_sparse_hdbscan import HnswSparseHdbscanAutoGlosh
        _P3 = HnswSparseHdbscanAutoGlosh()
    return _P3


def _run_pipeline(pipeline, X, y):
    r = pipeline.run(X)
    return {'lam': r['lam'], 'pn': round(pn(r['scores'], y), 4), 'time': round(r['time'], 4)}


METHODS = {
    'baseline': lambda X, y: run_baseline(X, y),
    'p1': lambda X, y: _run_pipeline(P1, X, y),
    'p2': lambda X, y: _run_pipeline(_get_p2(), X, y),
    'p3': lambda X, y: _run_pipeline(_get_p3(), X, y),
}

# Load existing results
if os.path.exists(JF):
    res = json.loads(open(JF, encoding='utf-8').read().split(chr(0))[0])
else:
    res = {}

# Parse args: dataset names and method names
args = [a.lower() for a in sys.argv[1:]]
ds_filter = [a for a in args if a in DATASETS]
method_filter = [a for a in args if a in METHODS]

if not ds_filter:
    ds_filter = list(DATASETS.keys())
if not method_filter:
    method_filter = list(METHODS.keys())

for ds_name in ds_filter:
    csv_path = DATASETS[ds_name]
    print(f'\n=== {ds_name} ({csv_path}) ===', flush=True)
    limit = 15000 if ds_name == 'aloi_nodup' else None
    X, y = load(csv_path, limit=limit)
    n, dim, nout = len(X), X.shape[1], int(y.sum())
    print(f'  n={n}  dim={dim}  outliers={nout}', flush=True)

    if ds_name not in res:
        res[ds_name] = {'n': n, 'dim': dim, 'nout': nout}

    for method in method_filter:
        print(f'  running {method}...', end=' ', flush=True)
        try:
            r = METHODS[method](X, y)
            res[ds_name][method] = r
            print(f'λ={r["lam"]}  P@N={r["pn"]:.4f}  time={r["time"]:.4f}s', flush=True)
        except Exception as e:
            print(f'ERROR: {e}', flush=True)

json.dump(res, open(JF, 'w', encoding='utf-8'), indent=2)
print(f'\nSaved {JF}')
