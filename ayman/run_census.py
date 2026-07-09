import sys, json, time, os, warnings
sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import hdbscan
from nan_bench import compute_lambda
from glosh_corrected import glosh_corrected
from pipeline1_shared_kdtree import SharedKDTreeAutoGlosh
from pipeline2_hnsw_fishdbc import HnswFishdbcAutoGlosh
from pipeline3_hnsw_sparse_hdbscan import HnswSparseHdbscanAutoGlosh
from pipeline4_hnsw_fasthdbscan import HnswFastHdbscanAutoGlosh

CSV = 'census_10k.csv'
JF = 'census_results.json'


def load():
    df = pd.read_csv(CSV)
    if str(df.columns[0]).startswith('Unnamed') or df.columns[0] == '':
        df = df.drop(columns=df.columns[0])
    return df.iloc[:, :-1].values.astype(np.float64), df.iloc[:, -1].values.astype(int)


def pn(scores, y):
    no = int(y.sum())
    return float(y[np.argsort(scores)[-no:]].sum() / no) if no else 0.0


def baseline(X, y):
    t0 = time.perf_counter()
    lam = compute_lambda(X, 'M4')[0]
    m = int(max(2, min(lam, len(X) - 1)))
    cl = hdbscan.HDBSCAN(algorithm='generic', alpha=1.0, approx_min_span_tree=False,
                         gen_min_span_tree=True, metric='euclidean',
                         min_cluster_size=m, min_samples=m).fit(X)
    return {'lam': int(lam), 'pn': round(pn(glosh_corrected(cl), y), 4), 'time': round(time.perf_counter() - t0, 4)}


X, y = load()
res = json.loads(open(JF, encoding='utf-8').read().split(chr(0))[0]) if os.path.exists(JF) else {'n': int(len(X)), 'dim': int(X.shape[1]), 'nout': int(y.sum())}
for method in sys.argv[1:]:
    if method == 'baseline':
        res['baseline'] = baseline(X, y)
    elif method == 'p1':
        r = SharedKDTreeAutoGlosh().run(X)
        res['p1'] = {'lam': r['lam'], 'pn': round(pn(r['scores'], y), 4), 'time': round(r['time'], 4)}
    elif method == 'p2':
        r = HnswFishdbcAutoGlosh().run(X)
        res['p2'] = {'lam': r['lam'], 'pn': round(pn(r['scores'], y), 4), 'time': round(r['time'], 4)}
    elif method == 'p3':
        r = HnswSparseHdbscanAutoGlosh().run(X)
        res['p3'] = {'lam': r['lam'], 'pn': round(pn(r['scores'], y), 4), 'time': round(r['time'], 4)}
    elif method == 'p4':
        r = HnswFastHdbscanAutoGlosh().run(X)
        res['p4'] = {'lam': r['lam'], 'pn': round(pn(r['scores'], y), 4), 'time': round(r['time'], 4)}
    print(method, res.get(method), flush=True)
json.dump(res, open(JF, 'w', encoding='utf-8'), indent=2)
