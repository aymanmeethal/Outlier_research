import sys, json, time, os, warnings
from pathlib import Path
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

DDIR = Path(__file__).resolve().parent.parent / 'dataset_new' / 'df_to_consider'
JF = 'newdata_results.json'


def _std(fname):
    df = pd.read_csv(DDIR / fname)
    if str(df.columns[0]).startswith('Unnamed') or df.columns[0] == '':
        df = df.drop(columns=df.columns[0])
    return df.iloc[:, :-1].values.astype(np.float64), df.iloc[:, -1].values.astype(int)


def load_arrhythmia():
    return _std('arrhythmia_test.csv')


def load_aloi():
    return _std('ALOI_test.csv')


def load_aloi_nodup():
    df = pd.read_csv(DDIR / 'ALOI_withoutdupl_norm.csv', nrows=15000)
    y = df['class'].values.astype(int)
    drop = [c for c in df.columns if c in ('class', 'id', 'outlier') or str(c).startswith('Unnamed')]
    X = df.drop(columns=drop).values.astype(np.float64)
    return X, y


DATASETS = {'arrhythmia': load_arrhythmia, 'ALOI': load_aloi, 'ALOI_nodup': load_aloi_nodup}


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


P1 = SharedKDTreeAutoGlosh()
P2 = HnswFishdbcAutoGlosh()
P3 = HnswSparseHdbscanAutoGlosh()
P4 = HnswFastHdbscanAutoGlosh()


def run_method(method, X, y):
    if method == 'baseline':
        return baseline(X, y)
    r = {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P4}[method].run(X)
    return {'lam': r['lam'], 'pn': round(pn(r['scores'], y), 4), 'time': round(r['time'], 4)}


if __name__ == '__main__':
    methods = sys.argv[1:] or ['baseline', 'p1', 'p2', 'p3', 'p4']
    res = json.loads(open(JF, encoding='utf-8').read().split(chr(0))[0]) if os.path.exists(JF) else {}
    for name, loader in DATASETS.items():
        X, y = loader()
        res.setdefault(name, {'n': int(len(X)), 'dim': int(X.shape[1]), 'nout': int(y.sum())})
        for m in methods:
            res[name][m] = run_method(m, X, y)
            print("  %-12s %-9s lam=%d pn=%.4f time=%.2fs" % (name, m, res[name][m]['lam'], res[name][m]['pn'], res[name][m]['time']), flush=True)
        json.dump(res, open(JF, 'w', encoding='utf-8'), indent=2)
    print("saved", JF)
