import sys, json, os, gc, threading, warnings
import time as _time
from pathlib import Path
sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
import numpy as np
import psutil
import hdbscan
from load_any import load_any
from nan_bench import compute_lambda
from glosh_corrected import glosh_corrected
from pipeline1_shared_kdtree import SharedKDTreeAutoGlosh
from pipeline2_hnsw_fishdbc import HnswFishdbcAutoGlosh
from pipeline3_hnsw_sparse_hdbscan import HnswSparseHdbscanAutoGlosh
from pipeline4_hnsw_fasthdbscan import HnswFastHdbscanAutoGlosh
from pipeline5_covertree import CoverTreeAutoGlosh
from pipeline6_covertree_mlpack import CoverTreeMlpackAutoGlosh

HERE = Path(__file__).resolve().parent
DN = HERE.parent / 'dataset_new'
TD = HERE / 'test_datasets'
JF = HERE / 'test_results.json'
BASELINE_MAX_N = 20000
_PROC = psutil.Process()

MANIFEST = [
    ('stamps_9d',        DN / '37_Stamps.npz',        None),
    ('cardio_21d',       DN / '6_cardio_test.csv',    None),
    ('optdigits_64d',    DN / '26_optdigits.npz',     None),
    ('musk_166d',        DN / '25_musk.npz',          None),
    ('fraud_29d_10k',    DN / '13_fraud.npz',         10000),
    ('campaign_62d_10k', DN / '5_campaign.npz',       10000),
    ('synth_100d_10k',   TD / 'sep_100d_10000n.npz',  None),
    ('synth_300d_10k',   TD / 'sep_300d_10000n.npz',  None),
    ('synth_500d_10k',   TD / 'sep_500d_10000n.npz',  None),
]


def pn(s, y):
    no = int(y.sum())
    return float(y[np.argsort(s)[-no:]].sum() / no) if no else 0.0


def baseline(X, y):
    t0 = _time.perf_counter()
    lam = compute_lambda(X, 'M4')[0]                 # KD-tree #1: NNE neighbor search
    m = int(max(2, min(lam, len(X) - 1)))
    cl = hdbscan.HDBSCAN(algorithm='boruvka_kdtree', alpha=1.0, approx_min_span_tree=False,
                         gen_min_span_tree=True, metric='euclidean',
                         min_cluster_size=m, min_samples=m).fit(X)
    return {'lam': int(lam), 'pn': round(pn(glosh_corrected(cl), y), 4), 'time': round(_time.perf_counter() - t0, 4)}


P1, P2 = SharedKDTreeAutoGlosh(), HnswFishdbcAutoGlosh()
P3, P4 = HnswSparseHdbscanAutoGlosh(), HnswFastHdbscanAutoGlosh()
P5 = CoverTreeAutoGlosh()
P6 = CoverTreeMlpackAutoGlosh()


def run_method(m, X, y):
    if m == 'baseline':
        return baseline(X, y)
    r = {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P4, 'p5': P5, 'p6': P6}[m].run(X)
    out = {'lam': r['lam'], 'pn': round(pn(r['scores'], y), 4), 'time': round(r['time'], 4)}
    if r.get('mem_mb') is not None:
        out['mem_mb'] = r['mem_mb']
    return out


def run_with_mem(m, X, y):
    gc.collect()
    rss0 = _PROC.memory_info().rss
    peak = [rss0]; stop = [False]

    def poll():
        while not stop[0]:
            try:
                peak[0] = max(peak[0], _PROC.memory_info().rss)
            except Exception:
                pass
            _time.sleep(0.005)

    th = threading.Thread(target=poll, daemon=True); th.start()
    r = run_method(m, X, y)
    stop[0] = True; th.join()
    if isinstance(r, dict) and r.get('mem_mb') is None:
        r['mem_mb'] = round(max(0.0, (peak[0] - rss0) / 1e6), 1) if r.get('time') is not None else None
    return r


methods = [a for a in sys.argv[1:] if a in ('baseline', 'p1', 'p2', 'p3', 'p4', 'p5', 'p6')] or ['baseline', 'p1', 'p3', 'p4', 'p5', 'p6']
res = json.loads(open(JF, encoding='utf-8').read().split(chr(0))[0]) if os.path.exists(JF) else {}
rng = np.random.RandomState(0)
for name, path, nrows in MANIFEST:
    X, y = load_any(str(path))
    if nrows and len(X) > nrows:
        idx = rng.choice(len(X), size=nrows, replace=False)
        X, y = X[idx], y[idx]
    res.setdefault(name, {'n': int(len(X)), 'dim': int(X.shape[1]), 'nout': int(y.sum())})
    for m in methods:
        try:
            res[name][m] = run_with_mem(m, X, y)
        except Exception as e:
            res[name][m] = {'lam': None, 'pn': None, 'time': None, 'mem_mb': None, 'error': str(e)[:200]}
        r = res[name][m]
        print("  %-16s %-9s pn=%s t=%s mem=%sMB" % (name, m, r.get('pn'), r.get('time'), r.get('mem_mb')), flush=True)
    json.dump(res, open(JF, 'w', encoding='utf-8'), indent=2)
print('saved', JF)
