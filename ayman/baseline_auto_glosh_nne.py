from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from nan_search import nan_search
from glosh_corrected import glosh_corrected, sort_mst_with_tiebreak
from polar import polar

import hdbscan as _hdbscan

def run_baseline(
    X: np.ndarray,
    verbose: bool = False,
) -> dict:
    X = np.asarray(X, dtype=np.float64)
    timing: dict[str, float] = {}

    t0 = time.perf_counter()
    from sklearn.neighbors import KDTree
    tree_nn = KDTree(X)
    lam = nan_search(X, tree=tree_nn)
    timing['nan_search'] = time.perf_counter() - t0

    if verbose:
        print(f"  λ = {lam}  ({timing['nan_search']:.3f}s)")

    mpts = lam
    t0 = time.perf_counter()
    clusterer = _hdbscan.HDBSCAN(
        algorithm='generic',
        alpha=1.0,
        approx_min_span_tree=False,
        gen_min_span_tree=True,
        metric='euclidean',
        min_cluster_size=mpts,
        min_samples=mpts,
    )
    clusterer.fit(X)
    timing['hdbscan'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    glosh_scores = glosh_corrected(clusterer)
    timing['glosh'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    knee_thr, adj_thr, labels = polar(glosh_scores)
    timing['polar'] = time.perf_counter() - t0

    timing['total'] = sum(timing.values())

    if verbose:
        n_out_pred = int(labels.sum())
        print(f"  GLOSH: [{glosh_scores.min():.4f}, {glosh_scores.max():.4f}]  "
              f"nonzero={np.sum(glosh_scores > 0)}/{len(glosh_scores)}")
        print(f"  POLAR adj_thr={adj_thr:.4f}  predicted={n_out_pred} outliers")
        print(f"  Timing: nan_search={timing['nan_search']:.3f}s  "
              f"hdbscan={timing['hdbscan']:.3f}s  "
              f"glosh={timing['glosh']:.3f}s  "
              f"total={timing['total']:.3f}s")

    return {
        'glosh_scores':    glosh_scores,
        'labels':          labels,
        'lambda_used':     lam,
        'minpts':          mpts,
        'knee_threshold':  knee_thr,
        'adj_threshold':   adj_thr,
        'timing':          timing,
    }

def precision_at_n(glosh_scores: np.ndarray, y: np.ndarray) -> float:
    n_out = int(y.sum())
    if n_out == 0:
        return 0.0
    top_n = np.argsort(glosh_scores)[-n_out:]
    return float(np.sum(y[top_n]) / n_out)

if __name__ == '__main__':
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        'data_loader', _HERE / 'data_loader.py'
    )
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)

    print("=" * 60)
    print("Auto-GLOSH-NNE Baseline — PIMA end-to-end")
    print("=" * 60)
    pima = dl.load_one('PIMA')
    X, y = pima.X, pima.y
    print(f"  Dataset: {pima.name}  N={len(y)}  dim={pima.dim}  #outliers={int(y.sum())}")

    result = run_baseline(X, verbose=True)

    lam  = result['lambda_used']
    p_n  = precision_at_n(result['glosh_scores'], y)
    n_out = int(y.sum())
    tp   = int(np.sum((result['labels'] == 1) & (y == 1)))
    fp   = int(np.sum((result['labels'] == 1) & (y == 0)))
    fn   = int(np.sum((result['labels'] == 0) & (y == 1)))

    print(f"\n  RESULTS:")
    print(f"    λ (NNE)       = {lam}")
    print(f"    mpts = mclSize = {result['minpts']}")
    print(f"    Precision@{n_out}   = {p_n:.4f}")
    print(f"    POLAR labels   = {int(result['labels'].sum())} outliers  "
          f"TP={tp}  FP={fp}  FN={fn}")
    if (tp + fp) > 0:
        print(f"    Precision={tp/(tp+fp):.3f}  Recall={tp/(tp+fn):.3f}")

    print("\n" + "=" * 60)
    print("All 15 datasets — Precision@n summary")
    print("=" * 60)
    hdr = f"{'Dataset':<22} {'N':>6} {'d':>5} {'λ':>4} {'P@n':>6} {'time(s)':>8}"
    print(hdr)
    print('-' * len(hdr))

    prev_regime = None
    for ds in dl.load_all():
        if prev_regime and ds.regime != prev_regime:
            print()
        res = run_baseline(ds.X)
        p = precision_at_n(res['glosh_scores'], ds.y)
        print(f"{ds.name:<22} {ds.X.shape[0]:>6} {ds.dim:>5} "
              f"{res['lambda_used']:>4} {p:>6.4f} {res['timing']['total']:>8.2f}")
        prev_regime = ds.regime
