import os
import sys
import json
import time
import threading
import numpy as np
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from mlpack import knn
from CoverTree import CoverTree
from hdbscan._hdbscan_boruvka import CoverTreeBoruvkaAlgorithm
from hdbscan._hdbscan_linkage import label
from hdbscan._hdbscan_tree import condense_tree
from nne import reverse_plateau_lambda, nne_cap
from glosh_corrected import glosh_from_condensed


def mlpack_neighbors(X, cap):
    n = len(X)
    out = knn(reference=X, k=cap + 1, tree_type='cover')
    lab = np.asarray(out['neighbors'])
    dst = np.asarray(out['distances'])
    if lab.shape[0] != n:
        lab = lab.T
        dst = dst.T
    idx = np.empty((n, cap), dtype=np.intp)
    dis = np.empty((n, cap), dtype=np.double)
    for i in range(n):
        mask = lab[i] != i
        ri = lab[i][mask][:cap]
        rd = dst[i][mask][:cap]
        if len(ri) < cap:
            ri = np.pad(ri, (0, cap - len(ri)), 'edge')
            rd = np.pad(rd, (0, cap - len(rd)), 'edge')
        idx[i] = ri
        dis[i] = rd
    return idx, dis


def main():
    xin, xout = sys.argv[1], sys.argv[2]
    X = np.ascontiguousarray(np.load(xin), dtype=np.float64)
    n = len(X)
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    peak = [rss0]
    stop = [False]

    def poll():
        while not stop[0]:
            try:
                peak[0] = max(peak[0], proc.memory_info().rss)
            except Exception:
                pass
            time.sleep(0.005)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    t0 = time.perf_counter()
    cap = nne_cap(n)
    idx, dist = mlpack_neighbors(X, cap)
    lam = max(2, reverse_plateau_lambda(idx[:, :cap]))
    mpts = int(min(lam, n - 1))
    tree = CoverTree.build(X, metric='euclidean', shuffle=True)
    alg = CoverTreeBoruvkaAlgorithm(tree, min_samples=mpts, metric='euclidean',
                                    alpha=1.0, approx_min_span_tree=False,
                                    neighbors=(idx, dist))
    mst = alg.spanning_tree()
    mst = mst[np.argsort(mst.T[2]), :]
    scores = glosh_from_condensed(condense_tree(label(mst), mpts))
    elapsed = time.perf_counter() - t0
    stop[0] = True
    th.join()
    np.save(xout, np.ascontiguousarray(scores, dtype=np.float64))
    print(json.dumps({'lam': int(lam), 'time': float(elapsed),
                      'mem_mb': round(max(0.0, (peak[0] - rss0) / 1e6), 1)}))


if __name__ == '__main__':
    main()
