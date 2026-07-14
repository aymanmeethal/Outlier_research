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

from CoverTree import CoverTree
from covertree_dualtree_knn import all_knn_dualtree, flatten_tree
from hdbscan._hdbscan_boruvka import CoverTreeBoruvkaAlgorithm
from hdbscan._hdbscan_linkage import label
from hdbscan._hdbscan_tree import condense_tree
from nne import reverse_plateau_lambda_adaptive
from glosh_corrected import glosh_from_condensed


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
    tree = CoverTree.build(X, metric='euclidean', shuffle=True)
    flat = flatten_tree(tree)
    lam, idx, dist = reverse_plateau_lambda_adaptive(lambda K: all_knn_dualtree(flat, K), n)
    lam = max(2, lam)
    idx = np.ascontiguousarray(idx, dtype=np.intp)
    dist = np.ascontiguousarray(dist, dtype=np.double)
    mpts = int(min(lam, n - 1))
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
