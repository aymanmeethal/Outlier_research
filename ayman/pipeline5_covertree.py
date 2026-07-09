import time
import numpy as np
from CoverTree import CoverTree
from hdbscan._hdbscan_boruvka import CoverTreeBoruvkaAlgorithm
from hdbscan._hdbscan_linkage import label
from hdbscan._hdbscan_tree import condense_tree
from nne import reverse_plateau_lambda, nne_cap
from glosh_corrected import glosh_from_condensed


class CoverTreeAutoGlosh:
    def run(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        n = len(X)
        t0 = time.perf_counter()
        tree = CoverTree.build(X, metric='euclidean', shuffle=True)
        k = nne_cap(n)
        idx, _ = tree.find_all_k_nearest_neighbors(k=k)
        neighbors = np.ascontiguousarray(idx[:, :k], dtype=np.int64)
        lam = max(2, reverse_plateau_lambda(neighbors))
        mpts = int(min(lam, n - 1))
        alg = CoverTreeBoruvkaAlgorithm(X, min_samples=mpts, metric='euclidean',
                                        alpha=1.0, approx_min_span_tree=False)
        mst = alg.spanning_tree()
        mst = mst[np.argsort(mst.T[2]), :]
        slt = label(mst)
        cond = condense_tree(slt, mpts)
        scores = glosh_from_condensed(cond)
        elapsed = time.perf_counter() - t0
        return {'lam': int(lam), 'scores': scores, 'time': elapsed}
