import time
import numpy as np
from sklearn.neighbors import KDTree
from hdbscan._hdbscan_boruvka import KDTreeBoruvkaAlgorithm
from hdbscan._hdbscan_linkage import label
from hdbscan._hdbscan_tree import condense_tree
from nne import kdtree_neighbors, reverse_plateau_lambda_adaptive
from glosh_corrected import glosh_from_condensed


class SharedKDTreeAutoGlosh:
    def __init__(self, leaf_size=40):
        self.leaf_size = leaf_size

    def run(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        n = len(X)
        t0 = time.perf_counter()
        tree = KDTree(X, leaf_size=self.leaf_size)
        lam, _, _ = reverse_plateau_lambda_adaptive(
            lambda K: (kdtree_neighbors(X, K, tree=tree), None), n)
        lam = max(2, lam)
        mpts = int(min(lam, n - 1))
        alg = KDTreeBoruvkaAlgorithm(tree, min_samples=mpts, metric='euclidean',
                                     leaf_size=self.leaf_size, alpha=1.0)
        mst = alg.spanning_tree()
        mst = mst[np.argsort(mst.T[2]), :]
        slt = label(mst)
        cond = condense_tree(slt, mpts)
        scores = glosh_from_condensed(cond)
        elapsed = time.perf_counter() - t0
        return {'lam': int(lam), 'scores': scores, 'time': elapsed}
