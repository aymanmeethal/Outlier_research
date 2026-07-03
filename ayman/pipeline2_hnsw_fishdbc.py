import time
import numpy as np
import hnswlib
from flexible_clustering import FISHDBC
from nne import hnsw_neighbors, reverse_plateau_lambda, nne_cap
from glosh_corrected import glosh_from_condensed


class HnswFishdbcAutoGlosh:
    def __init__(self, M=16, ef_construction=200, ef=100):
        self.M = M
        self.ef_construction = ef_construction
        self.ef = ef

    def run(self, X):
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        Xd = np.ascontiguousarray(X, dtype=np.float64)
        n, dim = Xf.shape
        t0 = time.perf_counter()
        index = hnswlib.Index(space='l2', dim=dim)
        index.init_index(max_elements=n, ef_construction=self.ef_construction, M=self.M)
        index.add_items(Xf, np.arange(n))
        index.set_ef(max(self.ef, nne_cap(n) + 1))
        neighbors = hnsw_neighbors(index, Xf, nne_cap(n))
        lam = max(2, reverse_plateau_lambda(neighbors))
        mpts = int(min(lam, n - 1))

        def dbatch(i, js):
            return np.sqrt(((Xd[np.asarray(js)] - Xd[i]) ** 2).sum(1))

        fish = FISHDBC(dbatch, min_samples=mpts, m=self.M, ef=self.ef, vectorized=True)
        fish.update(range(n))
        cond = fish.cluster(min_cluster_size=mpts)[3]
        scores = glosh_from_condensed(cond)
        elapsed = time.perf_counter() - t0
        return {'lam': int(lam), 'scores': scores, 'time': elapsed}
