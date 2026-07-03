import time
import numpy as np
import scipy.sparse as sp
import hnswlib
import hdbscan
from nne import reverse_plateau_lambda, nne_cap
from glosh_corrected import glosh_corrected


class HnswSparseHdbscanAutoGlosh:
    def __init__(self, M=16, ef_construction=200, ef=100):
        self.M = M
        self.ef_construction = ef_construction
        self.ef = ef

    def run(self, X):
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        n, dim = Xf.shape
        t0 = time.perf_counter()

        # Build HNSW index
        index = hnswlib.Index(space='l2', dim=dim)
        index.init_index(max_elements=n, ef_construction=self.ef_construction, M=self.M)
        index.add_items(Xf, np.arange(n))

        # Phase 1: NNE query (up to cap) to determine λ
        Knne = nne_cap(n)
        kq_nne = min(Knne + 1, n)
        index.set_ef(max(self.ef, kq_nne + 10))
        lab_nne, _ = index.knn_query(Xf, k=kq_nne)
        nb = np.empty((n, Knne), dtype=np.int64)
        for i in range(n):
            row = lab_nne[i][lab_nne[i] != i]
            nb[i] = row[:Knne]
        lam = max(2, reverse_plateau_lambda(nb))
        mpts = int(min(lam, n - 1))

        # Phase 2: graph query — must have >= mpts neighbors per point
        # for HDBSCAN(metric='precomputed') to compute valid core distances
        Kgraph = min(n - 1, max(Knne + 20, mpts + 10))
        kq = min(Kgraph + 1, n)
        index.set_ef(max(self.ef, kq + 10))
        lab, d2 = index.knn_query(Xf, k=kq)

        # Build symmetric sparse distance matrix
        rows_idx = np.repeat(np.arange(n), lab.shape[1])
        cols_idx = lab.ravel()
        vals = np.sqrt(np.maximum(d2.ravel(), 0.0).astype(np.float64))
        keep = cols_idx != rows_idx
        G = sp.csr_matrix((vals[keep], (rows_idx[keep], cols_idx[keep])), shape=(n, n))
        G = G.maximum(G.T)

        cl = hdbscan.HDBSCAN(metric='precomputed', min_cluster_size=mpts, min_samples=mpts).fit(G)
        scores = glosh_corrected(cl)
        elapsed = time.perf_counter() - t0
        return {'lam': int(lam), 'scores': scores, 'time': elapsed}
