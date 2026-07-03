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
        index = hnswlib.Index(space='l2', dim=dim)
        index.init_index(max_elements=n, ef_construction=self.ef_construction, M=self.M)
        index.add_items(Xf, np.arange(n))
        Knne = nne_cap(n)
        Kgraph = min(n - 1, Knne + 20)
        kq = min(Kgraph + 1, n)
        index.set_ef(max(self.ef, kq + 10))
        lab, d2 = index.knn_query(Xf, k=kq)
        nb = np.empty((n, Knne), dtype=np.int64)
        for i in range(n):
            row = lab[i][lab[i] != i]
            nb[i] = row[:Knne]
        lam = max(2, reverse_plateau_lambda(nb))
        mpts = int(min(lam, n - 1))
        rows = np.repeat(np.arange(n), lab.shape[1])
        cols = lab.ravel()
        vals = np.sqrt(np.maximum(d2.ravel(), 0.0).astype(np.float64))
        keep = cols != rows
        G = sp.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(n, n))
        G = G.maximum(G.T)
        cl = hdbscan.HDBSCAN(metric='precomputed', min_cluster_size=mpts, min_samples=mpts).fit(G)
        scores = glosh_corrected(cl)
        elapsed = time.perf_counter() - t0
        return {'lam': int(lam), 'scores': scores, 'time': elapsed}
