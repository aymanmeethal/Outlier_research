import time
import numpy as np
import scipy.sparse as sp
import hnswlib
import fast_hdbscan.hdbscan as fh
from nne import reverse_plateau_lambda, nne_cap
from glosh_corrected import glosh_from_condensed


def _knn_graph(index, X, Knne, Kgraph):
    n = len(X)
    kq = min(Kgraph + 1, n)
    lab, d2 = index.knn_query(X, k=kq)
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
    return G, lam, mpts


def _fast_glosh(G, mpts):
    mst = fh.compute_minimum_spanning_tree(G, min_samples=mpts, metric='precomputed')
    e = np.asarray(mst[0] if isinstance(mst, tuple) else mst)
    link = fh.mst_to_linkage_tree(e[np.argsort(e[:, 2])])
    cond = fh.condense_tree(link, mpts)
    rec = fh.to_numpy_rec_array(cond) if not isinstance(cond, np.ndarray) else cond
    return glosh_from_condensed(rec)


class HnswFastHdbscanAutoGlosh:
    def __init__(self, M=16, ef_construction=200, ef=100, warmup=True):
        self.M = M
        self.ef_construction = ef_construction
        self.ef = ef
        if warmup:
            self._warmup()

    def _warmup(self):
        r = np.random.RandomState(0).rand(40, 5).astype(np.float32)
        idx = hnswlib.Index(space='l2', dim=5)
        idx.init_index(max_elements=40, ef_construction=50, M=8)
        idx.add_items(r, np.arange(40)); idx.set_ef(25)
        try:
            G, _, m = _knn_graph(idx, r, 6, 12)
            _fast_glosh(G, m)
        except Exception:
            pass

    def run(self, X):
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        n, dim = Xf.shape
        t0 = time.perf_counter()
        index = hnswlib.Index(space='l2', dim=dim)
        index.init_index(max_elements=n, ef_construction=self.ef_construction, M=self.M)
        index.add_items(Xf, np.arange(n))
        Knne = nne_cap(n)
        Kgraph = min(n - 1, Knne + 20)
        index.set_ef(max(self.ef, Kgraph + 10))
        G, lam, mpts = _knn_graph(index, Xf, Knne, Kgraph)
        scores = _fast_glosh(G, mpts)
        elapsed = time.perf_counter() - t0
        return {'lam': int(lam), 'scores': scores, 'time': elapsed}
