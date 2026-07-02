import sys, time, warnings
sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
import numpy as np
from sklearn.neighbors import NearestNeighbors
import hdbscan
from glosh_corrected import glosh_corrected


def fit_nn(X):
    return NearestNeighbors(algorithm='kd_tree', metric='euclidean').fit(X)


class IncNbr:
    def __init__(self, X, nn):
        self.X = X; self.n = len(X); self.nn = nn; self.K = 0; self.idx = None
    def _grow(self, k):
        k = min(k, self.n - 1)
        if k <= self.K:
            return
        K = min(max(k, self.K * 2, 8), self.n - 1)
        _, idx = self.nn.kneighbors(self.X, n_neighbors=min(K + 1, self.n))
        clean = np.empty((self.n, K), dtype=np.int64)
        for i in range(self.n):
            row = idx[i][idx[i] != i]
            clean[i] = row[:K]
        self.idx = clean; self.K = K
    def rth(self, r):
        self._grow(r)
        return self.idx[:, r - 1]
    def first_r(self, r):
        self._grow(r)
        return self.idx[:, :r]


def reverse_counts(inc, max_r):
    n = inc.n; nb = np.zeros(n, np.int64); out = []
    for r in range(1, max_r + 1):
        np.add.at(nb, inc.rth(r), 1)
        out.append(int((nb == 0).sum()))
    return out


def mutual_counts(inc, max_r):
    n = inc.n; inc._grow(max_r)
    rank = np.full((n, n), n + 1, np.int32)
    K = inc.K
    rows = np.repeat(np.arange(n), K)
    rank[rows, inc.idx.ravel()] = np.tile(np.arange(1, K + 1, dtype=np.int32), n)
    out = []
    for r in range(1, max_r + 1):
        M = rank <= r
        out.append(int(((M & M.T).sum(1) == 0).sum()))
    return out


def stop_first_repeat(counts):
    prev = None
    for r, c in enumerate(counts, 1):
        if c == 0:
            return r
        if prev is not None and c == prev:
            return r
        prev = c
    return len(counts)


def stop_enan(counts):
    prev = None
    for r, c in enumerate(counts, 1):
        if prev is not None and c == prev:
            return r - 1
        prev = c
    return len(counts)


def stop_slack(counts, mode):
    prev = None; ps = 1; rep = 0
    for r, c in enumerate(counts, 1):
        if c != prev:
            prev = c; ps = r; rep = 0
        else:
            rep += 1
        if c == 0:
            return r
        if rep >= np.sqrt(max(1, r - rep)):
            return ps if mode == 'plateau' else r
    return ps if mode == 'plateau' else len(counts)


def algo2_paper(X):
    n = len(X)
    if n <= 1:
        return n
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean', algorithm='kd_tree').fit(X)
    residual = set(range(n))
    r = 1
    nn_list_r = None
    while len(residual) > 0:
        if r >= n:
            break
        _, idx = nbrs.kneighbors(X, n_neighbors=int(r + 1))
        mask = (idx == np.arange(n)[:, None])
        order = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(idx, order, axis=1)[:, :r]
        start = len(residual)
        remove = set()
        for x in residual:
            for y in nn_list_r[x]:
                if x in nn_list_r[y]:
                    remove.add(x); remove.add(y); break
        residual = residual.difference(remove)
        cur = len(residual)
        if cur == 0:
            return r
        if cur < start:
            r += 1
        else:
            break
    if len(residual) > 0:
        weights = {}
        for x in residual:
            ws = []
            for i, y in enumerate(nn_list_r[x]):
                rank_y_in_x = i + 1
                _, iy = nbrs.kneighbors(X[[y]], n_neighbors=n)
                row = iy[0]; row = row[row != y]
                rank_x_in_y = int(np.where(row == x)[0][0]) + 1
                w = max(rank_y_in_x, rank_x_in_y)
                w = max(w, r + 1)
                ws.append(w)
            weights[x] = min(ws)
        uw = sorted(set(weights.values()))
        k = len(uw)
        lam = uw[-1] if k > 0 else r
        for i in range(k - 1):
            if uw[i + 1] - uw[i] > np.sqrt(uw[i]):
                lam = uw[i]; break
        return int(lam)
    return r


def compute_lambda(X, model):
    n = len(X); cap = min(n - 1, 60)
    nn = fit_nn(X)
    t0 = time.perf_counter()
    inc = IncNbr(X, nn)
    if model == 'M4':
        lam = stop_first_repeat(reverse_counts(inc, cap))
    elif model == 'rev_plateau':
        lam = stop_slack(reverse_counts(inc, cap), 'plateau')
    elif model == 'rev_current':
        lam = stop_slack(reverse_counts(inc, cap), 'current')
    elif model == 'mut_plateau':
        lam = stop_slack(mutual_counts(inc, cap), 'plateau')
    elif model == 'mut_current':
        lam = stop_slack(mutual_counts(inc, cap), 'current')
    elif model == 'enan':
        lam = stop_enan(reverse_counts(inc, cap))
    elif model == 'algo2':
        lam = algo2_paper(X)
    t = time.perf_counter() - t0
    return int(max(2, lam)), t * 1000.0


def hdbscan_pn(X, y, lam):
    m = int(max(2, min(lam, len(X) - 1)))
    c = hdbscan.HDBSCAN(algorithm='generic', alpha=1.0, approx_min_span_tree=False,
                        gen_min_span_tree=True, metric='euclidean',
                        min_cluster_size=m, min_samples=m).fit(X)
    s = glosh_corrected(c)
    nout = int(y.sum())
    if nout == 0:
        return 0.0
    return float(y[np.argsort(s)[-nout:]].sum() / nout)


def knn_pn(X, y, lam):
    k = int(max(1, min(lam, len(X) - 1)))
    nn = NearestNeighbors(algorithm='kd_tree', metric='euclidean').fit(X)
    d, _ = nn.kneighbors(X, n_neighbors=k + 1)
    score = d[:, -1]
    nout = int(y.sum())
    if nout == 0:
        return 0.0
    return float(y[np.argsort(score)[-nout:]].sum() / nout)


MODELS = ['M4', 'enan', 'rev_current', 'mut_current', 'rev_plateau', 'mut_plateau', 'algo2']
