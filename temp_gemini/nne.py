import numpy as np
from sklearn.neighbors import KDTree


def nne_cap(n):
    return int(min(n - 1, 60))


def kdtree_neighbors(X, K, tree=None):
    n = len(X)
    K = min(K, n - 1)
    if tree is None:
        tree = KDTree(X)
    _, idx = tree.query(X, k=K + 1)
    out = np.empty((n, K), dtype=np.int64)
    for i in range(n):
        row = idx[i][idx[i] != i]
        out[i] = row[:K]
    return out


def hnsw_neighbors(index, X, K):
    n = len(X)
    K = min(K, n - 1)
    labels, _ = index.knn_query(X, k=min(K + 1, n))
    out = np.empty((n, K), dtype=np.int64)
    for i in range(n):
        row = labels[i][labels[i] != i]
        out[i] = row[:K]
    return out


def reverse_plateau_lambda(neighbors):
    n, K = neighbors.shape
    nb = np.zeros(n, dtype=np.int64)
    prev = None
    plateau_start = 1
    rep = 0
    for r in range(1, K + 1):
        np.add.at(nb, neighbors[:, r - 1], 1)
        cnt = int((nb == 0).sum())
        if cnt != prev:
            prev = cnt
            plateau_start = r
            rep = 0
        else:
            rep += 1
        if cnt == 0:
            return r
        if rep >= np.sqrt(max(1, r - rep)):
            return plateau_start
    return plateau_start
