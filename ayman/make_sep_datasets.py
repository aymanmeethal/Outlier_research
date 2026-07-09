import numpy as np
from pathlib import Path
from sklearn.datasets import make_blobs

OUT = Path('test_datasets'); OUT.mkdir(exist_ok=True)
CONFIGS = [
    (10, 300, 5), (20, 500, 5), (50, 5000, 8), (200, 7000, 8),
    (30, 10000, 10), (60, 10000, 10), (100, 10000, 10),
    (300, 10000, 10), (500, 10000, 10),
]
RATIO = 0.05


def make(dim, rows, centers, seed=0):
    rng = np.random.RandomState(seed)
    n_out = max(5, int(round(rows * RATIO)))
    n_in = rows - n_out
    Xin, _ = make_blobs(n_samples=n_in, n_features=dim, centers=centers,
                        cluster_std=1.0, random_state=seed)
    lo, hi = Xin.min(0), Xin.max(0); span = hi - lo + 1e-9
    Xout = rng.uniform(lo - span, hi + span, size=(n_out, dim))
    X = np.vstack([Xin, Xout]).astype(np.float32)
    y = np.array([0] * n_in + [1] * n_out, dtype=int)
    idx = rng.permutation(len(y)); X, y = X[idx], y[idx]
    name = f'sep_{dim}d_{rows}n'
    np.savez(OUT / (name + '.npz'), X=X, y=y)
    return name, X.shape, int(y.sum())


for d, n, c in CONFIGS:
    nm, shp, no = make(d, n, c)
    print(f'{nm:16s} shape={shp} outliers={no}')
