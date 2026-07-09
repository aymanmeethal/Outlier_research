import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA

SRC = Path('..')
OUT = Path('test_datasets')
OUT.mkdir(exist_ok=True)


def make(src, out_name, dim, nrows=None, seed=0):
    d = np.load(SRC / src)
    X = d['X'].astype(np.float64)
    y = d['y'].astype(int)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    Xn = X / norm
    Xr = PCA(n_components=dim, random_state=seed).fit_transform(Xn)
    if nrows and nrows < len(Xr):
        rng = np.random.RandomState(seed)
        out_idx = np.where(y == 1)[0]
        in_idx = np.where(y == 0)[0]
        keep_in = rng.choice(in_idx, size=nrows - len(out_idx), replace=False)
        idx = np.concatenate([out_idx, keep_in]); rng.shuffle(idx)
        Xr, y = Xr[idx], y[idx]
    np.savez(OUT / out_name, X=Xr.astype(np.float32), y=y.astype(int))
    return Xr.shape, int((y == 1).sum())


jobs = [
    ('agnews_0.npz', 'gap_100d_10k.npz', 100, None),
    ('amazon.npz',   'gap_200d_7k.npz',  200, 7000),
    ('yelp.npz',     'gap_300d_10k.npz', 300, None),
]
for src, out, dim, nr in jobs:
    shp, nout = make(src, out, dim, nr)
    print(f'{out:20s} shape={shp} outliers={nout}')
