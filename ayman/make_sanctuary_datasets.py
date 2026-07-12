import os
import numpy as np
from sklearn.datasets import make_blobs, fetch_openml


def plant_box(base, n_out, rng):
    n_in, d = base.shape
    out = rng.uniform(base.min(0), base.max(0), size=(n_out, d))
    X = np.vstack([base, out]).astype(np.float64)
    y = np.r_[np.zeros(n_in), np.ones(n_out)].astype(int)
    p = rng.permutation(len(X))
    return X[p], y[p]


def lowrank(ambient, n=10000, intrinsic=10, n_out=300, seed=0):
    rng = np.random.RandomState(seed)
    n_in = n - n_out
    Z, _ = make_blobs(n_samples=n_in, n_features=intrinsic, centers=8, cluster_std=1.0, random_state=seed)
    base = Z @ (rng.randn(intrinsic, ambient) / np.sqrt(intrinsic)) + 0.02 * rng.randn(n_in, ambient)
    return plant_box(base, n_out, rng)


def main():
    os.makedirs('test_datasets', exist_ok=True)
    for amb in [100, 500]:
        X, y = lowrank(amb)
        np.savez_compressed('test_datasets/lowrank_%dd_10000n.npz' % amb, X=X, y=y)
        print('lowrank_%dd_10000n.npz' % amb, X.shape, 'outliers', int(y.sum()))
    try:
        rng = np.random.RandomState(42)
        m = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
        Xm = m.data.astype(np.float64)[:9800]
        X, y = plant_box(Xm, 200, rng)
        np.savez_compressed('test_datasets/mnist_784d.npz', X=X, y=y)
        print('mnist_784d.npz', X.shape, 'outliers', int(y.sum()))
    except Exception as e:
        print('mnist_784d.npz SKIPPED (needs internet):', str(e)[:80])


if __name__ == '__main__':
    main()
