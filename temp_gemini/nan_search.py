from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

def nan_search(
    X: np.ndarray,
    tree=None,
    max_r: int = 200,
) -> int:
    X = np.asarray(X, dtype=np.float64)
    n = len(X)

    if n < 2:
        return 1

    if tree is None:
        from sklearn.neighbors import KDTree
        tree = KDTree(X)

    k = min(max_r, n - 1)
    knn_all = tree.query(X, k=k + 1, return_distance=False)

    knn_indices = knn_all[:, 1:]

    nb = np.zeros(n, dtype=np.int64)
    prev_count = n

    for r in range(1, k + 1):
        r_th = knn_indices[:, r - 1]
        np.add.at(nb, r_th, 1)

        count = int(np.sum(nb == 0))

        if count == 0 or count == prev_count:
            return r

        prev_count = count

    warnings.warn(
        f"nan_search: λ not found within max_r={max_r} "
        f"(zero-RNN count={prev_count} at r={k}). "
        "Increase max_r or check for degenerate data.",
        RuntimeWarning,
        stacklevel=2,
    )
    return k

if __name__ == '__main__':
    import sys, importlib.util
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))

    spec = importlib.util.spec_from_file_location(
        'data_loader', Path(__file__).parent / 'data_loader.py'
    )
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)

    print(f"{'Dataset':<22} {'N':>6} {'dim':>5} {'λ':>5}")
    print('-' * 42)
    for name in ['STAMPS', 'PIMA', 'YEAST', 'BREASTW', 'VOWELS',
                 'HEPATITIS', 'CARDIO', 'CARDIOGRAPHY', 'LETTER', 'WPBC']:
        try:
            ds = dl.load_one(name)
            lam = nan_search(ds.X)
            print(f"{name:<22} {ds.X.shape[0]:>6} {ds.X.shape[1]:>5} {lam:>5}")
        except Exception as e:
            print(f"{name:<22}  ERROR: {e}")
