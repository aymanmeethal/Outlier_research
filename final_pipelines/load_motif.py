import os
import numpy as np
from collections import Counter


def load_motif_dataset(motif_dir=None, return_binary_outliers=True):
    """
    Loads the MOTIF pre-vectorized features dataset directly using NumPy.
    Reads X_train.dat (3095 x 2351 features) and y_train.dat (3095 malware family labels).
    No external dependencies (like ember or lief) required.
    Does NOT perform UMAP reduction.

    Parameters
    ----------
    motif_dir : str, optional
        Path to directory containing MOTIF dataset.
    return_binary_outliers : bool, default=True
        If True, converts raw family IDs into binary ground-truth outlier labels (1 for singleton
        malware families with count == 1, 0 for multi-sample inlier families), matching the MOTIF
        benchmark standard in `MOTIF/benchmarks/outliers.py`.
    """
    workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    if motif_dir is None:
        motif_dir = os.path.join(workspace_root, 'final_pipelines', 'motif_dataset', 'MOTIF', 'dataset')
        if not os.path.exists(os.path.join(motif_dir, 'X_train.dat')):
            motif_dir = os.path.join(workspace_root, 'final_pipelines', 'motif_dataset', 'MOTIF')

    if not os.path.exists(os.path.join(motif_dir, 'X_train.dat')):
        sub_dir = os.path.join(motif_dir, 'dataset')
        if os.path.exists(os.path.join(sub_dir, 'X_train.dat')):
            motif_dir = sub_dir
        else:
            raise FileNotFoundError(f"MOTIF dataset files (X_train.dat) not found at {motif_dir}")

    X_path = os.path.join(motif_dir, 'X_train.dat')
    y_path = os.path.join(motif_dir, 'y_train.dat')

    # Load binary features directly using NumPy memory-mapping
    y_raw = np.memmap(y_path, dtype=np.float32, mode='r')
    N = y_raw.shape[0]
    X_raw = np.memmap(X_path, dtype=np.float32, mode='r', shape=(N, 2351))

    X = np.array(X_raw, dtype=np.float64)
    y_families = np.array(y_raw, dtype=np.int64)

    if return_binary_outliers:
        counts = Counter(y_families)
        # Singleton malware families (count == 1) are ground-truth outliers (131 samples)
        y_binary = np.array([1 if counts[lbl] == 1 else 0 for lbl in y_families], dtype=np.int64)
        return X, y_binary

    return X, y_families


if __name__ == '__main__':
    X, y_bin = load_motif_dataset(return_binary_outliers=True)
    print(f"MOTIF dataset loaded: X shape={X.shape}, Binary Outliers count={np.sum(y_bin == 1)} / {len(y_bin)}")
