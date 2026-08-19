import os
import sys
import time
import numpy as np
from sklearn.neighbors import NearestNeighbors

# Add workspace paths to sys.path
workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
hdbscan_dir = os.path.join(workspace_root, 'Hdbscan_original')

if hdbscan_dir not in sys.path:
    sys.path.insert(0, hdbscan_dir)

import hdbscan

def run_algorithm_1(X, metric='euclidean'):
    """
    Implements the paper's Algorithm 1 NaN-Searching Algorithm (NNE).
    Uses KDTree to query k-neighbors in the loop.
    """
    n = len(X)
    if n <= 1:
        return n
    
    # Fit Nearest Neighbors on the entire dataset using kd_tree algorithm
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric=metric, algorithm='kd_tree').fit(X)
    
    r = 0
    K = 0
    indices_K = None
    nb = np.zeros(n, dtype=int)
    count = {0: n}
    
    while r < n - 1:
        r += 1
        if r > K:
            K = int(min(max(r, int(max(K, 4) * 2.0)), n - 1))
            _, indices_K = nbrs.kneighbors(X, n_neighbors=int(K + 1))
            
        indices_r = indices_K[:, :r + 1]
        mask = (indices_r == np.arange(n)[:, None])
        has_self = np.any(mask, axis=1)
        col_indices = np.argmax(mask, axis=1)
        col_indices = np.where(has_self, col_indices, r + 1)
        y_array = np.where(col_indices < r, indices_r[:, r], indices_r[:, r - 1])
        
        for y in y_array:
            nb[y] += 1
            
        cnt_r = np.sum(nb == 0)
        count[r] = cnt_r
        
        if cnt_r == 0 or cnt_r == count[r - 1]:
            break
        
    return r

def precision_at_n(scores, labels):
    """
    Calculate Precision@N score.
    """
    n_outliers = int(np.sum(labels == 1))
    if n_outliers == 0:
        return 0.0
    sorted_indices = np.argsort(scores)[::-1]
    top_n_indices = sorted_indices[:n_outliers]
    true_positives = np.sum(labels[top_n_indices] == 1)
    return true_positives / n_outliers

def run_autoglosh_nne_pipeline(X, labels=None, metric='euclidean'):
    """
    Runs the pipeline:
    1. Runs NNE algorithm 1 with KD-tree to get the NNE value.
    2. Runs generic HDBSCAN on the NNE value.
    3. Calculates GLOSH outlier scores and Precision@N (if labels are provided).
    4. Records times.
    
    Returns a dictionary with keys:
    - 'nne'
    - 'outlier_scores'
    - 'precision_at_n'
    - 'nne_time'
    - 'hdbscan_time'
    - 'total_time'
    """
    total_start = time.perf_counter()
    
    # 1. Run NNE
    nne_start = time.perf_counter()
    nne = run_algorithm_1(X, metric=metric)
    nne_time = time.perf_counter() - nne_start
    
    # 2. Run HDBSCAN
    hdbscan_start = time.perf_counter()
    min_pts = max(2, nne)
    
    clusterer = hdbscan.HDBSCAN(
        algorithm='generic',
        alpha=1.0,
        approx_min_span_tree=False,
        gen_min_span_tree=True,
        metric=metric,
        min_cluster_size=min_pts,
        min_samples=min_pts
    )
    clusterer.fit(X)
    scores = np.nan_to_num(clusterer.outlier_scores_, nan=0.0)
    hdbscan_time = time.perf_counter() - hdbscan_start
    
    # 3. Compute Precision@N score
    p_n = None
    if labels is not None:
        p_n = precision_at_n(scores, labels)
        
    total_time = time.perf_counter() - total_start
    
    return {
        'nne': nne,
        'min_samples': min_pts,
        'min_cluster_size': min_pts,
        'outlier_scores': scores,
        'labels': clusterer.labels_,
        'precision_at_n': p_n,
        'nne_time': nne_time,
        'hdbscan_time': hdbscan_time,
        'total_time': total_time
    }
