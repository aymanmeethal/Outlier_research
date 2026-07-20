import os
import sys
import time
from math import sqrt
import numpy as np
from sklearn.neighbors import KDTree

# Add local HDBSCAN to sys.path
workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
hdbscan_dir = os.path.join(workspace_root, 'Hdbscan_original')
if hdbscan_dir not in sys.path:
    sys.path.insert(0, hdbscan_dir)

import hdbscan

def nan_reverse_plateau_start_with_tree(X, metric='euclidean'):
    """
    Nan from Autoglosh NNE paper.
    Uses Reverse Neighbors only.
    Stopping condition of NaN algorithm 1 of NaN paper,
    and taking lambda as plateau start.
    
    Returns both the NNE value (plateau start) and the scikit-learn KDTree object.
    """
    n = len(X)
    if n <= 1:
        return n, None
    
    # Pre-build sklearn KDTree
    tree = KDTree(X, metric=metric)
    
    r = 0
    K = 0
    indices_K = None
    nb = np.zeros(n, dtype=int)
    rep = 0
    prev_cnt = None
    plateau_start = 1
    
    while r < n - 1:
        r += 1
        if r > K:
            K = int(min(max(r, int(max(K, 4) * 2.0)), n - 1))
            _, indices_K = tree.query(X, k=int(K + 1))
            
        indices_r = indices_K[:, :r + 1]
        mask = (indices_r == np.arange(n)[:, None])
        has_self = np.any(mask, axis=1)
        col_indices = np.argmax(mask, axis=1)
        col_indices = np.where(has_self, col_indices, r + 1)
        y_array = np.where(col_indices < r, indices_r[:, r], indices_r[:, r - 1])
        
        for y in y_array:
            nb[y] += 1
            
        cnt_r = np.sum(nb == 0)

        if cnt_r != prev_cnt:
            prev_cnt = cnt_r
            plateau_start = r
            rep = 0
        else:
            rep += 1

        if cnt_r == 0:
            return r, tree
        
        if rep >= sqrt(max(1, r - rep)):
            return plateau_start, tree

    return plateau_start, tree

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

def run_shared_kdtree_pipeline(X, labels=None, metric='euclidean'):
    """
    Runs the pipeline using a shared KDTree:
    1. Runs NNE algorithm to obtain NNE value and KDTree object.
    2. Runs HDBSCAN using boruvka_kdtree algorithm and the pre-built KDTree.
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
    
    # 1. Run NNE (which pre-builds and returns the KDTree)
    nne_start = time.perf_counter()
    nne, tree = nan_reverse_plateau_start_with_tree(X, metric=metric)
    nne_time = time.perf_counter() - nne_start
    
    # 2. Run HDBSCAN with the pre-built KDTree
    hdbscan_start = time.perf_counter()
    min_pts = max(2, nne)
    
    clusterer = hdbscan.HDBSCAN(
        algorithm='boruvka_kdtree',
        alpha=1.0,
        approx_min_span_tree=False,
        gen_min_span_tree=True,
        metric=metric,
        min_cluster_size=min_pts,
        min_samples=min_pts,
        kd_tree=tree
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
        'outlier_scores': scores,
        'precision_at_n': p_n,
        'nne_time': nne_time,
        'hdbscan_time': hdbscan_time,
        'total_time': total_time
    }
