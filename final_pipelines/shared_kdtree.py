import os
import sys
import time
from math import sqrt
import numpy as np
from sklearn.neighbors import KDTree

# Add local HDBSCAN to sys.path
workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
hdbscan_dir = os.path.join(workspace_root, 'tirth', 'Hdbscan_original')
if hdbscan_dir not in sys.path:
    sys.path.insert(0, hdbscan_dir)

import hdbscan

def nan_reverse_plateau_start_with_tree(X):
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
    tree = KDTree(X, metric='euclidean')
    
    r = 1
    nb = np.zeros(n, dtype=int)
    rep = 0
    prev_cnt = None
    plateau_start = 1
    
    while True:
        if r >= n:
            break
            
        _, indices_r = tree.query(X, k=int(r + 1))
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
        
        y_array = nn_list_r[:, r - 1]
        for y in y_array:
            nb[y] += 1
            
        cnt_r = np.sum(nb == 0)

        if cnt_r != prev_cnt:
            prev_cnt = cnt_r
            plateau_start = r
            rep = 0
        else:
            rep += 1

        if cnt_r == 0 :
            return r, tree
        
        if rep >= sqrt(max(1, r - rep)):
            return plateau_start, tree

        r += 1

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

def run_shared_kdtree_pipeline(X, labels=None):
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
    total_start = time.time()
    
    # 1. Run NNE (which pre-builds and returns the KDTree)
    nne_start = time.time()
    nne, tree = nan_reverse_plateau_start_with_tree(X)
    nne_time = time.time() - nne_start
    
    # 2. Run HDBSCAN with the pre-built KDTree
    hdbscan_start = time.time()
    min_pts = max(2, nne)
    
    clusterer = hdbscan.HDBSCAN(
        algorithm='boruvka_kdtree',
        alpha=1.0,
        approx_min_span_tree=False,
        gen_min_span_tree=True,
        metric='euclidean',
        min_cluster_size=min_pts,
        min_samples=min_pts,
        kd_tree=tree
    )
    clusterer.fit(X)
    scores = np.nan_to_num(clusterer.outlier_scores_, nan=0.0)
    hdbscan_time = time.time() - hdbscan_start
    
    # 3. Compute Precision@N score
    p_n = None
    if labels is not None:
        p_n = precision_at_n(scores, labels)
        
    total_time = time.time() - total_start
    
    return {
        'nne': nne,
        'outlier_scores': scores,
        'precision_at_n': p_n,
        'nne_time': nne_time,
        'hdbscan_time': hdbscan_time,
        'total_time': total_time
    }
