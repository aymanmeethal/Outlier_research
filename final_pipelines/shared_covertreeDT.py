import os
import sys
import time
from math import sqrt
import numpy as np

# Add workspace paths to sys.path
workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
covertree_dir = os.path.join(workspace_root, 'CoverTree')
hdbscan_dir = os.path.join(workspace_root, 'Hdbscan_original')

if covertree_dir not in sys.path:
    sys.path.insert(0, covertree_dir)
if hdbscan_dir not in sys.path:
    sys.path.insert(0, hdbscan_dir)

from CoverTree import CoverTree
import hdbscan

def nan_reverse_plateau_start_covertree(X, algorithm="dual_tree", metric='euclidean'):
    """
    python CoverTree implementation
    Nan from Autoglosh NNE paper.
    Uses Reverse Neighbors only.
    Stopping condition of NaN algorithm 1 of NaN paper,
    and taking lambda as plateau start.
    
    Returns NNE value, CoverTree object, neighbor indices, and neighbor distances.
    """
    n = len(X)
    if n <= 1:
        return n, None, None, None
    
    # Construct CoverTree
    ct = CoverTree.build(X, metric=metric)

    r = 0
    K = 0
    nn_list_K = None
    nn_dist_K = None
    nb = np.zeros(n, dtype=int)
    rep = 0
    prev_cnt = None
    plateau_start = 1
    
    while r < n - 1:
        r += 1
        if r > K:
            K = int(min(max(r, int(max(K, 4) * 2.0)), n - 1))
            nn_list_K, nn_dist_K = ct.find_all_k_nearest_neighbors(int(K), algorithm=algorithm)
            
        np.add.at(nb, nn_list_K[:, r - 1], 1)
            
        cnt_r = np.sum(nb == 0)

        if cnt_r != prev_cnt:
            prev_cnt = cnt_r
            plateau_start = r
            rep = 0
        else:
            rep += 1

        if cnt_r == 0:
            return r, ct, nn_list_K, nn_dist_K
        
        if rep >= sqrt(max(1, r - rep)):
            return plateau_start, ct, nn_list_K, nn_dist_K

    return plateau_start, ct, nn_list_K, nn_dist_K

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

def run_shared_covertree_pipeline(X, labels=None, query_algorithm="dual_tree", metric='euclidean'):
    """
    Runs the pipeline using a shared CoverTree:
    1. Runs NNE algorithm to obtain NNE value and CoverTree object.
    2. Runs HDBSCAN using boruvka_covertree algorithm and the pre-built CoverTree.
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
    
    # 1. Run NNE (which pre-builds and returns the CoverTree)
    nne_start = time.perf_counter()
    nne, ct, idx, dist = nan_reverse_plateau_start_covertree(X, algorithm=query_algorithm, metric=metric)
    nne_time = time.perf_counter() - nne_start
    
    # 2. Run HDBSCAN with the pre-built CoverTree
    hdbscan_start = time.perf_counter()
    min_pts = max(2, nne)
    
    neighbors_param = None
    if idx is not None:
        neighbors_param = (np.ascontiguousarray(idx, dtype=np.intp), np.ascontiguousarray(dist, dtype=np.double))
        
    clusterer = hdbscan.HDBSCAN(
        algorithm='boruvka_covertree',
        alpha=1.0,
        approx_min_span_tree=False,
        gen_min_span_tree=True,
        metric=metric,
        min_cluster_size=min_pts,
        min_samples=min_pts,
        cover_tree=ct,
        cover_tree_query_algorithm=query_algorithm,
        neighbors=neighbors_param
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
