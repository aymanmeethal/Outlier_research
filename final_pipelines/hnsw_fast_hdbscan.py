import os
import sys
import time
from math import sqrt
import numpy as np
import hnswlib

# Add workspace paths to sys.path
workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fast_hdbscan_dir = os.path.join(workspace_root, 'fast_hdbscan')
if fast_hdbscan_dir not in sys.path:
    sys.path.insert(0, fast_hdbscan_dir)

import fast_hdbscan.hdbscan as fh

from collections import defaultdict

def glosh_from_condensed(raw_tree: np.ndarray) -> np.ndarray:
    n = int(raw_tree['parent'].min())

    children_of: dict[int, list[tuple[int, float, int]]] = defaultdict(list)
    for row in raw_tree:
        children_of[int(row['parent'])].append(
            (int(row['child']), float(row['lambda_val']), int(row['child_size']))
        )

    lambda_max_cache: dict[int, float] = {}

    def get_lambda_max(cid: int) -> float:
        if cid in lambda_max_cache:
            return lambda_max_cache[cid]
        rows = children_of.get(cid)
        if not rows:
            lambda_max_cache[cid] = 0.0
            return 0.0

        val = max(lv for _, lv, _ in rows)

        for child, lv, cs in rows:
            if cs > 1:
                val = max(val, get_lambda_max(child))
        lambda_max_cache[cid] = val
        return val

    all_clusters = (
        set(int(r['parent']) for r in raw_tree)
        | set(int(r['child']) for r in raw_tree if r['child_size'] > 1)
    )
    for cid in all_clusters:
        get_lambda_max(cid)

    glosh = np.zeros(n, dtype=np.float64)
    for row in raw_tree:
        if int(row['child_size']) != 1:
            continue
        pt  = int(row['child'])
        par = int(row['parent'])
        lv  = float(row['lambda_val'])
        lmax = lambda_max_cache.get(par, lv)
        if lmax > 0.0:
            glosh[pt] = max(0.0, (lmax - lv) / lmax)

    return glosh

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

def nan_reverse_plateau_start_hnsw(X, M=16, ef_construction=200, ef=100, metric='euclidean'):
    """
    HNSW implementation of NaN from Autoglosh NNE paper.
    Uses Reverse Neighbors only.
    Stopping condition of NaN algorithm 1 of NaN paper,
    and taking lambda as plateau start.
    
    Returns NNE value, HNSW index object, neighbor indices, and neighbor distances.
    """
    n = len(X)
    if n <= 1:
        return n, None, None, None
    
    Xf = np.ascontiguousarray(X, dtype=np.float32)
    dim = Xf.shape[1]
    
    # Map metric to hnswlib space (hnswlib supports 'l2', 'cosine', 'ip')
    space_map = {'euclidean': 'l2', 'l2': 'l2', 'cosine': 'cosine', 'ip': 'ip'}
    hnsw_space = space_map.get(metric.lower(), 'l2')

    
    # Construct HNSW Index
    index = hnswlib.Index(space=hnsw_space, dim=dim)
    index.init_index(max_elements=n, ef_construction=ef_construction, M=M)
    index.add_items(Xf, np.arange(n))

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
            index.set_ef(max(ef, K + 10))
            # knn_query returns the point itself as well, so we query K + 1
            lab, d2 = index.knn_query(Xf, k=K + 1)
            nn_list_K = lab[:, 1:].astype(np.int32)
            nn_dist_K = np.sqrt(np.maximum(d2[:, 1:], 0.0)).astype(np.float64)
            
        np.add.at(nb, nn_list_K[:, r - 1], 1)
            
        cnt_r = np.sum(nb == 0)

        if cnt_r != prev_cnt:
            prev_cnt = cnt_r
            plateau_start = r
            rep = 0
        else:
            rep += 1

        if cnt_r == 0:
            return r, index, nn_list_K, nn_dist_K
        
        if rep >= sqrt(max(1, r - rep)):
            return plateau_start, index, nn_list_K, nn_dist_K

    return plateau_start, index, nn_list_K, nn_dist_K


def derive_hdbscan_params(nne: int, n_samples: int, n_expected_clusters: int = None) -> dict:
    """
    Derive HDBSCAN parameters from NNE (Natural Neighbor Eigenvalue).

    Parameters
    ----------
    nne : int
        Natural Neighbor Eigenvalue — the scale at which mutual neighborhood
        consistency is achieved in the dataset.
    n_samples : int
        Total number of points in the dataset.
    n_expected_clusters : int, optional
        Number of known inlier cluster categories. If None, estimated
        from NNE as K_hat = n / nne.

    Returns
    -------
    dict with min_samples, min_cluster_size, k_hat_used
    """
    # --- min_samples ---
    # NNE is the natural scale for HDBSCAN core distance computation.
    # It is the smallest k at which the k-NN graph achieves mutual
    # neighborhood consistency, minimizing bias-variance in density estimation.
    min_samples = max(1, nne)

    # --- Estimate K if not provided ---
    # NNE approximates n/K (expected cluster mass ≈ natural neighborhood scale),
    # so K_hat = n / nne is the principled blind estimate.
    if n_expected_clusters is not None:
        k_hat = n_expected_clusters
    else:
        # Blind case: derive K from NNE
        # Clamp to [1, n] to avoid degenerate values
        safe_nne = max(1, nne)
        k_hat = max(1, int(round(n_samples / safe_nne)))

    # --- min_cluster_size ---
    # From the imbalance-robustness bound: min_cluster_size = max(n/4K, 2*nne)
    # - n/4K: tolerates 4:1 cluster size imbalance (see Proposition 3)
    # - 2*nne: non-degeneracy floor (see Proposition 2)
    #
    # In the blind case (k_hat = n/nne), n/4K = n/(4*n/nne) = nne/4,
    # so the floor 2*nne always wins. The formula is unified — no special
    # casing needed between known-K and blind modes.
    size_from_mass = int(n_samples / (4 * k_hat))
    size_floor     = 2 * nne
    min_cluster_size = max(size_from_mass, size_floor)

    return {
        "min_samples":       min_samples,
        "min_cluster_size":  min_cluster_size,
        "k_hat_used":        k_hat,
    }


def run_hnsw_fast_hdbscan_pipeline(X, labels=None, M=16, ef_construction=200, ef=100, metric='euclidean', n_expected_clusters=None):
    """
    Runs the pipeline using HNSW and fast_hdbscan:
    1. Runs NNE algorithm to obtain NNE value (plateau start) and HNSW KNN graph.
    2. Runs fast_hdbscan using the pre-built KNN graph, skipping pynndescent.
    3. Records times.
    
    Returns a dictionary with keys:
    - 'nne'
    - 'labels'
    - 'probabilities'
    - 'nne_time'
    - 'hdbscan_time'
    - 'total_time'
    """
    total_start = time.perf_counter()
    
    # 1. Run NNE (which pre-builds and returns the HNSW KNN graph)
    nne_start = time.perf_counter()
    nne, index, idx, dist = nan_reverse_plateau_start_hnsw(X, M=M, ef_construction=ef_construction, ef=ef, metric=metric)
    nne_time = time.perf_counter() - nne_start
    
    # 2. Run fast_hdbscan with the pre-built KNN graph
    hdbscan_start = time.perf_counter()
    params = derive_hdbscan_params(nne, len(X), n_expected_clusters=n_expected_clusters)
    
    # fast_hdbscan directly returns a tuple: (labels, probabilities, ...)
    result = fh.fast_hdbscan(
        X,
        min_cluster_size=params['min_cluster_size'],
        min_samples=params['min_samples'],
        metric=metric,
        algorithm='kruskal',
        precomputed_knn_indices=idx,
        precomputed_knn_distances=dist,
        return_trees=True
    )
    
    cluster_labels = result[0]
    probabilities = result[1]
    condensed_tree = result[3]
    
    rec = fh.to_numpy_rec_array(condensed_tree) if not isinstance(condensed_tree, np.ndarray) else condensed_tree
    scores = np.nan_to_num(glosh_from_condensed(rec), nan=0.0)
    
    hdbscan_time = time.perf_counter() - hdbscan_start
    
    p_n = None
    if labels is not None:
        p_n = precision_at_n(scores, labels)
        
    total_time = time.perf_counter() - total_start
    
    return {
        'nne': nne,
        'min_samples': params['min_samples'],
        'min_cluster_size': params['min_cluster_size'],
        'outlier_scores': scores,
        'labels': cluster_labels,
        'precision_at_n': p_n,
        'nne_time': nne_time,
        'hdbscan_time': hdbscan_time,
        'total_time': total_time
    }
