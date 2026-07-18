import os
import sys
import time
import numpy as np

# Add workspace paths to sys.path
workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tirth_dir = os.path.join(workspace_root, 'tirth')
hdbscan_dir = os.path.join(workspace_root, 'tirth', 'Hdbscan_original')
ayman_dir = os.path.join(workspace_root, 'ayman')

if tirth_dir not in sys.path:
    sys.path.insert(0, tirth_dir)
if hdbscan_dir not in sys.path:
    sys.path.insert(0, hdbscan_dir)
if ayman_dir not in sys.path:
    sys.path.insert(0, ayman_dir)

from CoverTree import CoverTree
from hdbscan._hdbscan_boruvka import CoverTreeBoruvkaAlgorithm
from hdbscan._hdbscan_linkage import label
from hdbscan._hdbscan_tree import condense_tree
from nne import reverse_plateau_lambda_adaptive
from glosh_corrected import glosh_from_condensed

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

def run_covertree_boruvka_tirth_pipeline(X, labels=None, query_algorithm="dual_tree"):
    """
    Runs the pipeline using Tirth's CoverTree and Boruvka algorithm:
    1. Builds Tirth's CoverTree.
    2. Runs NNE (reverse_plateau_lambda_adaptive) using CoverTree's batch KNN queries to get lam/mpts and precomputed neighbors.
    3. Runs CoverTreeBoruvkaAlgorithm using the precomputed neighbors to get MST.
    4. Computes GLOSH outlier scores from the MST.
    5. Returns metrics.
    """
    total_start = time.perf_counter()
    
    n = len(X)
    if n <= 1:
        return {
            'nne': n,
            'outlier_scores': np.zeros(n),
            'precision_at_n': 0.0 if labels is not None else None,
            'nne_time': 0.0,
            'hdbscan_time': 0.0,
            'total_time': time.perf_counter() - total_start
        }
        
    # 1. Build CoverTree
    nne_start = time.perf_counter()
    tree = CoverTree.build(X, metric='euclidean', shuffle=True)
    
    # 2. Run NNE with adaptive query
    lam, idx, dist = reverse_plateau_lambda_adaptive(
        lambda K: tree.find_all_k_nearest_neighbors(K, algorithm=query_algorithm),
        n
    )
    nne_time = time.perf_counter() - nne_start
    
    # 3. Run CoverTreeBoruvkaAlgorithm and GLOSH
    hdbscan_start = time.perf_counter()
    lam = max(2, lam)
    idx = np.ascontiguousarray(idx, dtype=np.intp)
    dist = np.ascontiguousarray(dist, dtype=np.double)
    mpts = int(min(lam, n - 1))
    
    alg = CoverTreeBoruvkaAlgorithm(
        tree,
        min_samples=mpts,
        metric='euclidean',
        alpha=1.0,
        approx_min_span_tree=False,
        neighbors=(idx, dist),
        cover_tree_query_algorithm=query_algorithm
    )
    
    mst = alg.spanning_tree()
    # Sort the MST by the distance column (index 2) as expected by single linkage (label)
    mst = mst[np.argsort(mst.T[2]), :]
    
    # Run the labeling, tree condensation, and glosh score calculation steps
    scores = glosh_from_condensed(condense_tree(label(mst), mpts))
    scores = np.nan_to_num(scores, nan=0.0)
    hdbscan_time = time.perf_counter() - hdbscan_start
    
    p_n = None
    if labels is not None:
        p_n = precision_at_n(scores, labels)
        
    total_time = time.perf_counter() - total_start
    
    return {
        'nne': lam,
        'outlier_scores': scores,
        'precision_at_n': p_n,
        'nne_time': nne_time,
        'hdbscan_time': hdbscan_time,
        'total_time': total_time
    }
