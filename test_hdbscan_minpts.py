import os
import sys
import numpy as np

workspace_root = os.path.dirname(os.path.abspath(__file__))
covertree_dir = os.path.join(workspace_root, 'CoverTree')
hdbscan_dir = os.path.join(workspace_root, 'Hdbscan_original')

if covertree_dir not in sys.path:
    sys.path.insert(0, covertree_dir)
if hdbscan_dir not in sys.path:
    sys.path.insert(0, hdbscan_dir)

from CoverTree import CoverTree
import hdbscan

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

def main():
    workspace_root = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(workspace_root, 'datasets', '20newsgroup_mpnet.npz')
    
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}. Generating it...")
        from final_pipelines.load_20newsgroup import load_20newsgroup_dataset
        X, y = load_20newsgroup_dataset(save_path=dataset_path)
    else:
        print(f"Loading dataset from {dataset_path}...")
        data = np.load(dataset_path)
        X = data['X'].astype(np.float64)
        y = data['y']
        
    n_samples = X.shape[0]
    n_outliers = int(np.sum(y == 1))
    n_inliers = int(np.sum(y == 0))
    
    print("=" * 80)
    print(f"Dataset Summary:")
    print(f"  Total samples (N): {n_samples}")
    print(f"  Inliers (y=0): {n_inliers}")
    print(f"  Outliers (y=1): {n_outliers}")
    print(f"  Embedding dimension: {X.shape[1]}")
    print("=" * 80)
    
    # Build CoverTree once using nan_reverse_plateau_start_covertree
    from final_pipelines.shared_covertreeDT import nan_reverse_plateau_start_covertree
    print("Building CoverTree for dataset...")
    nne_val, ct, idx, dist = nan_reverse_plateau_start_covertree(X, algorithm="dual_tree", metric='euclidean')
    print(f"CoverTree built! Auto NNE value was: {nne_val}")
    
    neighbors_param = None
    if idx is not None:
        neighbors_param = (np.ascontiguousarray(idx, dtype=np.intp), np.ascontiguousarray(dist, dtype=np.double))

    # Sweep min_pts values from 5 to 100 with focus on > 20
    min_pts_range = [5, 10, 15, 18, 20, 21, 22, 25, 30, 40, 50, 60, 70, 80, 100]
    
    results = []
    
    print(f"{'min_pts':<10} | {'Clusters':<10} | {'Noise Pts':<10} | {'Outliers in Noise':<20} | {'Precision@N':<12}")
    print("-" * 70)
    
    best_pn = -1.0
    best_min_pts = None
    
    for min_pts in min_pts_range:
        current_neighbors = neighbors_param
        if idx is not None and min_pts > idx.shape[1]:
            current_neighbors = None
            
        clusterer = hdbscan.HDBSCAN(
            algorithm='boruvka_covertree',
            alpha=1.0,
            approx_min_span_tree=False,
            gen_min_span_tree=True,
            metric='euclidean',
            min_cluster_size=min_pts,
            min_samples=min_pts,
            cover_tree=ct,
            cover_tree_query_algorithm='dual_tree',
            neighbors=current_neighbors
        )
        clusterer.fit(X)
        scores = np.nan_to_num(clusterer.outlier_scores_, nan=0.0)
        p_n = precision_at_n(scores, y)
        
        n_clusters = len(set(clusterer.labels_)) - (1 if -1 in clusterer.labels_ else 0)
        noise_pts = int(np.sum(clusterer.labels_ == -1))
        outliers_in_noise = int(np.sum((clusterer.labels_ == -1) & (y == 1)))
        
        results.append({
            'min_pts': min_pts,
            'n_clusters': n_clusters,
            'noise_pts': noise_pts,
            'outliers_in_noise': outliers_in_noise,
            'precision_at_n': p_n
        })
        
        highlight = " <=== (Above 20)" if min_pts > 20 and min_pts <= 25 else ""
        print(f"{min_pts:<10} | {n_clusters:<10} | {noise_pts:<10} | {outliers_in_noise}/{n_outliers:<18} | {p_n:.4f}{highlight}")
        
        if p_n > best_pn:
            best_pn = p_n
            best_min_pts = min_pts
            
    print("=" * 70)
    print(f"Optimal min_pts: {best_min_pts} with Precision@N = {best_pn:.4f}")
    print("=" * 70)

if __name__ == '__main__':
    main()
