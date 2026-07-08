import sys
import os
import time
import pandas as pd
import numpy as np
import hdbscan
from sklearn.neighbors import NearestNeighbors

# Ensure local imports work correctly
sys.path.append(os.path.dirname(os.path.realpath(__file__)))

from NaN_CoverTreeAlgorithms import (
    # nan_no_early_term,
    nan_early_term_count_MLPACK,
    nan_early_term_count_Py,
    # asnn,
    # asnn_early_term_current_lambda,
    # asnn_early_term_plateau_start,
    # nan_paper_algo1_current_lambda,
    nan_paper_algo1_plateau_start_MLPACK,
    nan_paper_algo1_plateau_start_Py,
    # nan_paper_algo2,
    # nan_paper_algo2_strict,
    # nan_paper_algo2_correct,
    nan_paper_algo2_final_allr_MLPACK,
    nan_paper_algo2_final_allr_Py,
    # nan_paper_algo2_final_rth,
    nan_reverse_plateau_start_MLPACK,
    nan_reverse_plateau_start_Py,
)

def load_annthyroid():
    workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    path = os.path.join(workspace_root, 'dataset_new', 'annthyroid_21feat_normalised.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f"Annthyroid dataset not found at {path}")
    
    df = pd.read_csv(path)
    
    # Select only the continuous columns for preprocessing
    continuous_cols = ['Dim_0', 'Dim_16', 'Dim_17', 'Dim_18', 'Dim_19', 'Dim_20']
    
    X = df[continuous_cols].values
    labels = df['class'].values
    return X, labels

def run_hdbscan_glosh(X, nne):
    min_pts = max(2, nne)
    clusterer = hdbscan.HDBSCAN(
        algorithm='generic', alpha=1.0, approx_min_span_tree=False,
        gen_min_span_tree=True, metric='euclidean',
        min_cluster_size=min_pts, min_samples=min_pts
    )
    clusterer.fit(X)
    scores = np.nan_to_num(clusterer.outlier_scores_, nan=0.0)
    return scores

def precision_at_n(scores, labels):
    n_outliers = int(np.sum(labels == 1))
    if n_outliers == 0:
        return 0.0
    sorted_indices = np.argsort(scores)[::-1]
    top_n_indices = sorted_indices[:n_outliers]
    true_positives = np.sum(labels[top_n_indices] == 1)
    return true_positives / n_outliers

def main():
    algorithms = {
        # 'NoTermination': nan_no_early_term,
        'SimpleTermination_MLPACK': nan_early_term_count_MLPACK,
        'SimpleTermination_Py': nan_early_term_count_Py,
        # 'ASNN': asnn,
        # 'ASNN_Current': asnn_early_term_current_lambda,
        # 'ASNN_Plateau': asnn_early_term_plateau_start,
        # 'Paper1_Current': nan_paper_algo1_current_lambda,
        'Paper1_Plateau_MLPACK': nan_paper_algo1_plateau_start_MLPACK,
        'Paper1_Plateau_Py': nan_paper_algo1_plateau_start_Py,
        # 'Paper2': nan_paper_algo2,
        # 'Paper2_Strict': nan_paper_algo2_strict,
        # 'Paper2_Correct': nan_paper_algo2_correct,
        'Paper2_Final_AllR_MLPACK': nan_paper_algo2_final_allr_MLPACK,
        'Paper2_Final_AllR_Py': nan_paper_algo2_final_allr_Py,
        # 'Paper2_Final_RTh': nan_paper_algo2_final_rth,
        'Nan1_reverse_Plateau_Start_MLPACK':nan_reverse_plateau_start_MLPACK,
        'Nan1_reverse_Plateau_Start_Py':nan_reverse_plateau_start_Py,
    }
    
    print("Loading preprocessed Annthyroid dataset (continuous columns only)...")
    X, labels = load_annthyroid()
    print(f"Dataset shape: {X.shape}")
    print(f"Total outliers: {np.sum(labels == 1)} out of {len(labels)} samples")
    
    results = []
    row = {
        'Dataset': 'ANNTHYROID_Continuous',
        'Category': 'real',
        'N_Samples': len(X)
    }
    
    print("Running benchmarking algorithms on preprocessed Annthyroid...")
    for alg_name, alg_func in algorithms.items():
        start_time = time.time()
        # 1. Compute NNE
        nne = alg_func(X)
        
        
        # 2. Run HDBSCAN GLOSH using NNE
        scores = run_hdbscan_glosh(X, nne)
        
        # 3. Compute Precision@N
        p_n = precision_at_n(scores, labels)

        hdbscan_time = time.time() - start_time
        # Save results for this algorithm
        row[f"{alg_name}_NNE"] = nne
        row[f"{alg_name}_P@n"] = f"{p_n:.4f}"
        row[f"{alg_name}_Time"] = f"{hdbscan_time:.4f}s"
        print(f" - {alg_name}: NNE={nne}, P@N={p_n:.4f}, Time={hdbscan_time:.4f}s")
        
    results.append(row)
    df_results = pd.DataFrame(results)
    
    # Save the benchmarks to CSV
    output_dir = os.path.dirname(os.path.realpath(__file__))
    csv_path = os.path.join(output_dir, 'NaN_HDBSCAN_benchmarks_CoverTree_annthyroid.csv')
    df_results.to_csv(csv_path, index=False)
    
    print("\n" + "="*50 + " Comparative Benchmarks Summary (Preprocessed Annthyroid) " + "="*50)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(df_results.to_string(index=False))
    print("="*144)
    print(f"Benchmarks saved to: {csv_path}")

if __name__ == "__main__":
    main()
