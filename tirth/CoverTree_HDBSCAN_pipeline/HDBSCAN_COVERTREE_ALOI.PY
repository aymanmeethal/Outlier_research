import sys
import os
import time
import pandas as pd
import numpy as np
import warnings

# Suppress Cython/numpy version mismatch warning
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*CoverTree size changed.*")

# Set up sys.path to prioritize local directories
current_dir = os.path.dirname(os.path.realpath(__file__))
workspace_root = os.path.abspath(os.path.join(current_dir, "..", ".."))

tirth_dir = os.path.join(workspace_root, 'tirth')
hdbscan_parent_dir = os.path.join(tirth_dir, 'Hdbscan_original')
covertree_nan_dir = os.path.join(tirth_dir, 'covertree_NaN')

if tirth_dir not in sys.path:
    sys.path.insert(0, tirth_dir)
if hdbscan_parent_dir not in sys.path:
    sys.path.insert(0, hdbscan_parent_dir)
if covertree_nan_dir not in sys.path:
    sys.path.insert(0, covertree_nan_dir)

# Now import local hdbscan and algorithms
import hdbscan
from math import sqrt

from NaN_CoverTreeAlgorithms import (
    # nan_early_term_count_MLPACK,
    # nan_early_term_count_Py,
    # nan_paper_algo1_plateau_start_MLPACK,
    # nan_paper_algo1_plateau_start_Py,
    # nan_paper_algo2_final_allr_MLPACK,
    # nan_paper_algo2_final_allr_Py,
    nan_reverse_plateau_start_MLPACK,
    nan_reverse_plateau_start_Py,
)
def load_aloi():
    workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    path = os.path.join(workspace_root, 'dataset_new', 'df_to_consider', 'ALOI_test.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f"ALOI dataset not found at {path}")
    
    df = pd.read_csv(path)
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)
        
    X = df.iloc[:, :-1].values.astype(np.float64)
    labels = df.iloc[:, -1].values.astype(int)
    return X, labels

def run_hdbscan_glosh(X, nne):
    """
    Runs HDBSCAN with parameters based on NNE, using CoverTree Boruvka and euclidean distance.
    """
    min_pts = max(2, nne)
    clusterer = hdbscan.HDBSCAN(
        algorithm='boruvka_covertree', alpha=1.0, approx_min_span_tree=False,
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
    categories = ['global', 'cluster', 'local', 'real']
    results = []
    
    algorithms = {
        # 'SimpleTermination_MLPACK': nan_early_term_count_MLPACK,
        # 'SimpleTermination_Py': nan_early_term_count_Py,
        # 'Paper1_Plateau_MLPACK': nan_paper_algo1_plateau_start_MLPACK,
        # 'Paper1_Plateau_Py': nan_paper_algo1_plateau_start_Py,
        # 'Paper2_Final_AllR_MLPACK': nan_paper_algo2_final_allr_MLPACK,
        # 'Paper2_Final_AllR_Py': nan_paper_algo2_final_allr_Py,
        'Nan1_reverse_Plateau_Start_MLPACK': nan_reverse_plateau_start_MLPACK,
        'Nan1_reverse_Plateau_Start_Py': nan_reverse_plateau_start_Py,
    }
    
    print("Loading ALOI dataset...")
    X, labels = load_aloi()
    print(f"Dataset shape: {X.shape}")
    print(f"Total outliers: {np.sum(labels == 1)} out of {len(labels)} samples")
    
    results = []
    row = {
        'Dataset': 'ALOI',
        'Category': 'real',
        'N_Samples': len(X)
    }
    
    print("Running benchmarking algorithms on ALOI...")
    for alg_name, alg_func in algorithms.items():
        start_time = time.time()
        # 1. Compute NNE
        nne = alg_func(X,algorithm="dual_tree")
        
        nne_time = time.time() - start_time
        
        start_hdbscan = time.time()
        # 2. Run HDBSCAN GLOSH using NNE
        scores = run_hdbscan_glosh(X, nne)
        
        # 3. Compute Precision@N
        p_n = precision_at_n(scores, labels)
        
        hdbscan_time = time.time() - start_hdbscan
        
        total_time = time.time() - start_time
        
        # Save results for this algorithm
        row[f"{alg_name}_NNE"] = nne
        row[f"{alg_name}_P@n"] = f"{p_n:.4f}"
        row[f"{alg_name}_NNE_Time"] = f"{nne_time:.4f}s"
        row[f"{alg_name}_HDBSCAN_Time"] = f"{hdbscan_time:.4f}s"
        row[f"{alg_name}_Total_Time"] = f"{total_time:.4f}s"
        print(f" - {alg_name}: NNE={nne}, P@N={p_n:.4f}, NNE Time={nne_time:.4f}s, HDBSCAN Time={hdbscan_time:.4f}s, Total Time={total_time:.4f}s")
        
    results.append(row)
    df_results = pd.DataFrame(results)
    
    # Save the benchmarks to CSV
    output_dir = os.path.dirname(os.path.realpath(__file__))
    csv_path = os.path.join(output_dir, 'HDBSCAN_COVERTREE_ALOI.csv')
    df_results.to_csv(csv_path, index=False)
    
    print("\n" + "="*50 + " NaN HDBSCAN CoverTree Boruvka Comparative Benchmarks Summary " + "="*50)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(df_results.to_string(index=False))
    print("="*144)
    print(f"Benchmarks saved to: {csv_path}")

if __name__ == "__main__":
    main()
