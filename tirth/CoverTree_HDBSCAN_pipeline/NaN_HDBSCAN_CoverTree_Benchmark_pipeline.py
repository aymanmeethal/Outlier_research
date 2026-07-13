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

# Dataset mappings to their respective file directories and file base names
dataset_mapping = {
    'MVTec-AD zipper': ('real/CV_by_ViT/MVTec-AD_zipper', 'MVTec-AD_zipper'),
    'HEPATITIS': ('real/Classical/15_Hepatitis', '15_Hepatitis'),
    'LETTER': ('real/Classical/20_letter', '20_letter'),
    'PIMA': ('real/Classical/29_Pima', '29_Pima'),
    'STAMPS': ('real/Classical/37_Stamps', '37_Stamps'),
    'VERTEBRAL': ('real/Classical/39_vertebral', '39_vertebral'),
    'VOWELS': ('real/Classical/40_vowels', '40_vowels'),
    'WDBC': ('real/Classical/43_WDBC', '43_WDBC'),
    'WINE': ('real/Classical/45_wine', '45_wine'),
    'WPBC': ('real/Classical/46_WPBC', '46_WPBC'),
    'YEAST': ('real/Classical/47_yeast', '47_yeast'),
    'BREASTW': ('real/Classical/4_breastw', '4_breastw'),
    'CARDIO': ('real/Classical/6_cardio', '6_cardio'),
    'CARDIOTOCOGRAPHY': ('real/Classical/7_Cardiotocography', '7_Cardiotocography'),
    '20news 3': ('real/NLP_by_BERT/20news_3', '20news_3'),
    'Anisotropic': ('synthetic', 'anisotropic'),
    'Banana': ('synthetic', 'banana'),
    'Circular': ('synthetic', 'circular'),
}

def load_data(name, category):
    workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    base_dir = os.path.join(workspace_root, 'paper1_repo', 'paper1_repo', 'datasets')
    mapping = dataset_mapping.get(name)
    if not mapping:
        return None
    
    dir_name, file_base = mapping
    
    if name == 'ANNTHYROID':
        if category != 'real':
            return None
        path = os.path.join(workspace_root, dir_name, file_base)
    elif name in ['Anisotropic', 'Banana', 'Circular']:
        if category == 'real':
            return None # No mixed category for synthetic
        
        if category == 'global':
            filename = f"{name.lower()}_1.csv"
        elif category == 'cluster':
            filename = f"{name.lower()}_1.csv"
        elif category == 'local':
            if name == 'Anisotropic':
                filename = "anisotropic_8.csv"
            elif name == 'Banana':
                filename = "banana_4.csv"
            elif name == 'Circular':
                filename = "circular_7.csv"
        else:
            return None
        
        path = os.path.join(base_dir, 'synthetic', 'global' if category == 'global' else ('clumps' if category == 'cluster' else 'local'), filename)
    else:
        # Real or semi-synthetic datasets
        if category == 'real':
            path = os.path.join(base_dir, dir_name, f"{file_base}_test.csv")
        else:
            sub_folder = dir_name.replace('real/', '')
            path = os.path.join(base_dir, 'semi-synthetic', category, sub_folder, 'test.csv')
            
    if not os.path.exists(path):
        return None
    
    df = pd.read_csv(path)
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)
    return df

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
    
    print("Starting Multi-NaN HDBSCAN CoverTree Boruvka benchmarking...")
    for name in dataset_mapping.keys():
        print(f"Processing dataset: {name}")
        for cat in categories:
            df = load_data(name, cat)
            if df is None:
                continue
            
            X = df.iloc[:, :-1].values
            labels = df.iloc[:, -1].values
            
            row = {
                'Dataset': name,
                'Category': cat,
                'N_Samples': len(X)
            }
            
            for alg_name, alg_func in algorithms.items():
                start_time = time.time()
                # 1. Compute NNE
                nne = alg_func(X,algorithm='dual_tree')
                
                nne_time  = time.time() - start_time
                
                start_hdbscan = time.time()
                # 2. Run HDBSCAN GLOSH using NNE and local boruvka_covertree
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
                
            results.append(row)
            
    df_results = pd.DataFrame(results)
    
    # Save the benchmarks to CSV
    output_dir = os.path.dirname(os.path.realpath(__file__))
    csv_path = os.path.join(output_dir, 'NaN_HDBSCAN_CoverTree_benchmarks.csv')
    df_results.to_csv(csv_path, index=False)
    
    print("\n" + "="*50 + " NaN HDBSCAN CoverTree Boruvka Comparative Benchmarks Summary " + "="*50)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(df_results.to_string(index=False))
    print("="*144)
    print(f"Benchmarks saved to: {csv_path}")

if __name__ == "__main__":
    main()
