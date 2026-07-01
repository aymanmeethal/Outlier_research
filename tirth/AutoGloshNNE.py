import sys
import os
import pandas as pd
import numpy as np
import hdbscan

# Add natural_neighborhood_graph directory to sys.path to load NaturalNeighborhoodG
sys.path.append(os.path.join(os.path.dirname(os.path.realpath(__file__)), 'natural_neighborhood_graph'))
from natural_neighborhood_g import NaturalNeighborhoodG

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
    'Circular': ('synthetic', 'circular')
}

def load_data(name, category):
    base_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'ParameterFree-HDBSCAN-Outlier-Detection', 'datasets')
    mapping = dataset_mapping.get(name)
    if not mapping:
        return None
    
    dir_name, file_base = mapping
    
    if name in ['Anisotropic', 'Banana', 'Circular']:
        # Synthetic datasets: clumps is represented as category='cluster'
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
            # Semi-synthetic categories are: global, cluster, local
            sub_folder = dir_name.replace('real/', '')
            path = os.path.join(base_dir, 'semi-synthetic', category, sub_folder, 'test.csv')
            
    if not os.path.exists(path):
        return None
    
    df = pd.read_csv(path)
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)
    return df

def run_nan_algo(df):
    """
    Runs the existing Natural Neighbor algorithm on the dataset df to calculate NNE.
    """
    # Instantiate NaturalNeighborhoodG with df and max_mpts=120
    nan_g = NaturalNeighborhoodG(df, 120)
    nan_g.compute_naturalN_g()
    return nan_g.NaNE

def run_hdbscan_glosh(df, nne):
    """
    Runs HDBSCAN with parameters min_cluster_size and min_samples based on NNE.
    """
    # min_pts is NNE + 2, capped at minimum of 2
    min_pts = max(2, nne + 2)
    
    clusterer = hdbscan.HDBSCAN(
        algorithm='generic', alpha=1.0, approx_min_span_tree=False,
        gen_min_span_tree=True, metric='euclidean',
        min_cluster_size=min_pts, min_samples=min_pts
    )
    # Features are all columns except the last one (labels)
    clusterer.fit(df.iloc[:, :-1])
    scores = np.nan_to_num(clusterer.outlier_scores_, nan=0.0)
    return scores

def precision_at_n(scores, labels):
    """
    Calculates the Precision@n score, which is the proportion of true outliers
    among the top n ranked points (where n is the number of ground truth outliers).
    """
    n_outliers = int(np.sum(labels == 1))
    if n_outliers == 0:
        return 0.0
    sorted_indices = np.argsort(scores)[::-1]
    top_n_indices = sorted_indices[:n_outliers]
    true_positives = np.sum(labels.iloc[top_n_indices] == 1)
    return true_positives / n_outliers

def main():
    categories = ['global', 'cluster', 'local', 'real']
    results = []
    
    print("Starting AutoGloshNNE benchmarking across all test datasets...")
    for name in dataset_mapping.keys():
        cat_results = {'Dataset': name}
        for cat in categories:
            df = load_data(name, cat)
            if df is None:
                cat_results[f"{cat}_NNE"] = '-'
                cat_results[f"{cat}_P@n"] = '-'
                continue
            
            # 1. Run Natural Neighbor Algorithm to find NNE
            nne = run_nan_algo(df)
            
            # 2. Run HDBSCAN GLOSH using NNE
            scores = run_hdbscan_glosh(df, nne)
            
            # 3. Calculate Precision@n
            p_n = precision_at_n(scores, df.iloc[:, -1])
            
            cat_results[f"{cat}_NNE"] = nne
            cat_results[f"{cat}_P@n"] = f"{p_n:.4f}"
            
        results.append(cat_results)
        print(f"Finished dataset: {name}")

    # Generate results DataFrame
    df_results = pd.DataFrame(results)
    
    # Rename columns to GCLM matching format
    df_results.rename(columns={
        'global_NNE': 'G_NNE', 'global_P@n': 'G_P@n',
        'cluster_NNE': 'C_NNE', 'cluster_P@n': 'C_P@n',
        'local_NNE': 'L_NNE', 'local_P@n': 'L_P@n',
        'real_NNE': 'M_NNE', 'real_P@n': 'M_P@n'
    }, inplace=True)
    
    # Reorder columns
    col_order = ['Dataset', 'G_NNE', 'G_P@n', 'C_NNE', 'C_P@n', 'L_NNE', 'L_P@n', 'M_NNE', 'M_P@n']
    df_results = df_results[col_order]
    
    # Print the GCLM benchmark results table
    print("\n" + "="*50 + " AutoGloshNNE GCLM Benchmarks " + "="*50)
    print(df_results.to_string(index=False))
    print("="*130)
    
    # Save the benchmarks to a CSV file and a text file
    output_dir = os.path.dirname(os.path.realpath(__file__))
    df_results.to_csv(os.path.join(output_dir, 'AutoGloshNNE_benchmarks.csv'), index=False)
    with open(os.path.join(output_dir, 'AutoGloshNNE_benchmarks.txt'), 'w') as f:
        f.write(df_results.to_string(index=False))
    print(f"Benchmarks saved to AutoGloshNNE_benchmarks.csv and AutoGloshNNE_benchmarks.txt in the current directory.")

if __name__ == "__main__":
    main()
