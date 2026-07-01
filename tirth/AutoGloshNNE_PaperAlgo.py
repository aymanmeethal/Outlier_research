import sys
import os
import pandas as pd
import numpy as np
# pyrefly: ignore [missing-import]
import hdbscan
from sklearn.neighbors import NearestNeighbors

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

# Paper reported values for Auto-GLOSH-NNE (Table III)
paper_data = {
    'MVTec-AD zipper': {'G': 1.0, 'C': 1.0, 'L': 1.0, 'M': 0.41},
    'HEPATITIS': {'G': 1.0, 'C': 1.0, 'L': 1.0, 'M': 0.25},
    'LETTER': {'G': 1.0, 'C': 0.0, 'L': 0.75, 'M': 0.0},
    'PIMA': {'G': 1.0, 'C': 1.0, 'L': 1.0, 'M': 0.31},
    'STAMPS': {'G': 1.0, 'C': 1.0, 'L': 0.33, 'M': 0.18},
    'VERTEBRAL': {'G': 1.0, 'C': 1.0, 'L': 1.0, 'M': 0.27},
    'VOWELS': {'G': 1.0, 'C': 1.0, 'L': 1.0, 'M': 0.0},
    'WDBC': {'G': 1.0, 'C': 1.0, 'L': 1.0, 'M': 0.0},
    'WINE': {'G': 1.0, 'C': 1.0, 'L': 0.0, 'M': 0.25},
    'WPBC': {'G': 1.0, 'C': 1.0, 'L': 1.0, 'M': 0.31},
    'YEAST': {'G': 1.0, 'C': 0.2, 'L': 0.1, 'M': 0.36},
    'BREASTW': {'G': 1.0, 'C': 0.0, 'L': 0.0, 'M': 0.45},
    'CARDIO': {'G': 1.0, 'C': 0.82, 'L': 0.82, 'M': 0.17},
    'CARDIOTOCOGRAPHY': {'G': 1.0, 'C': 0.0, 'L': 0.81, 'M': 0.27},
    '20news 3': {'G': 1.0, 'C': 1.0, 'L': 1.0, 'M': 0.0},
    'Anisotropic': {'G': 1.0, 'C': 0.0, 'L': 0.62, 'M': None},
    'Banana': {'G': 1.0, 'C': 0.92, 'L': 1.0, 'M': None},
    'Circular': {'G': 0.95, 'C': 1.0, 'L': 0.46, 'M': None}
}

def load_data(name, category):
    base_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'ParameterFree-HDBSCAN-Outlier-Detection', 'datasets')
    mapping = dataset_mapping.get(name)
    if not mapping:
        return None
    
    dir_name, file_base = mapping
    
    if name in ['Anisotropic', 'Banana', 'Circular']:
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

def run_algorithm_1(df):
    """
    Implements the paper's Algorithm 1 NaN-Searching Algorithm (NNE).
    """
    X = df.iloc[:, :-1].values
    n = len(X)
    
    # Fit Nearest Neighbors on the entire dataset
    nbrs = NearestNeighbors(n_neighbors=n).fit(X)
    distances, indices = nbrs.kneighbors(X)
    
    r = 1
    nb = np.zeros(n, dtype=int)
    count = {0: n}
    
    while True:
        # Find the r-th neighbor y of x
        for x in range(n):
            y = indices[x, r]
            nb[y] += 1
            
        cnt_r = np.sum(nb == 0)
        count[r] = cnt_r
        
        if cnt_r == 0 or cnt_r == count[r - 1]:
            break
        
        r += 1
        
    return r

def run_hdbscan_glosh(df, nne):
    """
    Runs HDBSCAN with parameters based on NNE.
    """
    min_pts = max(2, nne)
    
    clusterer = hdbscan.HDBSCAN(
        algorithm='generic', alpha=1.0, approx_min_span_tree=False,
        gen_min_span_tree=True, metric='euclidean',
        min_cluster_size=min_pts, min_samples=min_pts
    )
    clusterer.fit(df.iloc[:, :-1])
    scores = np.nan_to_num(clusterer.outlier_scores_, nan=0.0)
    return scores

def precision_at_n(scores, labels):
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
    
    print("Starting AutoGloshNNE (Paper NNE Algo 1) benchmarking across all test datasets...")
    for name in dataset_mapping.keys():
        cat_results = {'Dataset': name}
        for cat in categories:
            df = load_data(name, cat)
            if df is None:
                cat_results[f"{cat}_NNE"] = '-'
                cat_results[f"{cat}_P@n"] = '-'
                continue
            
            # 1. Run paper NNE Algorithm 1
            nne = run_algorithm_1(df)
            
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
    
    # Rename columns
    df_results.rename(columns={
        'global_NNE': 'G_NNE', 'global_P@n': 'G_P@n',
        'cluster_NNE': 'C_NNE', 'cluster_P@n': 'C_P@n',
        'local_NNE': 'L_NNE', 'local_P@n': 'L_P@n',
        'real_NNE': 'M_NNE', 'real_P@n': 'M_P@n'
    }, inplace=True)
    
    # Add comparison columns
    cats_short = ['G', 'C', 'L', 'M']
    for cat in cats_short:
        paper_vals = []
        diff_vals = []
        
        col_our_p = f"{cat}_P@n"
        
        for idx, row in df_results.iterrows():
            dataset = row['Dataset']
            val_our = row[col_our_p]
            
            # Get paper value
            val_paper = paper_data.get(dataset, {}).get(cat, None)
            
            if val_paper is None or pd.isna(val_paper) or str(val_our) == '-':
                paper_vals.append('-')
                diff_vals.append('-')
            else:
                try:
                    our_f = float(val_our)
                    paper_f = float(val_paper)
                    diff = our_f - paper_f
                    paper_vals.append(f"{paper_f:.4f}")
                    diff_vals.append(f"{diff:+.4f}")
                except:
                    paper_vals.append('-')
                    diff_vals.append('-')
                    
        df_results[f"Paper_{cat}_P@n"] = paper_vals
        df_results[f"{cat}_diff"] = diff_vals
        
    # Reorder columns logically
    ordered_cols = ['Dataset']
    for cat in cats_short:
        ordered_cols.extend([f"{cat}_NNE", f"{cat}_P@n", f"Paper_{cat}_P@n", f"{cat}_diff"])
        
    df_final = df_results[ordered_cols]
    
    # Print the GCLM comparative benchmark results table
    print("\n" + "="*50 + " AutoGloshNNE Comparative Benchmarks (Paper NNE Algorithm 1) " + "="*50)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(df_final.to_string(index=False))
    print("="*160)
    
    # Save the benchmarks to CSV and TXT
    output_dir = os.path.dirname(os.path.realpath(__file__))
    df_final.to_csv(os.path.join(output_dir, 'AutoGloshNNE_PaperAlgo_benchmarks313.csv'), index=False)
    with open(os.path.join(output_dir, 'AutoGloshNNE_PaperAlgo_benchmarks313.txt'), 'w') as f:
        f.write(df_final.to_string(index=False))
    print(f"Benchmarks saved to AutoGloshNNE_PaperAlgo_benchmarks313.csv and AutoGloshNNE_PaperAlgo_benchmarks313.txt.")

if __name__ == "__main__":
    main()
