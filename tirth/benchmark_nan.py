import os
import sys
import pandas as pd
import numpy as np
import time
sys.path.append('.')
from tirth.NaN_Algorithms import nan_paper_algo2, nan_paper_algo2_strict, nan_early_term_count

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
}

def load_data(name, category):
    base_dir = os.path.join('e:\\Research_paper\\Implementation\\Outlier_research', 'paper1_repo', 'paper1_repo', 'datasets')
    mapping = dataset_mapping.get(name)
    if not mapping:
        return None
    dir_name, file_base = mapping
    if category == 'real':
        path = os.path.join(base_dir, dir_name, f"{file_base}_test.csv")
    else:
        return None
    
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)
    return df

def main():
    datasets = ['WINE', 'BREASTW', 'HEPATITIS', 'PIMA']
    for dname in datasets:
        print(f"\n{'='*40}")
        print(f"Dataset: {dname}")
        df = load_data(dname, 'real')
        if df is None:
            print("Failed to load")
            continue
        X = df.iloc[:, :-1].values
        print(f"N_Samples = {len(X)}")
        
        t0 = time.time()
        orig_r = nan_paper_algo2(X)
        t_orig = time.time() - t0
        
        t0 = time.time()
        strict_r = nan_paper_algo2_strict(X)
        t_strict = time.time() - t0
        
        print(f"Original algo2: r={orig_r}, time={t_orig:.4f}s")
        print(f"Strict   algo2: r={strict_r}, time={t_strict:.4f}s")
        if orig_r != strict_r:
            print(f">>> Difference detected!")

if __name__ == '__main__':
    main()
