import os
import sys
import pandas as pd
import numpy as np

# Add the parent directory and tirth directory to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from NaN_Algorithms import nan_early_term_count as nan_kd, nan_paper_algo2_final_allr as algo2_kd
from NaN_CoverTreeAlgorithms import nan_early_term_count as nan_cover, nan_paper_algo2_final_allr as algo2_cover

def main():
    csv_path = os.path.join("dataset_new", "df_to_consider", "diabetes.csv")
    print(f"Loading dataset: {csv_path}")
    df = pd.read_csv(csv_path, index_col=0)
    X = df.drop(columns=['class']).values
    
    print("----------------------------------------------------------------------")
    print("Verification 1: nan_early_term_count")
    print("----------------------------------------------------------------------")
    print("Running KD-Tree version...")
    import time
    start = time.perf_counter()
    r_kd = nan_kd(X)
    t_kd = time.perf_counter() - start
    print(f"KD-Tree R: {r_kd} (Time: {t_kd:.4f}s)")
    
    print("Running Cover-Tree version...")
    start = time.perf_counter()
    r_cover = nan_cover(X)
    t_cover = time.perf_counter() - start
    print(f"Cover-Tree R: {r_cover} (Time: {t_cover:.4f}s)")
    
    if r_kd == r_cover:
        print("SUCCESS: BOTH ALGORITHMS RETURNED THE EXACT SAME VALUE OF R!")
    else:
        print(f"FAILURE: VALUES DIFFER! KD-Tree R={r_kd}, Cover-Tree R={r_cover}")
        
    print("\n----------------------------------------------------------------------")
    print("Verification 2: nan_paper_algo2_final_allr")
    print("----------------------------------------------------------------------")
    print("Running KD-Tree version...")
    start = time.perf_counter()
    res_kd = algo2_kd(X)
    t_kd2 = time.perf_counter() - start
    print(f"KD-Tree result: {res_kd} (Time: {t_kd2:.4f}s)")
    
    print("Running Cover-Tree version...")
    start = time.perf_counter()
    res_cover = algo2_cover(X)
    t_cover2 = time.perf_counter() - start
    print(f"Cover-Tree result: {res_cover} (Time: {t_cover2:.4f}s)")
    
    if res_kd == res_cover:
        print("SUCCESS: BOTH ALGORITHMS RETURNED THE EXACT SAME RESULT!")
    else:
        print(f"FAILURE: VALUES DIFFER! KD-Tree={res_kd}, Cover-Tree={res_cover}")

if __name__ == "__main__":
    main()
