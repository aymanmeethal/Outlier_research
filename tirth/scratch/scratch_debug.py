import os
import sys
import pandas as pd
import numpy as np
from math import sqrt
from sklearn.neighbors import NearestNeighbors
sys.path.append('.')
from tirth.NaN_Algorithms import nan_early_term_count, nan_paper_algo2

dataset_mapping = {
    'BREASTW': ('real/Classical/4_breastw', '4_breastw'),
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

def test_fixed_algo(X):
    n = len(X)
    if n <= 1:
        return n
    
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean', algorithm='kd_tree').fit(X)
    
    vertexWithoutNeighbor = set(range(n))
    r = 1
    
    while len(vertexWithoutNeighbor) > 0:
        if r >= n:
            break
            
        _, indices_r = nbrs.kneighbors(X, n_neighbors=int(r + 1))
        mask = (indices_r == np.arange(n)[:, None])
        sorted_indices = np.argsort(mask, axis=1, kind='stable')
        nn_list_r = np.take_along_axis(indices_r, sorted_indices, axis=1)[:, :r]
            
        zeroNum_start = len(vertexWithoutNeighbor)
        to_remove = set()
        
        for x in vertexWithoutNeighbor:
            for y in nn_list_r[x]:
                if x in nn_list_r[y]:
                    to_remove.add(x)
                    to_remove.add(y)
                    break
                
        vertexWithoutNeighbor = vertexWithoutNeighbor.difference(to_remove)
        zeroNum_new = len(vertexWithoutNeighbor)
        
        if zeroNum_new == 0:
            return r
            
        if zeroNum_new < zeroNum_start:
            r += 1
        else:
            break
            
    if len(vertexWithoutNeighbor) > 0:
        weights = {}
        for x in vertexWithoutNeighbor:
            nbrs_x = nn_list_r[x]
            x_weights = []
            for i, y_i in enumerate(nbrs_x):
                rank_y_in_x = i + 1
                
                _, indices_y = nbrs.kneighbors(X[[y_i]], n_neighbors=n)
                row_y = indices_y[0]
                row_y = row_y[row_y != y_i]
                rank_x_in_y = np.where(row_y == x)[0][0] + 1
                
                w_y_x = max(rank_y_in_x, rank_x_in_y)
                # Cap at r + 1 to prevent tie-breaking inconsistencies
                w_y_x = max(w_y_x, r + 1)
                
                x_weights.append(w_y_x)
                
            weights[x] = min(x_weights)
            
        unique_weights = sorted(list(set(weights.values())))
        print(f"unique weights capped: {unique_weights}")
        k = len(unique_weights)
        
        lambd = unique_weights[-1] if k > 0 else r
        for i in range(k - 1):
            w_i = unique_weights[i]
            w_next = unique_weights[i + 1]
            if w_next - w_i > sqrt(w_i):
                lambd = w_i
                break
        return lambd
    else:
        return r

def main():
    datasets = ['BREASTW']
    for dname in datasets:
        print(f"--- Dataset: {dname} ---")
        df = load_data(dname, 'real')
        if df is None:
            print("Failed to load")
            continue
        X = df.iloc[:, :-1].values
        
        simple_r = nan_early_term_count(X)
        orig_r = nan_paper_algo2(X)
        fixed_r = test_fixed_algo(X)
        
        print(f"Simple term r   = {simple_r}")
        print(f"Original algo2 r= {orig_r}")
        print(f"Fixed algo2 r   = {fixed_r}")

if __name__ == '__main__':
    main()
