import os
import sys
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors

workspace_dir = r"e:\Research_paper\AutogloshNNE"
sys.path.append(workspace_dir)

from ASNN_Algo import load_data, asnn

def run_nans_standard(X):
    n = len(X)
    nbrs = NearestNeighbors(n_neighbors=n).fit(X)
    distances, indices = nbrs.kneighbors(X)
    
    r = 1
    nb = np.zeros(n, dtype=int)
    
    while True:
        for x in range(n):
            y = indices[x, r]
            nb[y] += 1
            
        cnt_r = np.sum(nb == 0)
        if cnt_r == 0:
            break
        r += 1
    return r

def run_nans_early_term(X):
    n = len(X)
    nbrs = NearestNeighbors(n_neighbors=n).fit(X)
    distances, indices = nbrs.kneighbors(X)
    
    r = 1
    nb = np.zeros(n, dtype=int)
    count = {0: n}
    
    while True:
        for x in range(n):
            y = indices[x, r]
            nb[y] += 1
            
        cnt_r = np.sum(nb == 0)
        count[r] = cnt_r
        
        if cnt_r == 0 or cnt_r == count[r - 1]:
            break
        r += 1
    return r

df = load_data('MVTec-AD zipper', 'real')
if df is not None:
    X = df.iloc[:, :-1].values
    print("MVTec-AD zipper:")
    print(f"Standard NaNS (cnt_r == 0): {run_nans_standard(X)}")
    print(f"NaNS with early termination: {run_nans_early_term(X)}")
    _, _, mu = asnn(X, alpha=0.5)
    print(f"ASNN mu: {mu}")

