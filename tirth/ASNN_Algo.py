import sys
import os
import time
import pandas as pd
import numpy as np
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

def asnn(X, alpha=0.5):
    """
    Implements the ASNN (Accelerated Search for Natural Neighbors) Algorithm 2
    from the paper "Searching natural neighbors in an accelerated way".
    
    Parameters:
    -----------
    X : numpy.ndarray of shape (n_samples, n_features)
        The dataset.
    alpha : float, optional (default=0.5)
        The coefficient used to determine the density threshold tau.
        
    Returns:
    --------
    NaN : list of sets
        NaN[i] is the set of indices representing the natural neighbors of point i.
    nb : list of ints
        nb[i] is the number of reverse nearest neighbors of point i at round mu.
    mu : int
        The natural neighbor eigenvalue (NaNE) for the dataset.
    """
    n = len(X)
    if n == 0:
        return [], [], 0
    if n == 1:
        return [{0}], [1], 1

    # Step 3-4: Build tree and find 1-nearest neighbors for all points
    # (Excluding the query point itself, so we query n_neighbors=2)
    nbrs = NearestNeighbors(n_neighbors=min(2, n), metric='euclidean').fit(X)
    dists, indices = nbrs.kneighbors(X)
    
    # NN_1[i] is the 1-nearest neighbor of i, dists[i, 1] is the distance to it
    # Note: indices[:, 0] is the point itself (dist = 0), indices[:, 1] is NN_1
    nn_1 = indices[:, 1]
    nn_1_dists = dists[:, 1]
    
    # Step 5: Determine remote radius rd
    rd = np.max(nn_1_dists)
    
    # Step 6-8: Find region neighbors RN(x_i) by Definition 5
    # Using radius_neighbors on the NearestNeighbors object
    rn_indices = nbrs.radius_neighbors(X, radius=rd, return_distance=False)
    
    # Step 9: Compute density threshold tau
    # |RN(x_i)| is the number of neighbors within rd (inclusive of the point itself)
    rn_sizes = np.array([len(rn) for rn in rn_indices])
    tau = alpha * np.mean(rn_sizes)
    
    # Step 10-15: Identify remote points (RP) and remote region neighbors (RRP)
    rp_mask = rn_sizes < tau
    RP = set(np.where(rp_mask)[0])
    
    # RRP is the union of RN(x_i) for all x_i in RP
    RRP = set()
    for i in RP:
        RRP.update(rn_indices[i])
        
    # If no remote points are found (which is rare but possible),
    # then ASNN falls back to the global stable state on the whole dataset.
    if len(RP) == 0:
        RP = set(range(n))
        RRP = set(range(n))
        
    # We start searching from r = 1 (to be complete and handle r=1 cases safely).
    # Since the 1-nearest neighbor of each point in RRP is already known,
    # we check r = 1 first.
    Nrp = {nn_1[i] for i in RRP}
    InS = RP.intersection(Nrp)
    RP = RP.difference(InS)
    
    if len(RP) == 0:
        mu = 1
    else:
        r = 2
        while True:
            if r >= n:
                mu = n - 1
                break
            
            # Find the r-th nearest neighbor of each point in RRP.
            RRP_list = list(RRP)
            
            # Query the r-th nearest neighbor (since 0-th is self, r-th is index r in kneighbors)
            _, indices_r = nbrs.kneighbors(X[RRP_list], n_neighbors=int(r + 1))
            
            # The r-th nearest neighbor is indices_r[:, -1]
            Nrp = set(indices_r[:, -1])
            
            # Update RP
            InS = RP.intersection(Nrp)
            RP = RP.difference(InS)
            
            if len(RP) == 0:
                mu = r
                break
            
            r += 1
            
    # Step 27: Obtain NaN, nb according to mu (which is the final r)
    # Query mu+1 nearest neighbors for all points
    # (since the 0-th is the point itself)
    _, indices_mu = nbrs.kneighbors(X, n_neighbors=int(mu + 1))
    
    # NN_mu[i] is the set of mu-nearest neighbors of i (excluding itself)
    NN_mu = [set(indices_mu[i, 1:]) for i in range(n)]
    
    # RNN_mu[i] is the set of reverse nearest neighbors of i
    RNN_mu = [set() for _ in range(n)]
    for i in range(n):
        for j in NN_mu[i]:
            RNN_mu[j].add(i)
            
    # NaN[i] is the intersection of NN_mu[i] and RNN_mu[i]
    NaN = [NN_mu[i].intersection(RNN_mu[i]) for i in range(n)]
    
    # nb[i] is the number of reverse nearest neighbors
    nb = [len(RNN_mu[i]) for i in range(n)]
    
    return NaN, nb, mu

def main():
    categories = ['global', 'cluster', 'local', 'real']
    results = []
    
    print("Benchmarking ASNN (Algorithm 2) across datasets...")
    for name in dataset_mapping.keys():
        cat_results = {'Dataset': name}
        for cat in categories:
            df = load_data(name, cat)
            if df is None:
                cat_results[f"{cat}_mu"] = '-'
                cat_results[f"{cat}_time"] = '-'
                continue
            
            X = df.iloc[:, :-1].values
            
            start_time = time.time()
            # Run the ASNN algorithm (alpha=0.5)
            NaN, nb, mu = asnn(X, alpha=0.5)
            elapsed_time = time.time() - start_time
            
            cat_results[f"{cat}_mu"] = mu
            cat_results[f"{cat}_time"] = f"{elapsed_time:.4f}s"
            
        results.append(cat_results)
        print(f"Finished dataset: {name}")
        
    df_results = pd.DataFrame(results)
    
    print("\n" + "="*40 + " ASNN Benchmarking Results " + "="*40)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(df_results.to_string(index=False))
    print("="*107)

if __name__ == "__main__":
    main()
