import numpy as np
from sklearn.neighbors import KDTree
import data_loader as dl

def asnn_test(X, alpha=0.5, start_r=2, use_rrp=True):
    n = len(X)
    tree = KDTree(X)
    d1, _ = tree.query(X, k=2)
    rd = float(d1[:, 1].max())
    rn_counts = tree.query_radius(X, r=rd, count_only=True)
    tau = alpha * rn_counts.mean()
    RP = set(np.where(rn_counts < tau)[0].tolist())
    if not RP:
        RP = set(range(n))
    
    rn_idx = tree.query_radius(X, r=rd)
    RRP = set()
    for i in RP:
        RRP.update(rn_idx[i].tolist())
    RRP = sorted(RRP)
    
    knn = tree.query(X, k=n, return_distance=False)
    RP_cur = set(RP)
    
    r = start_r
    query_set = RRP if use_rrp else list(range(n))
    
    while True:
        found = set()
        for j in query_set:
            if r < knn.shape[1]:
                p = int(knn[j, r])
                if p in RP_cur:
                    found.add(p)
        RP_cur -= found
        c = len(RP_cur)
        if c == 0:
            break
        r += 1
        if r >= n - 1:
            break
    return r

if __name__ == '__main__':
    for name in ['HEPATITIS', 'STAMPS', 'VOWELS']:
        ds = dl.load_one(name)
        X = ds.X.astype(np.float64)
        
        # Test 1: Original in lambda_compare.py (start_r=2, use_rrp=True)
        r1 = asnn_test(X, start_r=2, use_rrp=True)
        # Test 2: Start from r=1, use RRP
        r2 = asnn_test(X, start_r=1, use_rrp=True)
        # Test 3: Start from r=1, use all points (global search on remote points)
        r3 = asnn_test(X, start_r=1, use_rrp=False)
        # Test 4: Start from r=2, use all points
        r4 = asnn_test(X, start_r=2, use_rrp=False)
        
        print(f"{name}:")
        print(f"  M1 (start_r=2, use_rrp=True) : {r1}")
        print(f"  M1 (start_r=1, use_rrp=True) : {r2}")
        print(f"  M1 (start_r=1, use_rrp=False): {r3}")
        print(f"  M1 (start_r=2, use_rrp=False): {r4}")
