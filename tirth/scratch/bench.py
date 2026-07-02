import numpy as np
import sys, time
sys.path.insert(0, '.')
from NaN_Algorithms import nan_paper_algo2_final_rth, nan_paper_algo2_final_allr

# Correctness check
np.random.seed(42)
X = np.random.uniform(0, 1, (500, 2))
print("=== Correctness check (uniform 500) ===")
print("rth: ", nan_paper_algo2_final_rth(X))
print("allr:", nan_paper_algo2_final_allr(X))
print()

# Timing benchmarks
print("=== Timing benchmarks ===")
print(f"{'n':>6} | {'rth_val':>7} {'rth_time':>10} | {'allr_val':>8} {'allr_time':>10} | {'ratio':>7}")
print("-" * 72)

for n_pts in [100, 300, 500, 1000, 2000, 3000]:
    np.random.seed(42)
    X = np.random.uniform(0, 1, (n_pts, 2))

    t0 = time.time()
    r1 = nan_paper_algo2_final_rth(X)
    t1 = time.time()

    t2 = time.time()
    r2 = nan_paper_algo2_final_allr(X)
    t3 = time.time()

    dt_rth = t1 - t0
    dt_allr = t3 - t2
    ratio = dt_rth / dt_allr if dt_allr > 0 else float('inf')

    print(f"{n_pts:6d} | {r1:7d} {dt_rth:9.4f}s | {r2:8d} {dt_allr:9.4f}s | {ratio:6.2f}x")

print()
print("=== Phase 2 entry check ===")
# Check how many points fall to weight estimation in each
for n_pts in [500, 1000, 2000]:
    np.random.seed(42)
    X = np.random.uniform(0, 1, (n_pts, 2))
    
    from sklearn.neighbors import NearestNeighbors
    n = len(X)
    nbrs = NearestNeighbors(metric='euclidean', algorithm='kd_tree').fit(X)
    
    # Simulate rth approach
    vwn_rth = set(range(n))
    r = 1
    while vwn_rth:
        if r >= n:
            break
        _, indices_r = nbrs.kneighbors(X, n_neighbors=min(r + 1, n))
        mask = (indices_r == np.arange(n)[:, None])
        si = np.argsort(mask, axis=1, kind='stable')
        nn_r = np.take_along_axis(indices_r, si, axis=1)[:, :r]
        nn_s = [set(nn_r[i]) for i in range(n)]
        
        start = len(vwn_rth)
        to_rm = set()
        for x in vwn_rth:
            y = int(nn_r[x, r-1])
            if x in nn_s[y]:
                to_rm.add(x)
                to_rm.add(y)
        vwn_rth -= to_rm
        if not vwn_rth or len(vwn_rth) >= start:
            break
        r += 1
    
    # Simulate allr approach
    vwn_allr = set(range(n))
    r2 = 1
    while vwn_allr:
        if r2 >= n:
            break
        _, indices_r2 = nbrs.kneighbors(X, n_neighbors=min(r2 + 1, n))
        mask2 = (indices_r2 == np.arange(n)[:, None])
        si2 = np.argsort(mask2, axis=1, kind='stable')
        nn_r2 = np.take_along_axis(indices_r2, si2, axis=1)[:, :r2]
        nn_s2 = [set(nn_r2[i]) for i in range(n)]
        
        start2 = len(vwn_allr)
        to_rm2 = set()
        for x in vwn_allr:
            for y in nn_r2[x]:
                y = int(y)
                if x in nn_s2[y]:
                    to_rm2.add(x)
                    to_rm2.add(y)
                    break
        vwn_allr -= to_rm2
        if not vwn_allr or len(vwn_allr) >= start2:
            break
        r2 += 1
    
    print(f"n={n_pts:5d} | rth remaining: {len(vwn_rth):4d}/{n_pts} (r={r}) | allr remaining: {len(vwn_allr):4d}/{n_pts} (r={r2})")
