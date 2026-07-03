import sys
import time
import warnings
import numpy as np
from sklearn.neighbors import KDTree
import data_loader as dl

warnings.filterwarnings('ignore')

def count_trajectory(X, verbose=False):
    n = len(X)
    tree = KDTree(X)
    k = n - 1
    knn = tree.query(X, k=k + 1, return_distance=False)[:, 1:]
    nb = np.zeros(n, dtype=np.int64)
    counts = []
    
    if verbose:
        print(f"--- Global Search count(r) trajectory calculation ---")
        
    for r in range(1, k + 1):
        np.add.at(nb, knn[:, r - 1], 1)
        cnt = int((nb == 0).sum())
        counts.append(cnt)
        if verbose and r <= 15:
            print(f"  Round r={r:2d}: zero-RNN count={cnt}")
            
    if verbose and k > 15:
        print(f"  ... trajectory continues up to r={k} (final count={counts[-1]})")
    return counts

def stop_strict(counts):
    for r, c in enumerate(counts, 1):
        if c == 0:
            return r
    return len(counts)

def stop_autoglosh(counts, verbose=False):
    prev = None
    if verbose:
        print(f"--- M4 AutoGLOSH-NaN stopping rule check ---")
    for r, c in enumerate(counts, 1):
        if verbose:
            print(f"  Round r={r:2d}: count={c}, prev={prev}")
        if c == 0:
            if verbose:
                print(f"    -> Stopped because count hit 0 at r={r}")
            return r
        if prev is not None and c == prev:
            if verbose:
                print(f"    -> Stopped because count repeated ({c} == {prev}) at r={r}")
            return r
        prev = c
    return len(counts)

def stop_nan_slack(counts, verbose=False):
    prev = None
    plateau_start = 1
    rep = 0
    if verbose:
        print(f"--- M3 NaN-original stopping rule check ---")
    for r, c in enumerate(counts, 1):
        if c != prev:
            prev = c
            plateau_start = r
            rep = 0
        else:
            rep += 1
            
        if verbose:
            print(f"  Round r={r:2d}: count={c}, plateau_start={plateau_start}, rep={rep}")
            
        if c == 0:
            if verbose:
                print(f"    -> Stopped because count hit 0 at r={r}")
            return r
            
        # rep >= sqrt(r - rep)
        val = np.sqrt(max(1, r - rep))
        if rep >= val:
            if verbose:
                print(f"    -> Stopped because rep={rep} >= sqrt(r-rep)={val:.2f} at r={r}. Returning plateau_start={plateau_start}")
            return plateau_start
    return plateau_start

def asnn(X, alpha=0.5, slack=False, verbose=False):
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
    
    if verbose:
        print(f"--- ASNN (slack={slack}) init ---")
        print(f"  Remote radius rd={rd:.4f}, average RN count={rn_counts.mean():.2f}, threshold={tau:.2f}")
        print(f"  Remote points (RP) count: {len(RP)}")
        print(f"  Remote Region Neighbors (RRP) count: {len(RRP)}")
        
    r = 1
    prev = None
    plateau_start = 1
    rep = 0
    
    while True:
        found = set()
        for j in RRP:
            if r < knn.shape[1]:
                p = int(knn[j, r])
                if p in RP_cur:
                    found.add(p)
        RP_cur -= found
        c = len(RP_cur)
        
        if verbose:
            print(f"  Round r={r:2d}: remaining remote={c}/{len(RP)} (found {len(found)} this round)")
            
        if not slack:
            if c == 0:
                if verbose:
                    print(f"    -> Strict stop: all remote points resolved at r={r}")
                break
        else:
            if c != prev:
                prev = c
                plateau_start = r
                rep = 0
            else:
                rep += 1
            if verbose:
                print(f"    Slack state: prev={prev}, plateau_start={plateau_start}, rep={rep}")
            if c == 0 or rep >= np.sqrt(max(1, r - rep)):
                if verbose:
                    print(f"    -> Slack stop triggered at r={r}. Returning plateau_start={plateau_start}")
                break
        r += 1
        if r >= n - 1:
            break
            
    return (r if not slack else plateau_start), len(RP), len(RRP)

def timed(fn, reps=5):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        val = fn()
        ts.append(time.perf_counter() - t0)
    return val, float(np.median(ts)) * 1000.0

if __name__ == '__main__':
    datasets = [
        'STAMPS', 'PIMA', 'YEAST', 'BREASTW', 'VOWELS',
        'HEPATITIS', 'CARDIO', 'CARDIOGRAPHY', 'LETTER', 'WPBC',
        '20news', 'MVTec-AD_zipper'
    ]
    
    rows = []
    
    for nm in datasets:
        print("\n" + "="*80)
        print(f"RUNNING PROCESS FOR DATASET: {nm}")
        print("="*80)
        
        ds = dl.load_one(nm)
        X = ds.X.astype(np.float64)
        n, d = X.shape
        
        counts = count_trajectory(X, verbose=True)
        
        print("\nExecuting M1 (ASNN-strict)...")
        (m1, nrp, nrrp), t1 = timed(lambda: asnn(X, slack=False, verbose=True))
        
        print("\nExecuting M2 (ASNN+NaNstop)...")
        (m2, _, _), t2 = timed(lambda: asnn(X, slack=True, verbose=True))
        
        print("\nExecuting M3 (NaN-original)...")
        m3, t3 = timed(lambda: stop_nan_slack(counts, verbose=True))
        
        print("\nExecuting M4 (AutoGLOSH)...")
        m4, t4 = timed(lambda: stop_autoglosh(counts, verbose=True))
        
        supk = stop_strict(counts)
        print(f"\n{nm} Summary: N={n}, d={d}")
        print(f"  M1 (ASNN-strict):  lam={m1:<3} ({t1:.2f} ms)")
        print(f"  M2 (ASNN+NaNstop): lam={m2:<3} ({t2:.2f} ms)")
        print(f"  M3 (NaN-original): lam={m3:<3} ({t3:.2f} ms)")
        print(f"  M4 (AutoGLOSH):    lam={m4:<3} ({t4:.2f} ms)")
        print(f"  strict supk:       {supk}")
        
        rows.append({
            "dataset": nm, "N": n, "d": d,
            "M1_asnn_strict_lam": m1, "M1_ms": t1,
            "M2_asnn_nanstop_lam": m2, "M2_ms": t2,
            "M3_nan_orig_lam": m3, "M3_ms": t3,
            "M4_autoglosh_lam": m4, "M4_ms": t4,
            "strict_supk": supk
        })
        
    # Save JSON results
    import json
    with open('lambda_compare_results_12.json', 'w') as f:
        json.dump(rows, f, indent=2)
        
    print("\nSaved lambda_compare_results_12.json")
