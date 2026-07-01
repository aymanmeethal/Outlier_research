import sys, time, warnings
sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
import numpy as np
from sklearn.neighbors import KDTree
import data_loader as dl

DATASETS = ['HEPATITIS','STAMPS','VOWELS','PIMA','YEAST','BREASTW','WPBC',
            'CARDIO','CARDIOGRAPHY','LETTER','20news','MVTec-AD_zipper']

def count_trajectory(X):
    n = len(X); tree = KDTree(X)
    knn = tree.query(X, k=n, return_distance=False)[:, 1:]
    nb = np.zeros(n, np.int64); counts = []
    for r in range(1, n):
        np.add.at(nb, knn[:, r - 1], 1)
        counts.append(int((nb == 0).sum()))
    return counts, knn, tree

def supk_from(counts):
    for r, c in enumerate(counts, 1):
        if c == 0:
            return r
    return len(counts)

def m4_autoglosh(counts, v=False):
    prev = None
    for r, c in enumerate(counts, 1):
        if c == 0:
            if v: print(f"      M4: count hit 0 at r={r}  -> lambda={r}")
            return r
        if prev is not None and c == prev:
            if v: print(f"      M4: first repeat (count {prev}->{c}) at r={r}  -> lambda={r}")
            return r
        prev = c
    return len(counts)

def m3_nan_slack(counts, v=False):
    prev = None; plateau_start = 1; rep = 0
    for r, c in enumerate(counts, 1):
        if c != prev:
            prev = c; plateau_start = r; rep = 0
        else:
            rep += 1
        if c == 0:
            if v: print(f"      M3: count hit 0 at r={r}  -> lambda={r}")
            return r
        if rep >= np.sqrt(max(1, r - rep)):
            if v: print(f"      M3: plateau value {c} (started r={plateau_start}) confirmed at r={r} "
                        f"(rep={rep} >= sqrt({r-rep})={np.sqrt(r-rep):.2f})  -> lambda=plateau_start={plateau_start}")
            return plateau_start
    return plateau_start

def asnn_remote(X, knn, tree, alpha=0.5):
    n = len(X)
    d1, _ = tree.query(X, k=2); rd = float(d1[:, 1].max())
    rn = tree.query_radius(X, r=rd, count_only=True); tau = alpha * rn.mean()
    RP = np.where(rn < tau)[0]
    if len(RP) == 0:
        RP = np.arange(n)
    first_rev = np.full(n, n, int)
    for rank in range(knn.shape[1]):
        np.minimum.at(first_rev, knn[:, rank], rank + 1)
    return RP, first_rev[RP]

def m1_asnn_strict(fr, v=False):
    mu = int(fr.max())
    if v: print(f"      M1: ASNN strict = round all remote pts have a reverse NN = max(first_rev)={mu}")
    return mu

def m2_asnn_slack(fr, v=False):
    mu = int(fr.max())
    counts = [int((fr > r).sum()) for r in range(1, mu + 1)]
    prev = None; plateau_start = 1; rep = 0
    for r, c in enumerate(counts, 1):
        if c != prev:
            prev = c; plateau_start = r; rep = 0
        else:
            rep += 1
        if c == 0:
            return r
        if rep >= np.sqrt(max(1, r - rep)):
            if v: print(f"      M2: |RP| plateau value {c} (started r={plateau_start}) at r={r}  -> lambda={plateau_start}"
                        + ("   [DEGENERATE: few remote pts]" if len(fr) <= 3 or plateau_start <= 2 else ""))
            return plateau_start
    return plateau_start

def med_time(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1000

if __name__ == '__main__':
    out = []
    for nm in DATASETS:
        X = dl.load_one(nm).X.astype(np.float64); n, d = X.shape
        counts, knn, tree = count_trajectory(X)
        RP, fr = asnn_remote(X, knn, tree)
        supk = supk_from(counts)
        print(f"\n=== {nm}  (N={n}, d={d}) ===")
        show = counts[:min(22, len(counts))]
        print(f"  count(r) r=1..: {show}{' ...' if len(counts) > len(show) else ''}   (hits 0 at r={supk}; #remote={len(RP)})")
        m1 = m1_asnn_strict(fr, v=True)
        m2 = m2_asnn_slack(fr, v=True)
        m3 = m3_nan_slack(counts, v=True)
        m4 = m4_autoglosh(counts, v=True)
        t1 = med_time(lambda: m1_asnn_strict(fr)); t2 = med_time(lambda: m2_asnn_slack(fr))
        t3 = med_time(lambda: m3_nan_slack(counts)); t4 = med_time(lambda: m4_autoglosh(counts))
        out.append(dict(dataset=nm, N=n, d=d, M1=m1, M1_ms=round(t1,3), M2=m2, M2_ms=round(t2,3),
                        M3=m3, M3_ms=round(t3,3), M4=m4, M4_ms=round(t4,3), supk=supk, n_remote=int(len(RP))))
    print("\n" + "=" * 100)
    print(f"{'Dataset':14s}{'N':>5}{'d':>5} | {'M1 strict':>9} {'M2 ASNN+sl':>11} {'M3 NaN':>7} {'M4 AGLOSH':>10} | {'supk(ref)':>9}")
    print("-" * 100)
    for r in out:
        print(f"{r['dataset']:14s}{r['N']:>5}{r['d']:>5} | {r['M1']:>9} {r['M2']:>11} {r['M3']:>7} {r['M4']:>10} | {r['supk']:>9}")
    import json
    json.dump(out, open('lambda_all12_results.json', 'w'), indent=2)
    print('saved lambda_all12_results.json')
