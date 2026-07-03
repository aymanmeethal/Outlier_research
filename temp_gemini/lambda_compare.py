"""
lambda_compare.py
=================
Compare 4 ways of computing the Natural Neighbor Eigenvalue (lambda / mpts), to decide
the stopping rule for Pipeline 1. All on index-dropped data.

  M1  ASNN-original   : ASNN (Cheng 2023, Alg.2) accelerated search, STRICT stop
                        (remote set RP empties = every remote pt has a reverse NN). Inflates on
                        global outliers. lambda = mu.
  M2  ASNN+NaN-stop   : ASNN accelerated search, but STOP with the original-NaN slack rule
                        applied to |RP| (stop when |RP| plateaus). Avoids inflation.
  M3  NaN-original    : global NaNS (Zhu 2016, Alg.1) with the slack stop rule
                        rep >= sqrt(r-rep)  (cnt must recur ~sqrt(r) times). lambda = plateau start.
  M4  AutoGLOSH-NaN   : our nan_search — global, stop the moment cnt repeats once
                        (cnt == prev_cnt) or hits 0.

Reports lambda + wall-clock time (median of repeats) per method, on HEPATITIS / STAMPS / VOWELS.
"""
import sys, time, warnings
sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
import numpy as np
from sklearn.neighbors import KDTree
import data_loader as dl

# ---------- global count(r) trajectory: count(r) = #points with zero reverse-r-NN ----------
def count_trajectory(X):
    n = len(X); tree = KDTree(X)
    k = n - 1
    knn = tree.query(X, k=k + 1, return_distance=False)[:, 1:]   # exclude self col
    nb = np.zeros(n, dtype=np.int64); counts = []
    for r in range(1, k + 1):
        np.add.at(nb, knn[:, r - 1], 1)
        counts.append(int((nb == 0).sum()))
    return counts                                                # counts[r-1] = count at round r

# ---------- stop rules on a count trajectory ----------
def stop_strict(counts):                # first r where count == 0  (NaNS / supk)
    for r, c in enumerate(counts, 1):
        if c == 0:
            return r
    return len(counts)

def stop_autoglosh(counts):             # M4: first repeat (c == prev) or 0
    prev = None
    for r, c in enumerate(counts, 1):
        if c == 0:
            return r
        if prev is not None and c == prev:
            return r
        prev = c
    return len(counts)

def stop_nan_slack(counts):             # M3: rep(=#repeats) >= sqrt(r-rep); lambda = plateau start
    prev = None; plateau_start = 1; rep = 0
    for r, c in enumerate(counts, 1):
        if c != prev:
            prev = c; plateau_start = r; rep = 0      # first sight = 0 repeats
        else:
            rep += 1                                   # one more repeat
        if c == 0:
            return r
        if rep >= np.sqrt(max(1, r - rep)):
            return plateau_start
    return plateau_start

# ---------- ASNN (Cheng 2023, Algorithm 2) ----------
def asnn(X, alpha=0.5, slack=False):
    n = len(X); tree = KDTree(X)
    d1, _ = tree.query(X, k=2)                       # d1[:,1] = 1-NN distance
    rd = float(d1[:, 1].max())                       # remote radius (eq 2)
    rn_counts = tree.query_radius(X, r=rd, count_only=True)   # |RN(xi)| incl self (Def 5)
    tau = alpha * rn_counts.mean()                   # threshold (Def 6)
    RP = set(np.where(rn_counts < tau)[0].tolist())  # remote points
    if not RP:                                       # degenerate: fall back to all points
        RP = set(range(n))
    rn_idx = tree.query_radius(X, r=rd)              # region-neighbor index lists
    RRP = set()
    for i in RP:
        RRP.update(rn_idx[i].tolist())               # remote region neighbors (Def 7)
    RRP = sorted(RRP)
    knn = tree.query(X, k=n, return_distance=False)  # full kNN incl self at col 0
    RP_cur = set(RP)
    r = 1
    prev = None; plateau_start = 1; rep = 0
    while True:
        found = set()
        for j in RRP:                                # r-th NN of each RRP point
            if r < knn.shape[1]:
                p = int(knn[j, r])                   # col r = r-th NN excluding self(col0)
                if p in RP_cur:
                    found.add(p)
        RP_cur -= found
        c = len(RP_cur)
        if not slack:
            if c == 0:
                break
        else:
            if c != prev:
                prev = c; plateau_start = r; rep = 0
            else:
                rep += 1
            if c == 0 or rep >= np.sqrt(max(1, r - rep)):
                break
        r += 1
        if r >= n - 1:
            break
    return (r if not slack else plateau_start), len(RP), len(RRP)

# ---------- timing helper ----------
def timed(fn, reps=5):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); val = fn(); ts.append(time.perf_counter() - t0)
    return val, float(np.median(ts)) * 1000.0       # ms

if __name__ == '__main__':
    names = ['HEPATITIS', 'STAMPS', 'VOWELS']
    print(f"{'Dataset':10s} {'N':>4} {'d':>3} | "
          f"{'M1 ASNN-strict':>16} | {'M2 ASNN+NaNstop':>17} | {'M3 NaN-original':>17} | {'M4 AutoGLOSH':>15} | {'(strict supk)':>13}")
    print('-' * 110)
    rows = []
    for nm in names:
        ds = dl.load_one(nm)            # index dropped (artifact=False default)
        X = ds.X.astype(np.float64); n, d = X.shape
        counts = count_trajectory(X)    # shared global trajectory (for M3,M4 + reference)

        (m1, nrp, nrrp), t1 = timed(lambda: asnn(X, slack=False))
        (m2, _, _),       t2 = timed(lambda: asnn(X, slack=True))
        m3, t3 = timed(lambda: stop_nan_slack(count_trajectory(X)))
        m4, t4 = timed(lambda: stop_autoglosh(count_trajectory(X)))
        supk = stop_strict(counts)
        print(f"{nm:10s} {n:>4} {d:>3} | "
              f"lam={m1:>3} t={t1:>6.2f}ms | lam={m2:>3} t={t2:>6.2f}ms | "
              f"lam={m3:>3} t={t3:>6.2f}ms | lam={m4:>3} t={t4:>5.2f}ms | supk={supk:>3}")
        rows.append((nm, n, d, m1, t1, m2, t2, m3, t3, m4, t4, supk, nrp, nrrp,
                     counts[:min(15, len(counts))]))
    print()
    for r in rows:
        print(f"  {r[0]}: remote_pts={r[12]}/{r[1]}, RRN={r[13]}; count(r) r=1.. : {r[14]}")
    import json
    keys = ['dataset','N','d','M1_asnn_strict_lam','M1_ms','M2_asnn_nanstop_lam','M2_ms',
            'M3_nan_orig_lam','M3_ms','M4_autoglosh_lam','M4_ms','strict_supk']
    json.dump([dict(zip(keys, r[:12])) for r in rows],
              open('lambda_compare_results.json','w'), indent=2)
    print('\nsaved lambda_compare_results.json')
