import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.neighbors import KDTree

HERE = Path(__file__).resolve().parent
ENGINE = HERE / "covertree_engine"
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(HERE))

from CoverTree import CoverTree
from covertree_knn import all_knn_parallel
from covertree_dualtree_knn import all_knn_dualtree, all_knn_dualtree_parallel, flatten_tree
from nne import nne_cap
from load_any import load_any

try:
    from mlpack import knn as _mlknn
    HAVE_ML = True
except Exception:
    HAVE_ML = False

DN = HERE.parent / "dataset_new"
TD = HERE / "test_datasets"

MANIFEST = [
    ("stamps_9d", DN / "37_Stamps.npz", None),
    ("cardio_21d", DN / "6_cardio_test.csv", None),
    ("optdigits_64d", DN / "26_optdigits.npz", None),
    ("musk_166d", DN / "25_musk.npz", None),
    ("fraud_29d_10k", DN / "13_fraud.npz", 10000),
    ("campaign_62d_10k", DN / "5_campaign.npz", 10000),
    ("synth_100d_10k", TD / "sep_100d_10000n.npz", None),
    ("synth_300d_10k", TD / "sep_300d_10000n.npz", None),
    ("synth_500d_10k", TD / "sep_500d_10000n.npz", None),
    ("lowrank_100d_10k", TD / "lowrank_100d_10000n.npz", None),
    ("lowrank_500d_10k", TD / "lowrank_500d_10000n.npz", None),
]


def kd_all_knn(kdt, X, k):
    _, idx = kdt.query(X, k=k + 1)
    n = len(X)
    out = np.full((n, k), -1, dtype=np.intp)
    for i in range(n):
        row = idx[i][idx[i] != i]
        out[i, :len(row[:k])] = row[:k]
    return out


def ml_all_knn(model, k):
    out = _mlknn(input_model=model, k=k + 1, algorithm="dual_tree")
    ind = out["neighbors"]
    dist = out["distances"]
    n = ind.shape[0]
    fi = np.full((n, k), -1, dtype=np.intp)
    for i in range(n):
        row = ind[i]
        fi[i, :len(row[row != i][:k])] = row[row != i][:k]
    return fi


def overlap(a, b):
    n, k = a.shape
    s = 0
    for i in range(n):
        s += len(set(a[i].tolist()) & set(b[i].tolist()))
    return s / (n * k)


def best(fn, runs):
    ts = []
    out = None
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return min(ts), out


def run(runs=3, kfix=0):
    rng = np.random.RandomState(0)
    rows = []
    head = ("dataset", "N", "dim", "k", "kdtree", "single", "par", "dual", "dualpar", "mlpack", "exD", "exDP", "exML")
    print("%-17s %6s %4s %3s %8s %8s %8s %8s %8s %8s %5s %5s %5s" % head)
    for name, path, nrows in MANIFEST:
        try:
            X, y = load_any(str(path))
        except Exception as e:
            print("  skip %s (%s)" % (name, str(e)[:50]))
            continue
        if nrows and len(X) > nrows:
            idx = rng.choice(len(X), size=nrows, replace=False)
            X = X[idx]
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, dim = X.shape
        k = min(kfix, n - 1) if kfix > 0 else nne_cap(n)

        tree = CoverTree.build(X, metric="euclidean", shuffle=True)
        flat = flatten_tree(tree)
        kdt = KDTree(X)
        all_knn_parallel(tree, min(k, 5))
        all_knn_dualtree_parallel(flat, min(k, 5))

        tkd, ki = best(lambda: kd_all_knn(kdt, X, k), runs)
        ts, (si, sd) = best(lambda: tree.find_all_k_nearest_neighbors(k), runs)
        tp, (pi, pdd) = best(lambda: all_knn_parallel(tree, k), runs)
        tdl, (di, dd) = best(lambda: all_knn_dualtree(flat, k), runs)
        tq, (qi, qd) = best(lambda: all_knn_dualtree_parallel(flat, k), runs)

        exD = overlap(si, di)
        exDP = overlap(si, qi)
        tm = float("nan"); exML = float("nan")
        if HAVE_ML:
            mdl = _mlknn(reference=X, k=1, tree_type="cover", algorithm="dual_tree")["output_model"]
            _mlknn(input_model=mdl, k=2, algorithm="dual_tree")
            tm, mi = best(lambda: ml_all_knn(mdl, k), runs)
            exML = overlap(si, mi)

        rows.append({
            "dataset": name, "N": n, "dim": dim, "k": k, "kdtree": tkd,
            "single": ts, "par": tp, "dual": tdl, "dualpar": tq, "mlpack": tm,
            "exD": exD, "exDP": exDP, "exML": exML,
        })
        print("%-17s %6d %4d %3d %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %5.3f %5.3f %5.3f"
              % (name, n, dim, k, tkd, ts, tp, tdl, tq, tm, exD, exDP, exML))

    df = pd.DataFrame(rows)
    out = HERE / "knn_speed_mlpack_vs_ours.csv"
    df.to_csv(out, index=False)
    print("\nsaved", out)
    if len(df):
        print("means: kdtree=%.4f single=%.4f par=%.4f dual=%.4f dualpar=%.4f mlpack=%.4f"
              % (df["kdtree"].mean(), df["single"].mean(), df["par"].mean(),
                 df["dual"].mean(), df["dualpar"].mean(), df["mlpack"].mean()))
        if HAVE_ML:
            print("dual vs mlpack (mlpack/dual, >1 = ours faster): %.2f" % (df["mlpack"] / df["dual"]).mean())
            print("dualpar vs mlpack (mlpack/dualpar): %.2f" % (df["mlpack"] / df["dualpar"]).mean())


if __name__ == "__main__":
    r = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    kf = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    run(runs=r, kfix=kf)
