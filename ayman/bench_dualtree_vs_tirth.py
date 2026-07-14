import sys
import os
import json
import time
import subprocess
import tempfile
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE / "covertree_engine"
ROOT = HERE.parent
TIRTH = ROOT / "tirth"
DN = ROOT / "dataset_new"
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


def worker(engine, xpath, k, runs, outp):
    X = np.ascontiguousarray(np.load(xpath), dtype=np.float64)
    n = len(X)
    dim = X.shape[1]
    k = min(k, n - 1)
    idx = np.full((n, k), -1, dtype=np.intp)
    bt = 0.0
    qt = 0.0

    if engine == "ours":
        sys.path.insert(0, str(ENGINE))
        sys.path.insert(0, str(HERE))
        from CoverTree import CoverTree
        from covertree_dualtree_knn import all_knn_dualtree, flatten_tree
        t0 = time.perf_counter()
        tree = CoverTree.build(X, metric="euclidean", shuffle=True)
        flat = flatten_tree(tree)
        bt = time.perf_counter() - t0
        all_knn_dualtree(flat, min(k, 5))
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            oi, od = all_knn_dualtree(flat, k)
            ts.append(time.perf_counter() - t0)
        qt = min(ts)
        idx = np.ascontiguousarray(oi, dtype=np.intp)

    elif engine == "tirth":
        sys.path.insert(0, str(TIRTH))
        from CoverTree import CoverTree
        t0 = time.perf_counter()
        tree = CoverTree.build(X)
        bt = time.perf_counter() - t0
        tree.find_all_k_nearest_neighbors(min(k, 5), algorithm="dual_tree")
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            oi, od = tree.find_all_k_nearest_neighbors(k, algorithm="dual_tree")
            ts.append(time.perf_counter() - t0)
        qt = min(ts)
        idx = np.ascontiguousarray(oi, dtype=np.intp)

    elif engine == "mlpack":
        from mlpack import knn
        t0 = time.perf_counter()
        mdl = knn(reference=X, k=1, tree_type="cover", algorithm="dual_tree")["output_model"]
        bt = time.perf_counter() - t0
        knn(input_model=mdl, k=2, algorithm="dual_tree")
        ts = []
        out = None
        for _ in range(runs):
            t0 = time.perf_counter()
            out = knn(input_model=mdl, k=k + 1, algorithm="dual_tree")
            ts.append(time.perf_counter() - t0)
        qt = min(ts)
        ind = out["neighbors"]
        for i in range(n):
            row = ind[i]
            row = row[row != i][:k]
            idx[i, :len(row)] = row

    np.save(outp + "_idx.npy", idx)
    json.dump({"build": bt, "query": qt, "n": n, "dim": dim, "k": k},
              open(outp + "_t.json", "w"))


def overlap(a, b):
    n, k = a.shape
    s = 0
    for i in range(n):
        s += len(set(a[i].tolist()) & set(b[i].tolist()))
    return s / (n * k)


def run_engine(engine, xpath, k, runs, tmp):
    outp = os.path.join(tmp, engine)
    cmd = [sys.executable, str(HERE / "bench_dualtree_vs_tirth.py"),
           "--worker", engine, xpath, str(k), str(runs), outp]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not os.path.exists(outp + "_t.json"):
        return None, None, p.stderr.strip().splitlines()[-1] if p.stderr else "failed"
    meta = json.load(open(outp + "_t.json"))
    idx = np.load(outp + "_idx.npy")
    return meta, idx, None


def main(k=60, runs=3):
    rng = np.random.RandomState(0)
    from load_any import load_any
    rows = []
    head = ("dataset", "N", "dim", "k", "ourBuild", "ourDual", "tirthBuild", "tirthDual",
            "mlpBuild", "mlpQry", "ov_o_t", "ov_o_m")
    print("%-17s %6s %4s %4s %8s %8s %9s %9s %8s %8s %6s %6s" % head)
    for name, path, nrows in MANIFEST:
        try:
            X, y = load_any(str(path))
        except Exception as e:
            print("  skip %s (%s)" % (name, str(e)[:50]))
            continue
        if nrows and len(X) > nrows:
            sel = rng.choice(len(X), size=nrows, replace=False)
            X = X[sel]
        X = np.ascontiguousarray(X, dtype=np.float64)
        tmp = tempfile.mkdtemp(prefix="btd_")
        xpath = os.path.join(tmp, "x.npy")
        np.save(xpath, X)
        res = {}
        for eng in ("ours", "tirth", "mlpack"):
            meta, idx, err = run_engine(eng, xpath, k, runs, tmp)
            res[eng] = (meta, idx, err)
        m_o = res["ours"][0]
        n = m_o["n"] if m_o else len(X)
        dim = m_o["dim"] if m_o else X.shape[1]
        kk = m_o["k"] if m_o else min(k, len(X) - 1)

        def g(eng, key):
            m = res[eng][0]
            return m[key] if m else float("nan")

        ovot = ovom = float("nan")
        if res["ours"][1] is not None and res["tirth"][1] is not None:
            ovot = overlap(res["ours"][1], res["tirth"][1])
        if res["ours"][1] is not None and res["mlpack"][1] is not None:
            ovom = overlap(res["ours"][1], res["mlpack"][1])

        rows.append({"dataset": name, "N": n, "dim": dim, "k": kk,
                     "ourBuild": g("ours", "build"), "ourDual": g("ours", "query"),
                     "tirthBuild": g("tirth", "build"), "tirthDual": g("tirth", "query"),
                     "mlpBuild": g("mlpack", "build"), "mlpQry": g("mlpack", "query"),
                     "ov_o_t": ovot, "ov_o_m": ovom})
        print("%-17s %6d %4d %4d %8.4f %8.4f %9.4f %9.4f %8.4f %8.4f %6.3f %6.3f"
              % (name, n, dim, kk, g("ours", "build"), g("ours", "query"),
                 g("tirth", "build"), g("tirth", "query"), g("mlpack", "build"),
                 g("mlpack", "query"), ovot, ovom))
        for eng in ("ours", "tirth", "mlpack"):
            if res[eng][2]:
                print("    [%s ERROR] %s" % (eng, res[eng][2]))

    import pandas as pd
    df = pd.DataFrame(rows)
    outcsv = HERE / ("bench_dualtree_vs_tirth_k%d.csv" % k)
    df.to_csv(outcsv, index=False)
    print("\nsaved", outcsv)
    if len(df):
        print("means: ourDual=%.4f tirthDual=%.4f mlpQry=%.4f"
              % (df["ourDual"].mean(), df["tirthDual"].mean(), df["mlpQry"].mean()))
        print("ours vs tirth (tirthDual/ourDual, >1 = ours faster): %.2f"
              % (df["tirthDual"] / df["ourDual"]).mean())
        print("ours vs mlpack (mlpQry/ourDual, >1 = ours faster): %.2f"
              % (df["mlpQry"] / df["ourDual"]).mean())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
    else:
        kk = int(sys.argv[1]) if len(sys.argv) > 1 else 60
        rr = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        main(kk, rr)
