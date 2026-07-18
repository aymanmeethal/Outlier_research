import sys, json, os, gc, threading, warnings
from pathlib import Path
import time as _time
import hdbscan
import numpy as np
import pandas as pd
from glosh_corrected import glosh_corrected
from load_any import load_any
from nan_bench import compute_lambda
from pipeline1_shared_kdtree import SharedKDTreeAutoGlosh
from pipeline4_hnsw_fasthdbscan import HnswFastHdbscanAutoGlosh
from pipeline52_covertree import CoverTree2AutoGlosh
import psutil
from sklearn.preprocessing import StandardScaler, normalize

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DS = HERE.parent / "paper1_repo" / "paper1_repo" / "datasets"
TD = HERE / "test_datasets"
JF = HERE / "test_results18.json"
_PROC = psutil.Process()

TAB = {
    "MVTec": ("CV_by_ViT", "MVTec-AD_zipper"),
    "HEPATITIS": ("Classical", "15_Hepatitis"),
    "LETTER": ("Classical", "20_letter"),
    "PIMA": ("Classical", "29_Pima"),
    "STAMPS": ("Classical", "37_Stamps"),
    "VOWELS": ("Classical", "40_vowels"),
    "WDBC": ("Classical", "43_WDBC"),
    "WINE": ("Classical", "45_wine"),
    "WPBC": ("Classical", "46_WPBC"),
    "YEAST": ("Classical", "47_yeast"),
    "BREASTW": ("Classical", "4_breastw"),
    "CARDIO": ("Classical", "6_cardio"),
    "CARDIOGRAPHY": ("Classical", "7_Cardiotocography"),
}
SYN = {"Anisotropic": "global/anisotropic_1.csv", "Banana": "global/banana_1.csv",
       "Circular": "global/circular_1.csv"}
EXTRA = [
    ("synth_300d_10k", "sep_300d_10000n.npz"),
    ("synth_500d_10k", "sep_500d_10000n.npz"),
    ("lowrank_100d_10k", "lowrank_100d_10000n.npz"),
    ("lowrank_300d_10k", "lowrank_300d_10000n.npz"),
    ("lowrank_500d_10k", "lowrank_500d_10000n.npz"),
]
CAND = HERE / "candidates"
WINNERS = [
    ("38_thyroid", "38_thyroid.npz", "std"),
    ("40_vowels", "40_vowels.npz", "std"),
    ("6_cardio", "6_cardio.npz", "std"),
    ("13_fraud", "13_fraud.npz", "std"),
    ("24_mnist", "24_mnist.npz", "std"),
    ("FashionMNIST_0", "FashionMNIST_0.npz", "l2"),
    ("MVTec-AD_bottle", "MVTec-AD_bottle.npz", "l2"),
    ("MVTec-AD_zipper", "MVTec-AD_zipper.npz", "l2"),
]

MANIFEST = []
for nm, (grp, d) in TAB.items():
    MANIFEST.append((nm, "csv", DS / "real" / grp / d / (d + "_test.csv")))
for nm, rel in SYN.items():
    MANIFEST.append((nm, "csv", DS / "synthetic" / rel))
for nm, fn in EXTRA:
    MANIFEST.append((nm, "npz", TD / fn))
for nm, fn, pp in WINNERS:
    MANIFEST.append((nm, "cand_" + pp, CAND / fn))


def load_csv(path):
    df = pd.read_csv(path)
    if str(df.columns[0]).startswith("Unnamed") or df.columns[0] == "":
        df = df.drop(columns=df.columns[0])
    X = df.iloc[:, :-1].values.astype(np.float64)
    y = df.iloc[:, -1].values.astype(int)
    return X, y


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return np.asarray(d["X"], float), np.asarray(d["y"]).astype(int).ravel()


def cap10k(X, y, cap=10000):
    rng = np.random.RandomState(0)
    if len(X) <= cap:
        return X, y
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    kpos = min(len(pos), max(100, int(round(cap * len(pos) / max(1, len(y))))))
    kneg = min(len(neg), cap - kpos)
    sel = np.concatenate([rng.choice(pos, kpos, replace=False), rng.choice(neg, kneg, replace=False)])
    rng.shuffle(sel)
    return X[sel], y[sel]


def pn(s, y):
    no = int(y.sum())
    return float(y[np.argsort(s)[-no:]].sum() / no) if no else 0.0


def baseline(X, y):
    t0 = _time.perf_counter()
    lam = compute_lambda(X, "M4")[0]
    m = int(max(2, min(lam, len(X) - 1)))
    cl = hdbscan.HDBSCAN(algorithm="boruvka_kdtree", alpha=1.0, approx_min_span_tree=False,
                         gen_min_span_tree=True, metric="euclidean",
                         min_cluster_size=m, min_samples=m).fit(X)
    return {"lam": int(lam), "pn": round(pn(glosh_corrected(cl), y), 4),
            "time": round(_time.perf_counter() - t0, 4)}


P1 = SharedKDTreeAutoGlosh()
P4 = HnswFastHdbscanAutoGlosh()
P52 = CoverTree2AutoGlosh()


def run_method(m, X, y):
    if m == "baseline":
        return baseline(X, y)
    r = {"p1": P1, "p4": P4, "p52": P52}[m].run(X)
    out = {"lam": r["lam"], "pn": round(pn(r["scores"], y), 4), "time": round(r["time"], 4)}
    if r.get("mem_mb") is not None:
        out["mem_mb"] = r["mem_mb"]
    return out


def run_with_mem(m, X, y):
    gc.collect()
    rss0 = _PROC.memory_info().rss
    peak = [rss0]
    stop = [False]

    def poll():
        while not stop[0]:
            try:
                peak[0] = max(peak[0], _PROC.memory_info().rss)
            except Exception:
                pass
            _time.sleep(0.005)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    r = run_method(m, X, y)
    stop[0] = True
    th.join()
    if isinstance(r, dict) and r.get("mem_mb") is None:
        r["mem_mb"] = round(max(0.0, (peak[0] - rss0) / 1e6), 1) if r.get("time") is not None else None
    return r


methods = [a for a in sys.argv[1:] if a in ("baseline", "p1", "p4", "p52")] or \
          ["baseline", "p1", "p4", "p52"]
res = json.loads(open(JF, encoding="utf-8").read().split(chr(0))[0]) if os.path.exists(JF) else {}

for name, kind, path in MANIFEST:
    try:
        if kind == "csv":
            X, y = load_csv(path)
        elif kind.startswith("cand_"):
            X, y = load_npz(path)
        else:
            X, y = load_any(str(path))
    except Exception as e:
        print("  SKIP %s (%s)" % (name, str(e)[:70]), flush=True)
        continue
    if kind.startswith("cand_"):
        X, y = cap10k(X, y)
        if kind == "cand_std":
            X = StandardScaler().fit_transform(X)
        elif kind == "cand_l2":
            X = normalize(X, norm="l2")
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    res.setdefault(name, {"n": int(len(X)), "dim": int(X.shape[1]), "nout": int(y.sum())})
    for m in methods:
        try:
            res[name][m] = run_with_mem(m, X, y)
        except Exception as e:
            res[name][m] = {"lam": None, "pn": None, "time": None, "mem_mb": None,
                            "error": str(e)[:1500]}
        r = res[name][m]
        print("  %-16s %-9s pn=%s t=%s mem=%sMB" %
              (name, m, r.get("pn"), r.get("time"), r.get("mem_mb")), flush=True)
    json.dump(res, open(JF, "w", encoding="utf-8"), indent=2)
print("saved", JF)
