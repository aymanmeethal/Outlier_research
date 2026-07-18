import sys, os, json, time, gc, warnings
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")
from pipeline1_shared_kdtree import SharedKDTreeAutoGlosh
from pipeline4_hnsw_fasthdbscan import HnswFastHdbscanAutoGlosh
from pipeline52_covertree import CoverTree2AutoGlosh

HERE = Path(__file__).resolve().parent
CAND = HERE / "candidates"
JF = HERE / "candidates_results.json"
RNG = np.random.RandomState(0)
CAP = 10000
# embeddings (cosine-native) -> L2 normalize; everything else -> StandardScaler
L2 = ("cifar", "fashion", "mnist-c", "mnist_c", "svhn", "agnews", "amazon",
      "imdb", "yelp", "20news", "embed", "mvtec")


def load(p):
    d = np.load(p, allow_pickle=True)
    return np.asarray(d["X"], float), np.asarray(d["y"]).astype(int).ravel()


def preprocess(X, name):
    if any(t in name.lower() for t in L2):
        return normalize(X, norm="l2"), "L2"
    return StandardScaler().fit_transform(X), "std"


def geometry(Xp, y):
    n, dim = Xp.shape
    binc = sum(1 for j in range(dim) if len(np.unique(Xp[:, j])) <= 2)
    if n > 6000:
        idx = RNG.choice(n, 6000, replace=False); Xs, ys = Xp[idx], y[idx]
    else:
        Xs, ys = Xp, y
    k = min(20, len(Xs) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xs)
    dsts, _ = nn.kneighbors(Xs)
    sc = dsts[:, 1:].mean(1)
    knn = roc_auc_score(ys, sc) if 0 < ys.sum() < len(ys) else float("nan")
    return round(binc / dim, 3), round(float(knn), 3)


def pn(s, y):
    k = int(y.sum())
    return float(y[np.argsort(-s)[:k]].sum() / k) if k else 0.0


def scoremetrics(scores, y, t, lam):
    scores = np.nan_to_num(np.asarray(scores, float), nan=0.0)
    return {"auroc": round(float(roc_auc_score(y, scores)), 4),
            "ap": round(float(average_precision_score(y, scores)), 4),
            "pn": round(pn(scores, y), 4), "time": round(t, 3), "lam": int(lam)}


P = {"p1": SharedKDTreeAutoGlosh(), "p4": HnswFastHdbscanAutoGlosh(), "p52": CoverTree2AutoGlosh()}
methods = [a for a in sys.argv[1:] if a in P] or ["p1", "p4", "p52"]
res = json.loads(open(JF, encoding="utf-8").read()) if os.path.exists(JF) else {}

files = sorted(CAND.glob("*.npz")) if CAND.exists() else []
if not files:
    print("Put candidate .npz files in:", CAND); sys.exit(0)

for f in files:
    name = f.stem
    try:
        X, y = load(f)
    except Exception as e:
        print("  SKIP %s (%s)" % (name, str(e)[:60])); continue
    n_full = len(X)
    if n_full > CAP:
        pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
        kpos = min(len(pos), max(100, int(round(CAP * len(pos) / max(1, len(y))))))
        kneg = min(len(neg), CAP - kpos)
        sel = np.concatenate([RNG.choice(pos, kpos, replace=False),
                              RNG.choice(neg, kneg, replace=False)])
        RNG.shuffle(sel); X, y = X[sel], y[sel]
    Xp, pp = preprocess(X, name)
    Xp = np.ascontiguousarray(Xp, dtype=np.float64)
    binfrac, knn = geometry(Xp, y)
    keep = "KEEP" if (binfrac < 0.30 and knn >= 0.75) else "drop"
    rec = res.setdefault(name, {})
    rec.update({"n": int(len(X)), "n_full": int(n_full), "dim": int(X.shape[1]), "anom": round(100 * y.mean(), 2),
                "prep": pp, "bin_frac": binfrac, "knn_auroc": knn, "verdict": keep})
    print("  %-22s n=%6d%s d=%4d anom=%4.1f%% bin=%3.0f%% KNN=%.3f -> %s"
          % (name, len(X), ("(cap)" if n_full > CAP else "     "), X.shape[1], 100 * y.mean(), 100 * binfrac, knn, keep), flush=True)
    for m in methods:
        try:
            t0 = time.perf_counter(); r = P[m].run(Xp); t = time.perf_counter() - t0
            rec[m] = scoremetrics(r["scores"], y, t, r.get("lam", 0))
            print("      %-4s AUROC=%.4f AP=%.4f P@n=%.4f t=%.2fs"
                  % (m, rec[m]["auroc"], rec[m]["ap"], rec[m]["pn"], rec[m]["time"]), flush=True)
        except Exception as e:
            rec[m] = {"error": str(e)[:300]}
            print("      %-4s ERROR %s" % (m, str(e)[:80]), flush=True)
    gc.collect()
    json.dump(res, open(JF, "w", encoding="utf-8"), indent=2)
print("saved", JF)
