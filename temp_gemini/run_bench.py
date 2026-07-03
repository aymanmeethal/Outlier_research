import sys, json, os, warnings
sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
import numpy as np
from repro_compare import variant_path, load_csv
from nan_bench import MODELS, compute_lambda, hdbscan_pn, knn_pn

VARIANTS = ['G', 'C', 'L', 'M']
JF = 'nan_bench_results.json'
res = json.load(open(JF)) if os.path.exists(JF) else {}
for name in sys.argv[1:]:
    res.setdefault(name, {})
    for v in VARIANTS:
        X, y, _ = load_csv(variant_path(name, v), artifact=False)
        rec = {'n': int(len(X)), 'nout': int(y.sum())}
        for md in MODELS:
            lam, ms = compute_lambda(X, md)
            rec[md] = {'lam': lam, 'ms': round(float(ms), 3),
                       'hdb': round(hdbscan_pn(X, y, lam), 4),
                       'knn': round(knn_pn(X, y, lam), 4)}
        res[name][v] = rec
        print(f"  {name:14s} {v}: n={rec['n']:4d} " + " ".join(f"{md}={rec[md]['lam']}" for md in MODELS), flush=True)
    json.dump(res, open(JF, 'w'), indent=2)
print("saved", sys.argv[1:])
