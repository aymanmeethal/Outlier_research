import sys, json, warnings
sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
from repro_compare import variant_path, load_csv
from nan_bench import compute_lambda, hdbscan_pn, knn_pn
NAMEKEY = {'MVTec-AD_zipper': 'MVTec'}
R = json.load(open('nan_bench_results.json'))
for name in R:
    key = NAMEKEY.get(name, name)
    for v in R[name]:
        if 'enan' in R[name][v]:
            continue
        X, y, _ = load_csv(variant_path(key, v), artifact=False)
        lam, ms = compute_lambda(X, 'enan')
        R[name][v]['enan'] = {'lam': lam, 'ms': round(float(ms), 3),
                              'hdb': round(hdbscan_pn(X, y, lam), 4),
                              'knn': round(knn_pn(X, y, lam), 4)}
    print('  done', name, flush=True)
json.dump(R, open('nan_bench_results.json', 'w'), indent=2)
print('added ENaN to all')
