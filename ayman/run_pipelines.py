import sys, json, time, warnings
from pathlib import Path
sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import hdbscan
from nan_bench import compute_lambda
from glosh_corrected import glosh_corrected
from pipeline1_shared_kdtree import SharedKDTreeAutoGlosh
from pipeline2_hnsw_fishdbc import HnswFishdbcAutoGlosh
from pipeline3_hnsw_sparse_hdbscan import HnswSparseHdbscanAutoGlosh
from pipeline4_hnsw_fasthdbscan import HnswFastHdbscanAutoGlosh

REPO = Path('/sessions/laughing-ecstatic-ptolemy/mnt/outlier_detection_final/paper1_repo/paper1_repo')
DS = REPO / 'datasets'

TAB = {
    'MVTec': ('CV_by_ViT', 'MVTec-AD_zipper'), 'HEPATITIS': ('Classical', '15_Hepatitis'),
    'LETTER': ('Classical', '20_letter'), 'PIMA': ('Classical', '29_Pima'),
    'STAMPS': ('Classical', '37_Stamps'), 'VERTEBRAL': ('Classical', '39_vertebral'),
    'VOWELS': ('Classical', '40_vowels'), 'WDBC': ('Classical', '43_WDBC'),
    'WINE': ('Classical', '45_wine'), 'WPBC': ('Classical', '46_WPBC'),
    'YEAST': ('Classical', '47_yeast'), 'BREASTW': ('Classical', '4_breastw'),
    'CARDIO': ('Classical', '6_cardio'), 'CARDIOGRAPHY': ('Classical', '7_Cardiotocography'),
    '20news': ('NLP_by_BERT', '20news_3'),
}
SYN = {
    'Anisotropic': {'G': 'global/anisotropic_1.csv', 'C': 'clumps/anisotropic_1.csv', 'L': 'local/anisotropic_8.csv'},
    'Banana': {'G': 'global/banana_1.csv', 'C': 'clumps/banana_1.csv', 'L': 'local/banana_4.csv'},
    'Circular': {'G': 'global/circular_1.csv', 'C': 'clumps/circular_1.csv', 'L': 'local/circular_7.csv'},
}


def tab_path(grp, d, v):
    if v == 'M':
        return DS / 'real' / grp / d / (d + '_test.csv')
    sub = {'G': 'global', 'C': 'cluster', 'L': 'local'}[v]
    return DS / 'semi-synthetic' / sub / grp / d / 'test.csv'


def load(path):
    df = pd.read_csv(path)
    if str(df.columns[0]).startswith('Unnamed') or df.columns[0] == '':
        df = df.drop(columns=df.columns[0])
    return df.iloc[:, :-1].values.astype(np.float64), df.iloc[:, -1].values.astype(int)


def pn(scores, y):
    no = int(y.sum())
    return float(y[np.argsort(scores)[-no:]].sum() / no) if no else 0.0


def baseline(X, y):
    t0 = time.perf_counter()
    lam = compute_lambda(X, 'M4')[0]
    m = int(max(2, min(lam, len(X) - 1)))
    cl = hdbscan.HDBSCAN(algorithm='generic', alpha=1.0, approx_min_span_tree=False,
                         gen_min_span_tree=True, metric='euclidean',
                         min_cluster_size=m, min_samples=m).fit(X)
    scores = glosh_corrected(cl)
    return {'lam': int(lam), 'pn': round(pn(scores, y), 4), 'time': round(time.perf_counter() - t0, 5)}


P1 = SharedKDTreeAutoGlosh()
P2 = HnswFishdbcAutoGlosh()
P3 = HnswSparseHdbscanAutoGlosh()
P4 = HnswFastHdbscanAutoGlosh()


def three(X, y):
    b = baseline(X, y)
    r1 = P1.run(X); r2 = P2.run(X); r3 = P3.run(X); r4 = P4.run(X)
    return {
        'n': int(len(X)), 'dim': int(X.shape[1]), 'nout': int(y.sum()),
        'baseline': b,
        'p1': {'lam': r1['lam'], 'pn': round(pn(r1['scores'], y), 4), 'time': round(r1['time'], 5)},
        'p2': {'lam': r2['lam'], 'pn': round(pn(r2['scores'], y), 4), 'time': round(r2['time'], 5)},
        'p3': {'lam': r3['lam'], 'pn': round(pn(r3['scores'], y), 4), 'time': round(r3['time'], 5)},
        'p4': {'lam': r4['lam'], 'pn': round(pn(r4['scores'], y), 4), 'time': round(r4['time'], 5)},
    }


res = {}
for name, (grp, d) in TAB.items():
    res[name] = {}
    for v in ['G', 'C', 'L', 'M']:
        X, y = load(tab_path(grp, d, v))
        res[name][v] = three(X, y)
        r = res[name][v]
        print("  %-12s %s: base %.3f/%.4fs | P1 %.3f/%.4fs | P2 %.3f/%.4fs" %
              (name, v, r['baseline']['pn'], r['baseline']['time'], r['p1']['pn'], r['p1']['time'], r['p2']['pn'], r['p2']['time']), flush=True)

for name, paths in SYN.items():
    res[name] = {}
    for v in ['G', 'C', 'L']:
        X, y = load(DS / 'synthetic' / paths[v])
        res[name][v] = three(X, y)
        r = res[name][v]
        print("  %-12s %s: base %.3f/%.4fs | P1 %.3f/%.4fs | P2 %.3f/%.4fs" %
              (name, v, r['baseline']['pn'], r['baseline']['time'], r['p1']['pn'], r['p1']['time'], r['p2']['pn'], r['p2']['time']), flush=True)

json.dump(res, open('pipeline_results.json', 'w'), indent=2)
print("saved pipeline_results.json")
