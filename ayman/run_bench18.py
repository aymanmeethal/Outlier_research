import sys, json, warnings
from pathlib import Path
sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from nan_bench import MODELS, compute_lambda, hdbscan_pn, knn_pn

REPO = Path('/sessions/laughing-ecstatic-ptolemy/mnt/outlier_detection_final/paper1_repo/paper1_repo')
DS = REPO / 'datasets'

TAB = {
    'MVTec':        ('CV_by_ViT',   'MVTec-AD_zipper'),
    'HEPATITIS':    ('Classical',   '15_Hepatitis'),
    'LETTER':       ('Classical',   '20_letter'),
    'PIMA':         ('Classical',   '29_Pima'),
    'STAMPS':       ('Classical',   '37_Stamps'),
    'VERTEBRAL':    ('Classical',   '39_vertebral'),
    'VOWELS':       ('Classical',   '40_vowels'),
    'WDBC':         ('Classical',   '43_WDBC'),
    'WINE':         ('Classical',   '45_wine'),
    'WPBC':         ('Classical',   '46_WPBC'),
    'YEAST':        ('Classical',   '47_yeast'),
    'BREASTW':      ('Classical',   '4_breastw'),
    'CARDIO':       ('Classical',   '6_cardio'),
    'CARDIOGRAPHY': ('Classical',   '7_Cardiotocography'),
    '20news':       ('NLP_by_BERT', '20news_3'),
}
SYN = {
    'Anisotropic': {'G': 'global/anisotropic_1.csv', 'C': 'clumps/anisotropic_1.csv', 'L': 'local/anisotropic_8.csv'},
    'Banana':      {'G': 'global/banana_1.csv',      'C': 'clumps/banana_1.csv',      'L': 'local/banana_4.csv'},
    'Circular':    {'G': 'global/circular_1.csv',    'C': 'clumps/circular_1.csv',    'L': 'local/circular_7.csv'},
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
    X = df.iloc[:, :-1].values.astype(np.float64)
    y = df.iloc[:, -1].values.astype(int)
    return X, y

def metrics(X, y):
    rec = {'n': int(len(X)), 'nout': int(y.sum())}
    for md in MODELS:
        lam, ms = compute_lambda(X, md)
        rec[md] = {'lam': lam, 'ms': round(float(ms), 3),
                   'hdb': round(hdbscan_pn(X, y, lam), 4),
                   'knn': round(knn_pn(X, y, lam), 4)}
    return rec

res = {}
for name, (grp, d) in TAB.items():
    res[name] = {}
    for v in ['G', 'C', 'L', 'M']:
        X, y = load(tab_path(grp, d, v))
        res[name][v] = metrics(X, y)
        print("  %-12s %s: n=%4d algo2=%d" % (name, v, res[name][v]['n'], res[name][v]['algo2']['lam']), flush=True)

for name, paths in SYN.items():
    res[name] = {}
    for v in ['G', 'C', 'L']:
        X, y = load(DS / 'synthetic' / paths[v])
        res[name][v] = metrics(X, y)
        print("  %-12s %s: n=%4d algo2=%d" % (name, v, res[name][v]['n'], res[name][v]['algo2']['lam']), flush=True)

json.dump(res, open('nan_bench_results18.json', 'w'), indent=2)
print("saved nan_bench_results18.json")
