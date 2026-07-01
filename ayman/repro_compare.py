import sys, warnings, time, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
warnings.filterwarnings('ignore')

REPO = Path('/sessions/laughing-ecstatic-ptolemy/mnt/outlier_detection_final/paper1_repo/paper1_repo')
PROJ = Path('/sessions/laughing-ecstatic-ptolemy/mnt/outlier_detection_final')
DSROOT = REPO / 'datasets'

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(PROJ))
from find_elbow.elbow import ElbowMptsFinder
from utils import find_max_index
from nan_search import nan_search
from glosh_corrected import glosh_corrected
import hdbscan as H

DATASETS = {
    'STAMPS':       ('Classical',   '37_Stamps'),
    'PIMA':         ('Classical',   '29_Pima'),
    'YEAST':        ('Classical',   '47_yeast'),
    'BREASTW':      ('Classical',   '4_breastw'),
    'VOWELS':       ('Classical',   '40_vowels'),
    'HEPATITIS':    ('Classical',   '15_Hepatitis'),
    'CARDIO':       ('Classical',   '6_cardio'),
    'CARDIOGRAPHY': ('Classical',   '7_Cardiotocography'),
    'LETTER':       ('Classical',   '20_letter'),
    'WPBC':         ('Classical',   '46_WPBC'),
    '20news':       ('NLP_by_BERT', '20news_3'),
    'MVTec':        ('CV_by_ViT',   'MVTec-AD_zipper'),
}

def variant_path(name, variant):
    grp, d = DATASETS[name]
    if variant == 'M':
        return DSROOT / 'real' / grp / d / f'{d}_test.csv'
    sub = {'G': 'global', 'C': 'cluster', 'L': 'local'}[variant]
    return DSROOT / 'semi-synthetic' / sub / grp / d / 'test.csv'

def load_csv(path, artifact):
    df = pd.read_csv(path)
    has_idx = (str(df.columns[0]).startswith('Unnamed') or df.columns[0] == '')
    if has_idx and not artifact:
        df = df.drop(columns=df.columns[0])
    X = df.iloc[:, :-1].values.astype(np.float64)
    y = df.iloc[:, -1].values.astype(int)
    return X, y, has_idx

def hdb(X, mpts):
    return H.HDBSCAN(algorithm='generic', alpha=1.0, approx_min_span_tree=False,
                     gen_min_span_tree=True, metric='euclidean',
                     min_cluster_size=int(mpts), min_samples=int(mpts)).fit(X)

def pn(scores, y):
    n = int(y.sum())
    if n == 0:
        return float('nan')
    return float(y[np.argsort(scores)[-n:]].sum() / n)

def method_nne(X, y):
    lam = nan_search(X)
    mpts = max(2, int(lam))
    cl = hdb(X, mpts)
    g = glosh_corrected(cl)
    return pn(g, y), lam, mpts

def method_corrected(X, y, mmax=100, profile_glosh='corrected'):
    n = len(X)
    hi = min(mmax, n - 1)
    if hi < 4:

        cl = hdb(X, 2); return pn(glosh_corrected(cl), y), 2
    profs = []
    mvals = list(range(2, hi + 1))
    for m in mvals:
        cl = hdb(X, m)
        if profile_glosh == 'corrected':
            g = glosh_corrected(cl)
        else:
            g = np.nan_to_num(cl.outlier_scores_, nan=0.0)
        profs.append(g)
    P = np.array(profs)
    sim = []
    for i in range(len(mvals) - 1):
        r = stats.pearsonr(P[i], P[i + 1])[0]
        if np.isnan(r):
            r = 1.0
        sim.append(1 - abs(r))
    sim = np.array(sim[:-2] if n < 100 and len(sim) > 3 else sim)
    if len(sim) < 3:
        mpts_star = mvals[0]
    else:
        arg = find_max_index(sim)
        tail = sim[arg:]
        if len(tail) <= 2:
            mpts_star = mvals[arg]
        else:
            elbowf = ElbowMptsFinder(list(range(len(tail))), tail)
            elbow_idx, _ = elbowf.find_elbow()

            mpts_star = int(elbow_idx[0]) + arg + 2
    mpts_final = mpts_star + 2
    mpts_final = min(max(2, mpts_final), n - 1)
    cl = hdb(X, mpts_final)
    return pn(glosh_corrected(cl), y), mpts_star

PAPER2 = {

    'MVTec':        {'C': (1.0,1.0,1.0,0.28), 'N': (1.0,1.0,1.0,0.41)},
    'HEPATITIS':    {'C': (1.0,1.0,1.0,0.25), 'N': (1.0,1.0,1.0,0.25)},
    'LETTER':       {'C': (1.0,1.0,0.83,0.06),'N': (1.0,0.0,0.75,0.0)},
    'PIMA':         {'C': (1.0,1.0,1.0,0.5),  'N': (1.0,1.0,1.0,0.31)},
    'STAMPS':       {'C': (1.0,1.0,0.33,0.27),'N': (1.0,1.0,0.33,0.18)},
    'VOWELS':       {'C': (1.0,1.0,1.0,0.0),  'N': (1.0,1.0,1.0,0.0)},
    'WPBC':         {'C': (1.0,0.5,1.0,0.25), 'N': (1.0,1.0,1.0,0.31)},
    'YEAST':        {'C': (1.0,0.2,0.1,0.33), 'N': (1.0,0.2,0.1,0.36)},
    'BREASTW':      {'C': (0.25,0.25,0.0,0.67),'N':(1.0,0.0,0.0,0.45)},
    'CARDIO':       {'C': (1.0,0.76,0.82,0.45),'N':(1.0,0.82,0.82,0.17)},
    'CARDIOGRAPHY': {'C': (1.0,1.0,0.81,0.33),'N': (1.0,0.0,0.81,0.27)},
    '20news':       {'C': (1.0,1.0,1.0,0.0),  'N': (1.0,1.0,1.0,0.0)},
}
VARS = ['G', 'C', 'L', 'M']

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'nne'
    out = {}
    t0 = time.time()
    for name in DATASETS:
        out[name] = {}
        for v in VARS:
            p = variant_path(name, v)

            for art in ([False, True] if v == 'M' else [False]):
                X, y, has_idx = load_csv(p, art)
                key = f'{v}{"_art" if art else ""}'
                rec = {'n': len(X), 'd': X.shape[1], 'nout': int(y.sum()), 'has_idx': has_idx}
                if mode in ('nne', 'both'):
                    pnv, lam, mpts = method_nne(X, y)
                    rec['nne_pn'] = round(pnv, 4) if pnv==pnv else None
                    rec['nne_lambda'] = lam; rec['nne_mpts'] = mpts
                if mode in ('corr', 'both'):
                    pcv, ms = method_corrected(X, y)
                    rec['corr_pn'] = round(pcv, 4) if pcv==pcv else None
                    rec['corr_mpts_star'] = ms
                out[name][key] = rec
                print(f"  {name:14s} {key:6s} n={len(X):4d} d={X.shape[1]:4d} nout={int(y.sum()):3d} "
                      + (f"NNE_pn={rec.get('nne_pn')} (λ={rec.get('nne_lambda')})" if 'nne_pn' in rec else '')
                      + (f"  CORR_pn={rec.get('corr_pn')} (m*={rec.get('corr_mpts_star')})" if 'corr_pn' in rec else ''),
                      flush=True)
    json.dump(out, open(f'/sessions/laughing-ecstatic-ptolemy/mnt/outputs/results_{mode}.json','w'), indent=2)
    print(f"\nDONE {mode} in {time.time()-t0:.1f}s -> results_{mode}.json")
