import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import hdbscan
import warnings

import data_loader as dl
from glosh_corrected import glosh_corrected
from baseline_auto_glosh_nne import precision_at_n

warnings.filterwarnings('ignore', message='An input array is constant; the correlation coefficient is not defined.')

sys.path.insert(0, str(Path('paper1_repo/paper1_repo')))
from utils import find_max_index
from find_elbow.elbow import ElbowMptsFinder

def run_auto_glosh_corrected(X, mmax=101):
    n = len(X)
    mmax = min(mmax, n - 1)

    profiles = []
    mpts_range = list(range(2, mmax + 1))

    for mpts in mpts_range:
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=mpts,
            min_samples=mpts,
            gen_min_span_tree=True
        )
        clusterer.fit(X)
        glosh = glosh_corrected(clusterer)
        profiles.append(glosh)

    profiles = np.column_stack(profiles)

    similarity = []
    for i in range(len(mpts_range) - 1):
        corr, _ = stats.pearsonr(profiles[:, i], profiles[:, i + 1])
        if np.isnan(corr):
            corr = 0.0
        similarity.append(1 - abs(corr))

    similarity = np.array(similarity)

    if len(similarity) > 2:
        sim_trunc = similarity[:-2] if len(profiles.T) < 100 else similarity
    else:
        sim_trunc = similarity

    arg = find_max_index(sim_trunc)
    if arg is None: arg = 0

    y_vals = similarity[arg:]
    x_vals = np.arange(len(y_vals))

    if len(y_vals) > 2:
        elbowf = ElbowMptsFinder(x_vals, y_vals)
        elbow_idx, _ = elbowf.find_elbow()
        mpts_star_idx = int(elbow_idx[0]) + arg + 1
    else:
        mpts_star_idx = arg + 1

    if mpts_star_idx >= len(mpts_range):
        mpts_star_idx = len(mpts_range) - 1

    mpts_star = mpts_range[mpts_star_idx]
    final_mpts = mpts_star + 2

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=final_mpts,
        min_samples=final_mpts,
        gen_min_span_tree=True
    )
    clusterer.fit(X)
    glosh_scores = glosh_corrected(clusterer)

    return {
        'mpts_star': mpts_star,
        'final_mpts': final_mpts,
        'glosh_scores': glosh_scores
    }

if __name__ == '__main__':
    datasets = [
        'MVTec-AD_zipper', 'HEPATITIS', 'LETTER', 'PIMA',
        'STAMPS', 'VOWELS', 'WPBC', 'YEAST',
        'BREASTW', 'CARDIO', 'CARDIOGRAPHY', '20news'
    ]

    print(f"{'Dataset':<20} {'N':>6} {'d':>4} {'mpts':>5} {'P@n(clean)':>10} {'P@n(artif)':>10} {'Time(s)'}")
    print("-" * 75)

    for d in datasets:
        try:

            rec_clean = dl.load_one(d, include_index_artifact=False)
            t0 = time.time()
            res_clean = run_auto_glosh_corrected(rec_clean.X)
            t1 = time.time()
            p_clean = precision_at_n(res_clean['glosh_scores'], rec_clean.y)

            rec_artif = dl.load_one(d, include_index_artifact=True)
            res_artif = run_auto_glosh_corrected(rec_artif.X)
            p_artif = precision_at_n(res_artif['glosh_scores'], rec_artif.y)

            print(f"{d:<20} {len(rec_clean.y):>6} {rec_clean.dim:>4} {res_clean['final_mpts']:>5} {p_clean:>10.4f} {p_artif:>10.4f} {t1-t0:7.2f}")
        except Exception as e:
            print(f"{d:<20} ERROR: {e}")
