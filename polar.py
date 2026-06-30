from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import linregress

_PAPER1_DIRS = [
    Path(__file__).parent / 'paper1_repo' / 'paper1_repo',
    Path('/tmp/paper1_repo'),
]
for _d in _PAPER1_DIRS:
    if _d.is_dir() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from find_knee.knee import KneeThersholdFinder
from utils import line_through_points

try:
    from intersect import intersection as _intersect_fn
    _HAS_INTERSECT = True
except ImportError:
    _HAS_INTERSECT = False

def polar(
    glosh_scores: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    scores = np.asarray(glosh_scores, dtype=np.float64)
    n = len(scores)

    sorted_scores = np.sort(scores)
    indexes = list(range(n))

    kneeThres = KneeThersholdFinder(indexes, sorted_scores.tolist())
    knee_arr, magnitudes = kneeThres.find_knee()
    knee_idx  = int(knee_arr[0])
    knee_threshold = float(sorted_scores[knee_idx])

    if not _HAS_INTERSECT:
        warnings.warn(
            "polar: 'intersect' package not found. "
            "Install with: pip install intersect. "
            "Falling back to raw knee_threshold.",
            RuntimeWarning, stacklevel=2,
        )
        adjusted = knee_threshold
    else:

        intersections = kneeThres.find_intersection_points()

        cleaned_x = kneeThres.data[0]
        matches = np.where(cleaned_x == knee_idx)[0]
        if len(matches) == 0:

            pos_in_cleaned = int(np.argmin(np.abs(cleaned_x - knee_idx)))
        else:
            pos_in_cleaned = int(matches[0])

        intersect = intersections[pos_in_cleaned]
        x0 = float(intersect[0][0])
        y0 = float(intersect[1][0])

        slope, intercept, *_ = linregress(indexes, sorted_scores)
        x2 = float(indexes[-1])
        y2 = slope * x2 + intercept

        x_line, y_line = line_through_points(x0, y0, x2, y2)

        result = _intersect_fn(
            np.array(indexes, dtype=float),
            sorted_scores,
            x_line,
            y_line,
        )
        x_intersects = result[0]

        if len(x_intersects) == 0:
            adjusted = knee_threshold
        else:
            idx_adj = int(round(float(x_intersects[-1])))
            idx_adj = max(0, min(idx_adj, n - 1))
            adjusted = float(sorted_scores[idx_adj])

    labels = (scores >= adjusted).astype(int)
    return knee_threshold, adjusted, labels

if __name__ == '__main__':
    import importlib.util
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import hdbscan
    from glosh_corrected import glosh_corrected

    spec = importlib.util.spec_from_file_location(
        'data_loader', Path(__file__).parent / 'data_loader.py'
    )
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)

    for name in ['PIMA', 'HEPATITIS', 'CARDIO', 'STAMPS']:
        ds = dl.load_one(name)
        X, y = ds.X, ds.y
        mpts = 5
        cl = hdbscan.HDBSCAN(algorithm='generic', alpha=1.0, approx_min_span_tree=False,
            gen_min_span_tree=True, metric='euclidean',
            min_cluster_size=mpts, min_samples=mpts)
        cl.fit(X)
        scores = glosh_corrected(cl)
        knee_thr, adj_thr, labels = polar(scores)
        n_out = int(y.sum())
        p = float(np.sum(y[np.argsort(scores)[-n_out:]]) / n_out)
        tp = int(np.sum((labels==1)&(y==1))); fp = int(np.sum((labels==1)&(y==0)))
        print(f"{name:<14} P@{n_out}={p:.3f}  adj_thr={adj_thr:.3f}  "
              f"pred={int(labels.sum())}  TP={tp}  FP={fp}")
