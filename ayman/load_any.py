import numpy as np
import pandas as pd

_YMAP = {'yes': 1, 'no': 0, "'yes'": 1, "'no'": 0, 'anomaly': 1, 'normal': 0,
         'outlier': 1, 'inlier': 0, 'o': 1, 'n': 0, 'true': 1, 'false': 0}
_YCOLS = ['class', 'label', 'labels', 'y', 'target', 'is_anomaly', 'anomaly', 'ground_truth']
_DROP = ('id', 'index', 'outlier', 'ids', 'timestamp', 'time', 'date')


def load_any(path, normalize=False, nrows=None):
    path = str(path)
    if path.endswith('.npz'):
        d = np.load(path)
        X = d['X'].astype(np.float64)
        y = d['y'].astype(int)
    else:
        df = pd.read_csv(path, nrows=nrows)
        cols = list(df.columns)
        low = {str(c).lower(): c for c in cols}
        ycol = next((low[c] for c in _YCOLS if c in low), cols[-1])
        yc = df[ycol]
        if yc.dtype == object:
            yc = yc.astype(str).str.strip().str.lower().map(_YMAP)
        y = pd.to_numeric(yc, errors='coerce').fillna(0).astype(int).values
        drop = [ycol] + [c for c in cols if c != ycol and
                         (str(c).lower().startswith('unnamed') or str(c).lower() in _DROP)]
        Xdf = df.drop(columns=[c for c in drop if c in df.columns]).select_dtypes(include=[np.number])
        X = Xdf.values.astype(np.float64)
    if nrows and len(X) > nrows:
        X, y = X[:nrows], y[:nrows]
    if normalize:
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        nrm[nrm == 0] = 1.0
        X = X / nrm
    return X, y
