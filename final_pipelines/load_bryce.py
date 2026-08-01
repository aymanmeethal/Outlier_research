import os
import numpy as np
import pandas as pd

DEFAULT_CSV = 'Bryce_et_al_Quantitative_Dataset_Normalised_with_TSNE.csv'


def load_bryce_dataset(csv_path=None):
    if csv_path is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        csv_path = os.path.join(root, 'archive (11)', DEFAULT_CSV)
    df = pd.read_csv(csv_path)
    clusters = df['clusters'].astype(str).str.strip().str.strip('"')
    y = (clusters != '1').astype(np.int64).values
    zcols = [c for c in df.columns if c.endswith('.z')]
    X = df[zcols].apply(pd.to_numeric, errors='coerce').values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    keep = X.std(axis=0) > 1e-12
    X = np.ascontiguousarray(X[:, keep])
    return X, y


if __name__ == '__main__':
    X, y = load_bryce_dataset()
    print('Bryce: X=%s  outliers=%d (%.2f%%)  inliers=%d' % (str(X.shape), int(y.sum()), 100*y.mean(), int((y==0).sum())))
