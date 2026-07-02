from __future__ import annotations

from collections import namedtuple
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

DatasetRecord = namedtuple(
    'DatasetRecord',
    ['X', 'y', 'name', 'dim', 'regime', 'outlier_type']
)

_HERE = Path(__file__).parent

_PAPER1_CANDIDATES = [
    _HERE / 'paper1_repo' / 'datasets',
    _HERE / 'paper1_repo' / 'paper1_repo' / 'datasets',
    _HERE.parent / 'paper1_repo' / 'paper1_repo' / 'datasets',
    Path('/tmp/paper1_repo/datasets'),
]

_NPZ_FILES = {
    'AgNews': _HERE / 'agnews_0.npz',
    'Amazon': _HERE / 'amazon.npz',
    'Yelp':   _HERE / 'yelp.npz',
}

_CSV_DATASETS = [

    ('STAMPS',          'real/Classical/37_Stamps/37_Stamps_test.csv',                     'low',  'Mixed'),
    ('PIMA',            'real/Classical/29_Pima/29_Pima_test.csv',                         'low',  'Mixed'),
    ('YEAST',           'real/Classical/47_yeast/47_yeast_test.csv',                       'low',  'Mixed'),
    ('BREASTW',         'real/Classical/4_breastw/4_breastw_test.csv',                     'low',  'Mixed'),
    ('VOWELS',          'real/Classical/40_vowels/40_vowels_test.csv',                     'low',  'Mixed'),

    ('HEPATITIS',       'real/Classical/15_Hepatitis/15_Hepatitis_test.csv',               'mid',  'Mixed'),
    ('CARDIO',          'real/Classical/6_cardio/6_cardio_test.csv',                       'mid',  'Mixed'),
    ('CARDIOGRAPHY',    'real/Classical/7_Cardiotocography/7_Cardiotocography_test.csv',   'mid',  'Mixed'),
    ('LETTER',          'real/Classical/20_letter/20_letter_test.csv',                     'mid',  'Mixed'),
    ('WPBC',            'real/Classical/46_WPBC/46_WPBC_test.csv',                         'mid',  'Mixed'),

    ('20news',          'real/NLP_by_BERT/20news_3/20news_3_test.csv',                     'high', 'Mixed'),
    ('MVTec-AD_zipper', 'real/CV_by_ViT/MVTec-AD_zipper/MVTec-AD_zipper_test.csv',        'high', 'Mixed'),
]

_NPZ_CATALOGUE = [

    ('AgNews', 'AgNews', 'high', 'Mixed'),
    ('Amazon', 'Amazon', 'high', 'Mixed'),
    ('Yelp',   'Yelp',   'high', 'Mixed'),
]

ALL_NAMES = [n for n, *_ in _CSV_DATASETS] + [n for n, *_ in _NPZ_CATALOGUE]

def _find_paper1_root() -> Path:
    for p in _PAPER1_CANDIDATES:
        if p.is_dir():
            return p
    raise FileNotFoundError(
        "Paper 1 dataset directory not found. "
        "Clone https://github.com/NeuralClassifier/ParameterFree-HDBSCAN-Outlier-Detection "
        "to paper1_repo/ next to data_loader.py, or to /tmp/paper1_repo/."
    )

def _load_csv(path: Path, include_index_artifact: bool):
    if not path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {path}")
    if include_index_artifact:
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(path, index_col=0)
    X = df.iloc[:, :-1].values.astype(np.float64)
    y = df.iloc[:, -1].values.astype(int)
    return X, y

def _load_npz(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset .npz not found: {path}\n"
            "Place agnews_0.npz, amazon.npz, yelp.npz in the same directory "
            f"as data_loader.py ({_HERE})."
        )
    data = np.load(path, allow_pickle=True)
    X = data['X'].astype(np.float64)
    y = data['y'].astype(int)
    return X, y

def load_all(
    include_index_artifact: bool = False,
    names: Optional[List[str]] = None,
    repo_root=None,
) -> List[DatasetRecord]:
    paper1_root = Path(repo_root) if repo_root else _find_paper1_root()
    records: List[DatasetRecord] = []

    for (name, rel, regime, otype) in _CSV_DATASETS:
        if names is not None and name not in names:
            continue
        X, y = _load_csv(paper1_root / rel, include_index_artifact)
        records.append(DatasetRecord(
            X=X, y=y, name=name, dim=X.shape[1],
            regime=regime, outlier_type=otype,
        ))

    for (name, npz_key, regime, otype) in _NPZ_CATALOGUE:
        if names is not None and name not in names:
            continue
        X, y = _load_npz(_NPZ_FILES[npz_key])
        records.append(DatasetRecord(
            X=X, y=y, name=name, dim=X.shape[1],
            regime=regime, outlier_type=otype,
        ))

    return records

def load_one(
    name: str,
    include_index_artifact: bool = False,
    repo_root=None,
) -> DatasetRecord:
    if name not in ALL_NAMES:
        raise ValueError(
            f"Unknown dataset '{name}'. Known names: {ALL_NAMES}"
        )
    return load_all(
        include_index_artifact=include_index_artifact,
        names=[name],
        repo_root=repo_root,
    )[0]

def subsample(record: DatasetRecord, n: int, seed: int = 42) -> DatasetRecord:
    n_total = len(record.y)
    if n >= n_total:
        return record

    rng = np.random.default_rng(seed)
    inlier_idx  = np.where(record.y == 0)[0]
    outlier_idx = np.where(record.y == 1)[0]

    ratio = len(outlier_idx) / n_total
    n_out = max(1, round(n * ratio))
    n_in  = n - n_out

    n_out = min(n_out, len(outlier_idx))
    n_in  = min(n_in,  len(inlier_idx))

    chosen = np.sort(np.concatenate([
        rng.choice(inlier_idx,  size=n_in,  replace=False),
        rng.choice(outlier_idx, size=n_out, replace=False),
    ]))

    return DatasetRecord(
        X=record.X[chosen],
        y=record.y[chosen],
        name=record.name,
        dim=record.dim,
        regime=record.regime,
        outlier_type=record.outlier_type,
    )

if __name__ == '__main__':
    print("=" * 68)
    print("Loading all 15 datasets  (include_index_artifact=False)")
    print("=" * 68)
    records = load_all()

    hdr = f"{'Name':<22} {'N':>6} {'Dim':>5} {'#Out':>5} {'Ratio':>6}  {'Regime'}"
    print(hdr)
    print('-' * len(hdr))
    prev = None
    for r in records:
        n_out = int(r.y.sum())
        ratio = n_out / len(r.y) * 100
        if prev and r.regime != prev:
            print()
        print(f"{r.name:<22} {r.X.shape[0]:>6} {r.dim:>5} {n_out:>5} {ratio:>5.1f}%  {r.regime}")
        prev = r.regime

    print(f"\nTotal: {len(records)} datasets loaded.")

    print("\n--- subsample() demo: AgNews 10000 -> 1000 ---")
    ag  = load_one('AgNews')
    sub = subsample(ag, n=1000, seed=42)
    print(f"  Before: N={len(ag.y)},  #out={int(ag.y.sum())},  ratio={int(ag.y.sum())/len(ag.y)*100:.1f}%")
    print(f"  After : N={len(sub.y)}, #out={int(sub.y.sum())}, ratio={int(sub.y.sum())/len(sub.y)*100:.1f}%")

    p_ok  = load_one('PIMA', include_index_artifact=False)
    p_art = load_one('PIMA', include_index_artifact=True)
    print(f"\nPIMA dim: correct={p_ok.dim}, with-artifact={p_art.dim} (adds row-index col)")

    try:
        load_one('NONEXISTENT')
    except ValueError as e:
        print(f"\nExpected ValueError: {str(e)[:80]}")
