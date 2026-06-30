from __future__ import annotations

from collections import defaultdict
from typing import Union

import numpy as np

def glosh_from_condensed(raw_tree: np.ndarray) -> np.ndarray:
    n = int(raw_tree['parent'].min())

    children_of: dict[int, list[tuple[int, float, int]]] = defaultdict(list)
    for row in raw_tree:
        children_of[int(row['parent'])].append(
            (int(row['child']), float(row['lambda_val']), int(row['child_size']))
        )

    lambda_max_cache: dict[int, float] = {}

    def get_lambda_max(cid: int) -> float:
        if cid in lambda_max_cache:
            return lambda_max_cache[cid]
        rows = children_of.get(cid)
        if not rows:
            lambda_max_cache[cid] = 0.0
            return 0.0

        val = max(lv for _, lv, _ in rows)

        for child, lv, cs in rows:
            if cs > 1:
                val = max(val, get_lambda_max(child))
        lambda_max_cache[cid] = val
        return val

    all_clusters = (
        set(int(r['parent']) for r in raw_tree)
        | set(int(r['child']) for r in raw_tree if r['child_size'] > 1)
    )
    for cid in all_clusters:
        get_lambda_max(cid)

    glosh = np.zeros(n, dtype=np.float64)
    for row in raw_tree:
        if int(row['child_size']) != 1:
            continue
        pt  = int(row['child'])
        par = int(row['parent'])
        lv  = float(row['lambda_val'])
        lmax = lambda_max_cache.get(par, lv)
        if lmax > 0.0:
            glosh[pt] = max(0.0, (lmax - lv) / lmax)

    return glosh

def glosh_corrected(clusterer) -> np.ndarray:
    raw = clusterer.condensed_tree_._raw_tree
    return glosh_from_condensed(raw)

def sort_mst_with_tiebreak(mst_edges: np.ndarray) -> np.ndarray:
    mst = np.array(mst_edges, dtype=np.float64)

    order = np.argsort(mst[:, 2], kind='stable')
    mst = mst[order]

    n_nodes = int(mst[:, :2].max()) + 1
    parent = list(range(n_nodes))
    size   = [1] * n_nodes

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def component_size(x):
        return size[find(x)]

    result = []
    i = 0
    while i < len(mst):

        w = mst[i, 2]
        j = i
        while j < len(mst) and mst[j, 2] == w:
            j += 1
        group = mst[i:j]

        if len(group) == 1:
            result.append(group[0])
        else:

            cc, pc = [], []
            for edge in group:
                u, v = int(edge[0]), int(edge[1])
                if component_size(u) > 1 and component_size(v) > 1:
                    cc.append(edge)
                else:
                    pc.append(edge)
            for edge in cc + pc:
                result.append(edge)

        for edge in result[-len(group):]:
            u, v, _ = int(edge[0]), int(edge[1]), edge[2]
            ru, rv = find(u), find(v)
            if ru != rv:
                if size[ru] < size[rv]:
                    ru, rv = rv, ru
                parent[rv] = ru
                size[ru] += size[rv]

        i = j

    return np.array(result)

if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import importlib.util
    import hdbscan

    spec = importlib.util.spec_from_file_location(
        'data_loader', Path(__file__).parent / 'data_loader.py'
    )
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)

    print(f"{'Dataset':<16} {'mpts':>5} {'sub-clusters':>13} {'max_diff':>10} "
          f"{'n_impr':>7} {'P@n_stock':>10} {'P@n_corr':>9} {'delta':>7}")
    print('-' * 80)

    for name in ['PIMA', 'CARDIO', 'CARDIOGRAPHY', 'LETTER', 'YEAST']:
        ds = dl.load_one(name)
        X, y = ds.X, ds.y
        mpts = 5
        cl = hdbscan.HDBSCAN(
            algorithm='generic', alpha=1.0, approx_min_span_tree=False,
            gen_min_span_tree=True, metric='euclidean',
            min_cluster_size=mpts, min_samples=mpts
        )
        cl.fit(X)
        raw = cl.condensed_tree_._raw_tree
        n_sub = int(np.sum(raw['child_size'] > 1))

        stock = np.nan_to_num(cl.outlier_scores_, nan=0)
        corr  = glosh_corrected(cl)

        diffs = corr - stock
        n_out = int(y.sum())
        p_s = float(np.sum(y[np.argsort(stock)[-n_out:]]) / n_out)
        p_c = float(np.sum(y[np.argsort(corr)[-n_out:]]) / n_out)
        print(f"{name:<16} {mpts:>5} {n_sub:>13} {diffs.max():>10.4f} "
              f"{int(np.sum(diffs>1e-6)):>7} {p_s:>10.4f} {p_c:>9.4f} {p_c-p_s:>+7.4f}")
