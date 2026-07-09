"""
Cover Tree — Optimised Cython implementation.

Simplified cover tree with nearest-ancestor insertion, based on
"Faster Cover Trees" (Izbicki & Shelton, ICML 2015).

Quick start::

    from CoverTree import CoverTree
    import numpy as np

    X = np.random.randn(1000, 10)
    tree = CoverTree.build(X)

    idx, dist = tree.find_nearest_neighbor(X[0])
    idxs, dists = tree.find_k_nearest_neighbors(X[0], k=5)
"""

from ._cover_tree import CoverTree, CoverTreeNode

__all__ = ["CoverTree", "CoverTreeNode"]
