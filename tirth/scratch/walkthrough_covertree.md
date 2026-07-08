# Cover Tree Implementation — Walkthrough

## What was built

A fully optimized **Simplified Cover Tree with Nearest-Ancestor insertion** in Cython, based on three research papers:

1. **Beygelzimer et al. (2006)** — original invariants (covering, separation, leveling)
2. **Kollar (FastNN)** — corrected insertion bug from the original
3. **Izbicki & Shelton (ICML 2015)** — simplified tree (exactly n nodes) + nearest-ancestor invariant + post-construction optimizations

Plus the **HLearn Haskell** reference implementation for optimization strategies.

## Files Created

| File                                                                                                               | Lines | Purpose                    |
| ------------------------------------------------------------------------------------------------------------------ | ----- | -------------------------- |
| [\_cover_tree.pyx](file:///e:/Research_paper/Implementation/Outlier_research/tirth/CoverTree/_cover_tree.pyx)      | 1077  | Core Cython implementation |
| [setup.py](file:///e:/Research_paper/Implementation/Outlier_research/tirth/CoverTree/setup.py)                     | 35    | Build configuration        |
| [**init**.py](file:///e:/Research_paper/Implementation/Outlier_research/tirth/CoverTree/__init__.py)               | 16    | Package exports            |
| [test_cover_tree.py](file:///e:/Research_paper/Implementation/Outlier_research/tirth/CoverTree/test_cover_tree.py) | 604   | Test suite (22 tests)      |

## Architecture

### Node Structure (`CoverTreeNode`)

Each node stores exactly one data point (by index). Key fields:

- `point_index` — index into shared data array
- `level` — scale level (covdist = base^level)
- `children` — child nodes list
- `max_dist` — max distance to any descendant (pruning bound)
- `num_descendants` — subtree size
- `parent_dist` — cached distance to parent

### Tree Structure (`CoverTree`)

- Stores data as C-contiguous `double[:, ::1]` memoryview for zero-copy distance computation
- Configurable `base` (default 1.3 per the Faster CoverTrees paper)
- Supports `euclidean`, `manhattan`, `chebyshev` metrics
- All distance functions are pure C (`nogil`)
- Max-heap for k-NN is implemented as a C struct with `nogil` operations

### Operations Implemented

| Operation           | Method                                        | Algorithm Source                                    |
| ------------------- | --------------------------------------------- | --------------------------------------------------- |
| **Build**           | `CoverTree.build(data)`                       | Simplified insertion (Alg. 2, Faster CoverTrees)    |
| **Insert**          | `tree.insert(idx)`                            | Nearest-ancestor variant (Alg. 3) with root raising |
| **1-NN**            | `tree.find_nearest_neighbor(q)`               | DFS with maxdist pruning (Alg. 1)                   |
| **k-NN**            | `tree.find_k_nearest_neighbors(q, k)`         | DFS with bounded max-heap                           |
| **Range search**    | `tree.find_within_range(q, r)`                | DFS with radius pruning                             |
| **Remove**          | `tree.remove(idx)`                            | Remove + re-insert orphans                          |
| **All-NN**          | `tree.find_all_nearest_neighbors()`           | Batch self-NN (excludes self)                       |
| **All-kNN**         | `tree.find_all_k_nearest_neighbors(k)`        | Batch self-kNN                                      |
| **Tighten maxdist** | `tree.tighten_max_dist()`                     | Bottom-up triangle inequality                       |
| **Sort children**   | `tree.sort_children()`                        | By parent distance (ascending)                      |
| **Uncle adoption**  | `tree.adopt_nodes()`                          | Move nephews to closer uncles                       |
| **DFS/BFS**         | `tree.depth_first()` / `tree.breadth_first()` | Iterative traversal                                 |

## Test Results — 22/22 PASSED

```
--- Construction ---
  [PASS] basic_construction
  [PASS] construction_sizes (1..500)

--- Nearest Neighbor ---
  [PASS] nn_correctness (50 random queries)
  [PASS] nn_on_dataset (self-query -> dist=0)

--- k-NN ---
  [PASS] knn_correctness (k=5, 30 queries)
  [PASS] knn_k=n (returns all points)

--- Range Search ---
  [PASS] range_search (20 random queries)

--- Batch Queries ---
  [PASS] all_nn (100 pts, exclude self)
  [PASS] all_knn (80 pts, k=5)

--- Insertion / Removal ---
  [PASS] incremental_insert (50 pts, NN OK)
  [PASS] removal (5 points removed)

--- Edge Cases ---
  [PASS] single_point
  [PASS] two_points
  [PASS] duplicate_points
  [PASS] high_dim (50D, 100 pts)

--- Configuration ---
  [PASS] different_bases (1.3, 1.5, 2.0, 3.0)
  [PASS] tree_stats
  [PASS] traversals (DFS == BFS)
  [PASS] optimizations (tighten + sort + adopt)

--- Performance ---
  [PASS] 821 dist comps/query (vs 1000 brute) = 1.2x speedup on 1K pts
  [PASS] build: 5000 pts x 10D in 13.8ms
  [PASS] query: 0.18ms per NN query (5000 pts x 10D)
```

## Performance Notes

- **Build time**: 5,000 points in 10D takes ~14ms
- **Query time**: 0.18ms per NN query (5,000 points, 10D)
- **Distance savings**: ~1.2x on 1K/10D (improves substantially with larger datasets and lower intrinsic dimensionality)
- **Memory**: Each node = 1 Python object with C-typed fields (`__slots__` via `cdef class`)

## Usage Example

```python
import numpy as np
from CoverTree import CoverTree

# Build
X = np.random.randn(10000, 10)
tree = CoverTree.build(X, base=1.3, metric='euclidean')

# Query
idx, dist = tree.find_nearest_neighbor(X[0])
idxs, dists = tree.find_k_nearest_neighbors(X[0], k=10)
idxs, dists = tree.find_within_range(X[0], radius=2.0)

# Batch
nn_idx, nn_dist = tree.find_all_nearest_neighbors()
knn_idx, knn_dist = tree.find_all_k_nearest_neighbors(k=5)

# Stats
print(tree.tree_stats())
tree.print_tree(max_depth=3)
```
