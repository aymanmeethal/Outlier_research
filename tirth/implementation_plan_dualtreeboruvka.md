# Cover Tree Dual-Tree Borůvka for HDBSCAN

## Goal

Implement a `CoverTreeBoruvkaAlgorithm` class that computes the Mutual Reachability Distance MST using mlpack's cover tree, following the algorithm structure from the EMST research paper (Algorithm 3 — FindComponentNeighbors on a Cover Tree) and adapting it for MRD as used in HDBSCAN. Integrate this as `boruvka_covertree` algorithm option in the HDBSCAN pipeline.

## Background

The existing HDBSCAN implementation in [_hdbscan_boruvka.pyx](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/_hdbscan_boruvka.pyx) has two Cython classes:
- `KDTreeBoruvkaAlgorithm` (line 250) — uses sklearn's KDTree 
- `BallTreeBoruvkaAlgorithm` (line 862) — uses sklearn's BallTree

Both are Cython (`.pyx`), use node-to-node binary tree traversal, and compute **Mutual Reachability Distance (MRD)** instead of Euclidean distance.

Cover trees are fundamentally different from KD/Ball trees:
- **Non-binary**: arbitrary number of children per node
- **Point-centric**: each node represents a single point (its pivot)
- **Scale-based**: geometry defined by `base^scale` rather than bounding boxes/radii
- **No leaf/internal distinction**: all nodes hold a point

The cover tree implementation will use **mlpack's Python bindings** (`mlpack.knn`) for kNN queries (core distance computation) and a **pure Python** implementation for the dual-tree Borůvka traversal itself, since cover trees are not available in sklearn.

> [!IMPORTANT]
> The implementation will be a **pure Python** class (not Cython), placed in a new file `_hdbscan_boruvka_covertree.py`. This avoids modifying the existing `.pyx` file (which requires Cython compilation) and keeps the cover tree logic self-contained. The class will expose the same `.spanning_tree()` API.

## Proposed Changes

---

### Component 1: Cover Tree Borůvka Algorithm

#### [NEW] [_hdbscan_boruvka_covertree.py](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/_hdbscan_boruvka_covertree.py)

A pure Python module containing:

##### 1. `BoruvkaUnionFind` class
- Python port of the Cython `BoruvkaUnionFind` from [_hdbscan_boruvka.pyx#L172-L243](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/_hdbscan_boruvka.pyx#L172-L243)
- Uses numpy arrays for `_parent`, `_rank`, `is_component`
- Methods: `union_(x, y)`, `find(x)`, `components()`
- Path-halving for `find()` (same as original)

##### 2. `CoverTreeNode` class
- Lightweight wrapper around mlpack's cover tree structure
- Each node stores:
  - `point_index` (int): index of the pivot point in the dataset
  - `scale` (int): the level/scale of this node
  - `children` (list of `CoverTreeNode`): child nodes
  - `max_dist` (float): maximum distance from pivot to any descendant (= `base^scale`)
  - `descendants` (list of int): all point indices in this subtree (precomputed for leaf checking)
  - `component` (int): component ID for pruning (-1 if mixed)
  - `bound` (float): current upper bound distance for this query node (initialized to INF)
  - `max_core_distance` (float): max core distance among all descendants (for MRD pruning)

##### 3. `build_cover_tree(data, base=2.0)` function
- Builds a cover tree from the dataset using a recursive insertion algorithm
- Each point becomes a node; the tree satisfies:
  1. **Nesting**: $C_i \subseteq C_{i-1}$
  2. **Covering**: for every $p \in C_{i-1}$, there exists $q \in C_i$ with $d(p,q) \le \text{base}^i$
  3. **Separation**: for all $p, q \in C_i$, $d(p,q) > \text{base}^i$
- Returns the root `CoverTreeNode`

##### 4. `CoverTreeBoruvkaAlgorithm` class

**Constructor `__init__(self, data, min_samples, metric, alpha, approx_min_span_tree, n_jobs)`:**
- Stores raw data, metric parameters
- Builds the cover tree via `build_cover_tree(data)`
- Computes core distances using mlpack's kNN (same pattern as [NaN_CoverTreeAlgorithms.py](file:///E:/Research_paper/Implementation/Outlier_research/tirth/covertree/NaN_CoverTreeAlgorithms.py)):
  ```python
  from mlpack import knn
  out = knn(reference=data, k=min_samples+1, tree_type='cover')
  core_distances = out['distances'][:, min_samples]
  ```
- Precomputes `max_core_distance` for each node (bottom-up traversal)
- Initializes component arrays, candidate arrays, union-find
- Runs initial seeding from kNN results (same optimization as KDTree version, lines 459-470)

**Method `_find_component_neighbors(self, query_node, ref_set, ref_scale)`:**
- Implements **Algorithm 3** from the EMST paper, adapted for MRD:

```
FindComponentNeighbors(query_node q_j, reference_set R_i, edge_set e):
  if i == -∞:  # base case
    for all q ∈ descendants(q_j) and r ∈ R_i with r ≁ q:
      mr_dist = max(d(q,r)/alpha, core_dist[q], core_dist[r])
      if mr_dist < d(C_q):
        d(C_q) = mr_dist, e(C_q) = (q, r)
  
  elif j < i:  # reference descend
    R = {r ∈ Children(r') : r' ∈ R_i and r not fully-connected to q_j}
    d = min{
      d(C_q),
      min over r∈R where r~q_j of {max(d(q_j,r)+2^i, core_dist[q_j], max_core_dist[r]) / alpha},
      min over r∈R where r≁q_j of {max(d(q_j,r)/alpha, core_dist[q_j], core_dist[r])}
    }
    R_{i-1} = {r ∈ R : d(q_j,r) ≤ alpha*d + 2^i + 2^{j+2}}
    d(C_q) = d
    FindComponentNeighbors(q_j, R_{i-1}, e)
  
  else:  # query descend
    for all p_{j-1} ∈ Children(q_j):
      FindComponentNeighbors(p_{j-1}, R_i, e)
```

**Key MRD Adaptations:**
1. **Base case**: Instead of `d(q,r)`, compute `mr_dist = max(d(q,r)/alpha, core_dist[q], core_dist[r])`
2. **Core distance skip**: If `core_dist[q] > candidate_distance[component_q]`, skip q (same optimization as lines 710-712 in the KDTree version)
3. **Reference descend bound `d`**: For same-component references `r ~ q_j`, the inferred descendant bound becomes `max((d(q_j,r) + 2^i)/alpha, core_dist[q_j], max_core_dist[r])` to account for MRD
4. **Pruning radius**: The filter `d(q_j,r) ≤ alpha*d + 2^i + 2^{j+2}` accounts for the alpha scaling

**Method `_update_components(self)`:**
- Identical logic to the existing [update_components](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/_hdbscan_boruvka.pyx#L490-L604) but adapted for cover tree nodes:
  - Union-find merge of components
  - Bottom-up propagation of `component` labels on the cover tree (a node is single-component only if its pivot and ALL children share the same component)
  - Approximate MST bound reset logic (same as lines 590-603)

**Method `spanning_tree(self)`:**
- Main loop (same structure as [spanning_tree](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/_hdbscan_boruvka.pyx#L845-L859)):
  ```python
  while num_components > 1:
      self._find_component_neighbors(root, initial_ref_set, max_scale)
      num_components = self._update_components()
  return self.edges
  ```

**Optimizations carried over from the existing implementation:**
1. **kNN seeding**: Use the initial kNN results to seed the first Borůvka round (same as lines 454-470)
2. **Core distance skip**: Skip points whose core distance exceeds the current candidate distance for their component
3. **Approximate MST**: Only reset bounds when no components are joined (lines 590-603)
4. **Parallel core distance computation**: Use joblib for large datasets (same as lines 416-434)
5. **Priority child ordering**: When descending in the reference tree, sort children by distance to query pivot (closer first) for better pruning

---

### Component 2: Integration into HDBSCAN pipeline

#### [MODIFY] [hdbscan_.py](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/hdbscan_.py)

1. **Add import** (after line 34):
   ```python
   from ._hdbscan_boruvka_covertree import CoverTreeBoruvkaAlgorithm
   ```

2. **Add valid metrics** (after line 56):
   ```python
   COVERTREE_VALID_METRICS = ["euclidean", "l2", "minkowski", "manhattan", "cityblock", "l1", "chebyshev"]
   ```

3. **Add `_hdbscan_boruvka_covertree()` function** (after line 396):
   ```python
   def _hdbscan_boruvka_covertree(
       X, min_samples=5, alpha=1.0, metric='euclidean', p=2,
       approx_min_span_tree=True, gen_min_span_tree=False,
       core_dist_n_jobs=4, **kwargs
   ):
       if core_dist_n_jobs < 1:
           core_dist_n_jobs = max(cpu_count() + 1 + core_dist_n_jobs, 1)
       if X.dtype != np.float64:
           X = X.astype(np.float64)
       alg = CoverTreeBoruvkaAlgorithm(
           X, min_samples, metric=metric, alpha=alpha,
           approx_min_span_tree=approx_min_span_tree,
           n_jobs=core_dist_n_jobs, **kwargs
       )
       min_spanning_tree = alg.spanning_tree()
       row_order = np.argsort(min_spanning_tree.T[2])
       min_spanning_tree = min_spanning_tree[row_order, :]
       single_linkage_tree = label(min_spanning_tree)
       if gen_min_span_tree:
           return single_linkage_tree, min_spanning_tree
       else:
           return single_linkage_tree, None
   ```

4. **Add algorithm selection** (around line 830, in the `elif algorithm ==` chain):
   ```python
   elif algorithm == "boruvka_covertree":
       if metric not in COVERTREE_VALID_METRICS:
           raise ValueError("Cannot use Boruvka with CoverTree for this metric!")
       (single_linkage_tree, result_min_span_tree) = memory.cache(
           _hdbscan_boruvka_covertree
       )(X, min_samples, alpha, metric, p,
         approx_min_span_tree, gen_min_span_tree,
         core_dist_n_jobs, **kwargs)
   ```

5. **Update docstrings** for the `algorithm` parameter to include `boruvka_covertree` (lines 974-975 and 964-975).

---

## Open Questions

> [!IMPORTANT]
> **Cover tree construction**: Should we use a hand-built Python cover tree (slower but self-contained) or wrap mlpack's internal cover tree construction? The mlpack Python bindings expose kNN with `tree_type='cover'` but don't directly expose the tree structure (nodes, children, scales). This means we need our own Python cover tree builder. The tradeoff is:
> - **Python cover tree**: Simpler integration, but the traversal will be pure Python (slower than Cython)
> - **mlpack C++ tree via pybind**: Fastest, but requires complex C++ bindings
>
> **My recommendation**: Start with a pure Python cover tree. The O(N log N) asymptotic advantage over KD/Ball trees matters most in high dimensions (>20D) where the constant factor of Python is amortized. We can optimize to C++/Cython later.

> [!WARNING]
> **Dependency**: This implementation requires `mlpack` to be installed (for kNN core distance computation). The existing HDBSCAN only depends on `sklearn`. We should make the mlpack import conditional and raise a clear error if it's missing when `boruvka_covertree` is selected.

## Verification Plan

### Automated Tests
1. **Correctness test**: Run both `boruvka_kdtree` and `boruvka_covertree` on the same dataset and verify that the resulting single linkage trees produce identical cluster labels.
   ```bash
   env/Scripts/python -m pytest tirth/Hdbscan_original/hdbscan/tests/ -v
   ```

2. **Edge case tests**: Test with:
   - Very small datasets (N < 10)
   - Datasets with duplicate points
   - High-dimensional data (D > 20)

### Manual Verification
- Compare MST edge weights between KDTree and CoverTree implementations on a synthetic dataset
- Verify cluster labels match on the Iris dataset
