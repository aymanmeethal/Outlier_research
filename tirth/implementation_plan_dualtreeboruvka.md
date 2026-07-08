# Cover Tree Dual-Tree Borůvka for HDBSCAN

## Goal

Implement a `CoverTreeBoruvkaAlgorithm` class that computes the Mutual Reachability Distance MST using mlpack's cover tree, following the algorithm structure from the EMST research paper (Algorithm 3 — FindComponentNeighbors on a Cover Tree) and adapting it for MRD as used in HDBSCAN. Integrate this as `boruvka_covertree` algorithm option in the HDBSCAN pipeline.

## Background

The existing HDBSCAN implementation in [\_hdbscan_boruvka.pyx](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/_hdbscan_boruvka.pyx) has two Cython classes:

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

#### [NEW] [\_hdbscan_boruvka_covertree.py](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/_hdbscan_boruvka_covertree.py)

A pure Python module containing:

##### 1. `BoruvkaUnionFind` class

- Python port of the Cython `BoruvkaUnionFind` from [\_hdbscan_boruvka.pyx#L172-L243](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/_hdbscan_boruvka.pyx#L172-L243)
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

#### [MODIFY] [hdbscan\_.py](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/hdbscan_.py)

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
>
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

# Cover Tree Dual-Tree Borůvka for HDBSCAN — Updated Plan

## Goal

Implement `CoverTreeBoruvkaAlgorithm` as a Cython class in the existing [\_hdbscan_boruvka.pyx](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/_hdbscan_boruvka.pyx), using the Cython CoverTree from [\_cover_tree.pyx](file:///E:/Research_paper/Implementation/Outlier_research/tirth/CoverTree/_cover_tree.pyx). The algorithm follows Algorithm 3 from the EMST paper, adapted for Mutual Reachability Distance (MRD).

## Background

The existing Cython CoverTree implementation at [tirth/CoverTree](file:///E:/Research_paper/Implementation/Outlier_research/tirth/CoverTree) provides:

- `CoverTreeNode` — Cython `cdef class` with fields: `point_index`, `level`, `children` (list), `max_dist`, `num_descendants`, `parent_dist`
- `CoverTree` — full Cython class with `build()`, `_dist()`, `_covdist()`, `_sepdist()`, `find_all_k_nearest_neighbors()`, traversal utilities, etc.
- Already compiled as `.pyd` for the current Python version

This gives us C-speed distance computation and tree operations with no mlpack dependency — a fair comparison against the existing KDTree/BallTree Cython implementations.

---

## Proposed Changes

---

### Component 1: CoverTree Borůvka Algorithm (Cython)

#### [MODIFY] [\_hdbscan_boruvka.pyx](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/_hdbscan_boruvka.pyx)

Append a new `CoverTreeBoruvkaAlgorithm` class after the existing `BallTreeBoruvkaAlgorithm` class (after line 1459).

##### Import Addition (top of file, ~line 67):

```cython
# Import CoverTree types
from CoverTree._cover_tree cimport CoverTreeNode
from CoverTree._cover_tree import CoverTree
```

> [!NOTE]
> This requires `CoverTree` to be importable. We'll add it to `sys.path` in the integration layer or install it as a package.

##### Class: `CoverTreeBoruvkaAlgorithm`

**State variables** (mirrors KDTree version's structure):

| Field                  | Type                  | Purpose                               |
| ---------------------- | --------------------- | ------------------------------------- |
| `tree`                 | `CoverTree`           | The cover tree built from data        |
| `_raw_data`            | `np.double_t[:, ::1]` | Raw data memoryview for fast distance |
| `alpha`                | `np.double_t`         | Distance scaling parameter            |
| `approx_min_span_tree` | `bint`                | Whether to use approximate MST        |
| `min_samples`          | `np.intp_t`           | For core distance computation         |
| `num_points`           | `np.intp_t`           | N                                     |
| `num_features`         | `np.intp_t`           | D                                     |
| `core_distance`        | `np.double_t[::1]`    | Core distances array                  |
| `core_distance_ptr`    | `np.double_t*`        | Fast pointer access                   |
| `component_of_point`   | `np.intp_t[::1]`      | Component label per point             |
| `candidate_neighbor`   | `np.intp_t[::1]`      | Best neighbor per component           |
| `candidate_point`      | `np.intp_t[::1]`      | Best point per component              |
| `candidate_distance`   | `np.double_t[::1]`    | Best distance per component           |
| `component_union_find` | `BoruvkaUnionFind`    | Reuse existing class                  |
| `edges`                | `np.ndarray`          | MST edges (N-1, 3)                    |
| `num_edges`            | `np.intp_t`           | Edge counter                          |
| `components`           | `np.ndarray`          | Current component list                |

**Per-node augmented fields** (stored in parallel arrays indexed by a node-id mapping):

Instead of modifying `CoverTreeNode` (which lives in a separate package), we store per-node metadata in arrays using a DFS-order node-to-index mapping built at construction time:

| Array                | Type               | Purpose                                               |
| -------------------- | ------------------ | ----------------------------------------------------- |
| `node_component`     | `np.intp_t[::1]`   | Component of this subtree (-1 = mixed)                |
| `node_bound`         | `np.double_t[::1]` | Current upper bound for query pruning                 |
| `node_max_core_dist` | `np.double_t[::1]` | Max core distance among descendants (for MRD pruning) |
| `node_list`          | `list`             | DFS-ordered list of CoverTreeNodes (index = node_id)  |
| `node_id_map`        | `dict`             | CoverTreeNode → node_id                               |

---

##### Method: `__init__(self, data, min_samples, metric, alpha, approx_min_span_tree, n_jobs)`

```
1. Build cover tree:  tree = CoverTree.build(data, metric=metric)
2. Compute core distances using tree.find_all_k_nearest_neighbors(k=min_samples+1):
   - knn_indices, knn_dist = tree.find_all_k_nearest_neighbors(min_samples + 1)
   - core_distance[i] = knn_dist[i, min_samples]   (the min_samples-th NN distance)
3. Build node-id mapping via DFS traversal of tree.root
4. Compute node_max_core_dist bottom-up:
   - Leaf: max_core_dist = core_distance[node.point_index]
   - Internal: max(core_distance[node.point_index], max over children max_core_dist)
5. Initialize components, candidates, union-find (same as KDTree version)
6. KNN seeding: same optimization as KDTree lines 459-470
   - For each point n, scan its kNN list; if core_distance[m] <= core_distance[n],
     seed candidate_point[n]=n, candidate_neighbor[n]=m, candidate_distance[n]=core_distance[n]
7. Call update_components()
8. Reset all node_bound to DBL_MAX
```

##### Method: `dual_tree_traversal(self, CoverTreeNode query_node, CoverTreeNode ref_node)`

This implements a **symmetric dual-tree traversal** adapted from Algorithm 3 for cover trees, with MRD modifications. The key insight from the research paper is that cover tree traversal follows a different pattern than binary-tree traversal:

```
dual_tree_traversal(query_node Q, ref_node R):
    # --- Pruning checks ---
    q_id = node_id_map[Q]
    r_id = node_id_map[R]

    # 1. Distance-based prune: min possible distance between subtrees
    node_dist = dist(Q.point_index, R.point_index) - Q.max_dist - R.max_dist
    node_dist = max(0, node_dist)

    # MRD lower bound: max(node_dist, min_core_Q, min_core_R) but we use node_dist
    # since MRD >= euclidean distance
    if node_dist >= node_bound[q_id]:
        return  # prune

    # 2. Component-based prune: both subtrees fully in same component
    if node_component[q_id] == node_component[r_id] and node_component[q_id] >= 0:
        return  # prune

    # --- Base case: both are leaves (no children) ---
    if Q.is_leaf and R.is_leaf:
        p = Q.point_index
        q = R.point_index
        component1 = component_of_point[p]
        component2 = component_of_point[q]

        # Core distance skip
        if core_distance[p] > candidate_distance[component1]:
            return
        if core_distance[q] > candidate_distance[component1]:
            return

        if component1 != component2:
            d = dist(p, q)
            if alpha != 1.0:
                mr_dist = max(d / alpha, core_distance[p], core_distance[q])
            else:
                mr_dist = max(d, core_distance[p], core_distance[q])

            if mr_dist < candidate_distance[component1]:
                candidate_distance[component1] = mr_dist
                candidate_neighbor[component1] = q
                candidate_point[component1] = p

            # Also check reverse: q's component looking at p
            if mr_dist < candidate_distance[component2]:
                candidate_distance[component2] = mr_dist
                candidate_neighbor[component2] = p
                candidate_point[component2] = q

        # Update bound for query node
        new_bound = candidate_distance[component1]
        if new_bound < node_bound[q_id]:
            node_bound[q_id] = new_bound
        return

    # --- Leaf Q with non-leaf R: iterate Q's point against R's subtree ---
    if Q.is_leaf and not R.is_leaf:
        # Check Q.point against R's pivot point
        handle_point_pair(Q.point_index, R.point_index)

        # Descend into R's children, sorted by distance to Q's pivot (closer first)
        children = R.children
        child_dists = [dist(Q.point_index, ch.point_index) for ch in children]
        for ch in sorted_by_distance(children, child_dists):
            dual_tree_traversal(Q, ch)

        # Update Q's bound
        update_query_bound(Q)
        return

    # --- Non-leaf Q with leaf R: iterate R's point against Q's subtree ---
    if not Q.is_leaf and R.is_leaf:
        # Check R.point against Q's pivot point
        handle_point_pair(Q.point_index, R.point_index)

        # Descend into Q's children
        for ch in Q.children:
            dual_tree_traversal(ch, R)

        # Update Q's bound from children
        update_query_bound(Q)
        return

    # --- Both internal: descend the larger node ---
    # Check pivot-to-pivot
    handle_point_pair(Q.point_index, R.point_index)

    if R.max_dist >= Q.max_dist:
        # Descend R (reference is larger)
        children = R.children
        child_dists = [dist(Q.point_index, ch.point_index) for ch in children]
        for ch in sorted_by_distance(children, child_dists):
            dual_tree_traversal(Q, ch)
    else:
        # Descend Q (query is larger)
        for q_child in Q.children:
            dual_tree_traversal(q_child, R)

    # Update Q's bound
    update_query_bound(Q)
```

**Key MRD adaptations vs the paper's Euclidean-only Algorithm 3:**

1. **Base case distance**: `mr_dist = max(d(q,r)/alpha, core_dist[q], core_dist[r])` instead of just `d(q,r)`
2. **Core distance skip**: If `core_dist[p] > candidate_distance[component_p]`, skip — can't improve
3. **Node distance lower bound**: `max(0, d(Q.pivot, R.pivot) - Q.max_dist - R.max_dist)` gives a lower bound on the minimum distance between any point in Q and any point in R
4. **Bound propagation**: After processing children, update parent's bound as `max(child bounds)` (since cover tree nodes can have variable children, we take the maximum candidate distance across all children's components)
5. **Bidirectional updates**: When computing MRD(p,q), update candidates for BOTH component_p and component_q (since MRD is symmetric)

##### Method: `update_query_bound(self, CoverTreeNode node)`

```
q_id = node_id_map[node]
if node.is_leaf:
    component = component_of_point[node.point_index]
    node_bound[q_id] = candidate_distance[component]
else:
    # Bound is max over all children bounds + max over pivot's component
    max_bound = candidate_distance[component_of_point[node.point_index]]
    for child in node.children:
        c_id = node_id_map[child]
        if node_bound[c_id] > max_bound:
            max_bound = node_bound[c_id]
    node_bound[q_id] = max_bound
```

##### Method: `update_components(self)`

Same logic as existing [KDTree update_components](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/_hdbscan_boruvka.pyx#L490-L604), adapted for cover tree:

```
1. For each component, add edge (source, sink, distance) to MST if source and sink are
   in different components. Union them.
2. Update component_of_point for all points.
3. Update node_component bottom-up:
   - Leaf node: node_component = component_of_point[node.point_index]
   - Internal node: if pivot and ALL children have the same component, set it;
     otherwise set to -1 (mixed)
4. Approximate MST: only reset bounds if no progress (same as existing logic)
5. Reset candidate arrays for next round.
```

##### Method: `spanning_tree(self)`

```python
cpdef spanning_tree(self):
    cdef np.intp_t num_components = self.num_points
    while num_components > 1:
        self.dual_tree_traversal(self.tree.root, self.tree.root)
        num_components = self.update_components()
    return self.edges
```

---

### Component 2: Integration into HDBSCAN pipeline

#### [MODIFY] [hdbscan\_.py](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/hdbscan/hdbscan_.py)

1. **Add import** (after line 34):

   ```python
   from ._hdbscan_boruvka import CoverTreeBoruvkaAlgorithm
   ```

2. **Add valid metrics** (after line 56):

   ```python
   COVERTREE_VALID_METRICS = ["euclidean", "manhattan", "chebyshev"]
   ```

   These match the metrics supported by the CoverTree implementation.

3. **Add `_hdbscan_boruvka_covertree()` function** (after `_hdbscan_boruvka_balltree`, ~line 396):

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

4. **Add algorithm selection** (after `boruvka_balltree` block, ~line 829):

   ```python
   elif algorithm == "boruvka_covertree":
       if metric not in COVERTREE_VALID_METRICS:
           raise ValueError(
               "Cannot use Boruvka with CoverTree for this metric!"
           )
       (single_linkage_tree, result_min_span_tree) = memory.cache(
           _hdbscan_boruvka_covertree
       )(X, min_samples, alpha, metric, p,
         approx_min_span_tree, gen_min_span_tree,
         core_dist_n_jobs, **kwargs)
   ```

5. **Update docstrings** to include `boruvka_covertree` in the algorithm options list.

---

### Component 3: Build System

#### [MODIFY] [setup.py](file:///E:/Research_paper/Implementation/Outlier_research/tirth/Hdbscan_original/setup.py)

Add `CoverTree` to the include path so the `cimport` works:

```python
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'CoverTree'))

extensions = [
    # ... existing extensions ...
    Extension("hdbscan._hdbscan_boruvka",
              ["hdbscan/_hdbscan_boruvka.pyx"],
              include_dirs=[numpy.get_include()]),
]
```

> [!IMPORTANT]
> For `cimport CoverTree._cover_tree` to work, we need a `.pxd` declaration file for the CoverTree. Since the `CoverTreeNode` class uses `cdef public` fields, Cython can access them. However, we may need to create a minimal `_cover_tree.pxd` file declaring the `CoverTreeNode` class interface, or use `import` (Python-level) rather than `cimport` (C-level). **If `cimport` is problematic**, we'll use Python-level import and typed local variables for the hot paths, which still gives good performance since `CoverTreeNode` fields are `public` C-typed attributes.

---

## Architecture Comparison

| Aspect                    | KDTree / BallTree Implementation         | Cover Tree Implementation                               |
| ------------------------- | ---------------------------------------- | ------------------------------------------------------- |
| **Tree structure**        | Binary, array-indexed (`2*n+1`, `2*n+2`) | Multi-way, pointer/list-based children                  |
| **Node minimum distance** | Bounding box (KD) / radius (Ball)        | `max(0, d(pivot_Q, pivot_R) - Q.max_dist - R.max_dist)` |
| **Leaf detection**        | `node_data.is_leaf` flag                 | `len(children) == 0`                                    |
| **Descend decision**      | `is_leaf` or `radius` comparison         | `is_leaf` or `max_dist` comparison                      |
| **Child ordering**        | Left/right by distance                   | Sort all children by distance to pivot                  |
| **Bound propagation**     | Up binary tree `(node-1)//2`             | Up via parent tracking or post-recursion                |
| **Component tracking**    | Array indexed by node ID                 | Array indexed by DFS node-id mapping                    |
| **Core dist source**      | sklearn KDTree kNN                       | CoverTree `find_all_k_nearest_neighbors`                |
| **Language**              | Cython                                   | Cython                                                  |

---

## Verification Plan

### Automated Tests

1. **Correctness**: Compare `boruvka_covertree` vs `boruvka_kdtree` on synthetic datasets:

   ```python
   # Both should produce identical cluster labels
   labels_kd = HDBSCAN(algorithm='boruvka_kdtree').fit_predict(X)
   labels_ct = HDBSCAN(algorithm='boruvka_covertree').fit_predict(X)
   assert np.array_equal(labels_kd, labels_ct)
   ```

2. **Edge weight comparison**: MST edge weights should match (or be very close for approximate MST).

3. **Edge cases**: N < 10, duplicate points, high-D data (D > 20).

### Manual Verification

- Build the Cython extension: `python setup.py build_ext --inplace`
- Run on Iris dataset, compare cluster labels
- Benchmark timing: `boruvka_kdtree` vs `boruvka_covertree` on datasets of varying N and D
