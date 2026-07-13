# Dual-Tree Traversal for Cover Tree KNN & Range Search

## Background

The current `_cover_tree.pyx` uses **single-tree traversal** for all neighbor searches: a query vector is fixed while the reference cover tree is traversed. This is efficient for individual queries but scales as O(n) traversals × O(log n) tree descent = O(n log n) for the all-NN batch case.

**mlpack's dual-tree** approach builds a **query tree** too, then simultaneously traverses both the query tree and the reference tree, sharing pruning bounds across entire query subtrees. This can reduce total distance computations dramatically (proven O(n log n) for well-distributed data).

The research paper (Curtin et al., 2013 — *Tree-Independent Dual-Tree Algorithms*) formalizes this as:
- **BaseCase(pq, pr)**: point-to-point computation
- **Score(Nq, Nr)**: pruning rule — returns ∞ if the node pair can be pruned
- **DepthFirstTraversal(Nq, Nr)**: recursive paired traversal

---

## Proposed Changes

### Component: `tirth/CoverTree/_cover_tree.pyx`

**Strategy**: Add a `algorithm` parameter (`"single_tree"` | `"dual_tree"`) to all batch search methods. Single-tree code is untouched. Dual-tree is an additive implementation.

---

### Key Algorithmic Details (from paper)

#### Cover Tree Bounds
For cover tree nodes `Nq`, `Nr` with pivot points `pq`, `pr` and `max_dist` (= λ(N)):
- **dmin(Nq, Nr)** ≥ `d(pq, pr) - Nq.max_dist - Nr.max_dist`
- **dmax(Nq, Nr)** ≤ `d(pq, pr) + Nq.max_dist + Nr.max_dist`

For cover trees: `ρ(N) = 0` (centroid is the single point), `λ(N) = max_dist`

#### KNN Score (pruning rule)
Prune `(Nq, Nr)` when:
`dmin(Nq, Nr) ≥ B(Nq)` where  
`B(Nq) = min(B1(Nq), B2(Nq))`  
- `B1(Nq) = max over all query descendants of their current k-th nearest dist`
- `B2(Nq) = min over all query descendants of their k-th nearest dist + 2 * Nq.max_dist`

#### Range Score (pruning rule)
Prune `(Nq, Nr)` when:
`dmin(Nq, Nr) > radius` (no point in Nr can be within radius of any point in Nq's subtree)

More precisely: prune if `d(pq, pr) - Nq.max_dist - Nr.max_dist > radius`

---

### New Data Structures

```
cdef struct NodeBound:
    double B1   # max of k-th dists over query subtree
    double B2   # min of (k-th dist + 2*lambda) over query subtree
```

---

### New cdef Functions Added

#### Infrastructure
- `_dmin_nodes(Nq, Nr, d_pivots)` — lower bound on inter-node min distance
- `_bound_B1(Nq, bounds)` — compute B1 recursively with caching
- `_bound_B2(Nq, bounds, lambda_Nq)` — compute B2 recursively  

#### KNN Dual-Tree
- `_dt_knn(Nq, Nr, d_pivots, all_heaps, bounds)` — paired DFS traversal
  - BaseCase: for each `(pq, pr)` pair (= single point per node in cover tree): `_hpush` result
  - Score: prune if `dmin(Nq, Nr) ≥ B(Nq)`; recurse into children pairs
- `_dt_knn_ex(...)` — exclude-self variant for all-NN

#### Range Dual-Tree
- `_dt_range(Nq, Nr, d_pivots, radius, all_results)` — paired DFS traversal
  - BaseCase: if `d(pq, pr) ≤ radius`, add to results
  - Score: prune if `dmin(Nq, Nr) > radius`

---

### Public API Changes

#### `find_k_nearest_neighbors(query, k, algorithm="single_tree")`
No change if `algorithm="single_tree"`. When `algorithm="dual_tree"`: builds a one-point query tree (trivially) and calls single-tree (same as before — dual-tree only helps for **batch** queries).

> [!IMPORTANT]
> For **single-query** methods (`find_nearest_neighbor`, `find_k_nearest_neighbors`, `find_within_range`), dual-tree provides no benefit since there's only one query. The `algorithm` parameter will be accepted but will silently fall back to single-tree (or equivalently, the query "tree" has a single node). A note in the docstring will explain this.

#### `find_all_nearest_neighbors(algorithm="single_tree")`
- `"single_tree"`: current loop-based implementation
- `"dual_tree"`: builds a **query cover tree** on all data points, then runs `_dt_knn_ex` (exclude self) traversal

#### `find_all_k_nearest_neighbors(k, algorithm="single_tree")`
- `"single_tree"`: current loop-based implementation
- `"dual_tree"`: builds query cover tree → `_dt_knn_ex` traversal

#### `find_within_range(query, radius, algorithm="single_tree")`
Single query — same as above note, `algorithm` accepted, single-tree used.

#### `find_all_within_range(radius, algorithm="single_tree")` *(new batch method)*
New method for batch range search across all dataset points:
- `"single_tree"`: loop over all points calling `_range`
- `"dual_tree"`: builds query cover tree → `_dt_range` traversal

---

### How the Dual-Tree Traversal Works (Cover Tree Specific)

The traversal is a depth-first recursion over pairs `(Nq, Nr)`:

```
DT_KNN(Nq, Nr):
    d_piv = dist(Nq.point, Nr.point)     # pivot-to-pivot distance
    
    # Score: compute dmin lower bound
    dmin = max(0, d_piv - Nq.max_dist - Nr.max_dist)
    B    = min(B1(Nq), B2(Nq))
    if dmin >= B:
        return   # PRUNE entire subtree pair
    
    # BaseCase: process the two pivot points
    BaseCase(Nq.point, Nr.point)          # update heap for Nq.point
    
    # Recurse: for each (child_q, child_r) pair
    for Nqc in Nq.children:
        for Nrc in Nr.children:
            DT_KNN(Nqc, Nrc)
    # Also recurse: Nq itself vs Nr children, Nq children vs Nr itself
```

The key speedup: when `B(Nq)` is tight (good neighbors already found for entire Nq subtree), entire reference subtrees can be pruned for **all** query points in Nq simultaneously.

---

### Optimization Details

1. **Pivot distance caching**: `d(pq, pr)` is computed once per `(Nq, Nr)` pair and passed down
2. **Child ordering**: Reference children sorted by distance to query pivot (closer first = better pruning)
3. **B-bound propagation**: `B1` propagates upward (max of children), `B2` propagates from parent bounds
4. **Heap pre-allocation**: All `n` heaps are allocated once; dual-tree updates them in-place
5. **Stack-allocated child distances** for small child counts (`STACK_BUF = 64`)

---

## Open Questions

> [!IMPORTANT]
> **Query tree**: The dual-tree builds a second cover tree on the same dataset (query = reference for all-NN). This requires the query tree to be an independent `CoverTree` instance. Since the data is shared (same numpy array), no extra memory for data is needed — only extra tree structure (O(n) nodes).

> [!NOTE]
> **Self-exclusion in all-NN**: In the dual-tree, when query point index equals reference point index, the BaseCase skips it (like `_knn_ex`). This is correct because the query tree and reference tree share the same underlying data indices.

> [!NOTE]
> **`find_within_range` single query**: The `algorithm` parameter is accepted for API consistency but single-tree is always used (dual-tree is a batch optimization). This is clearly documented.

---

## Verification Plan

### Manual Verification
- Build cover tree on a small dataset (50–200 points), run both `single_tree` and `dual_tree` for all-kNN with k=5, assert identical results
- Verify range search results match between both algorithms
- Test edge cases: k > n, empty tree, single point, duplicate points

### Performance Check
- Run on n=10,000 points, d=10 dimensions
- Compare `distance_computations` counter between single-tree and dual-tree modes
- Expect dual-tree to use significantly fewer distance computations for all-NN

---

## Files to Modify

### [MODIFY] [_cover_tree.pyx](file:///e:/Research_paper/Implementation/Outlier_research/tirth/CoverTree/_cover_tree.pyx)

Additions only (no changes to existing single-tree code):
1. Add `_dmin_nodes` helper (inline cdef)
2. Add `NodeBound` struct
3. Add `_dt_knn` + `_dt_knn_ex` cdef methods
4. Add `_dt_range` cdef method
5. Add `_build_query_tree` helper
6. Add `algorithm` parameter to `find_all_nearest_neighbors`, `find_all_k_nearest_neighbors`
7. Add `algorithm` parameter (accepted, single-tree used) to `find_nearest_neighbor`, `find_k_nearest_neighbors`, `find_within_range`
8. Add new `find_all_within_range` batch method
