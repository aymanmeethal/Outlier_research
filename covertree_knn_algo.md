#### Formal Cover Tree Dual-Tree k-NN Search Algorithm

```text
Algorithm 2 Dual-Tree Cover Tree k-NN Traversal
-----------------------------------------------------------------------------
Require: n_q: query node, n_r: reference node, dpiv: d(C[n_q], C[n_r]),
         q_only: boolean (traverse only query ancestors),
         r_only: boolean (traverse only reference ancestors)
Ensure: Update neighbor heaps H

 1: q_rad = 0 if q_only else R[n_q]
 2: r_rad = 0 if r_only else R[n_r]
 3: dmin = max(0.0, dpiv - q_rad - r_rad)
 4: pq = C[n_q]
 5: b = heap_max_dist(H[pq]) + q_rad
 6: if (not q_only) and num_descendants[n_q] ≤ 64 then
 7:     be = max_{p ∈ descendants(n_q)} (heap_max_dist(H[p]))
 8:     b = min(b, be)
 9: end if
10: if dmin > b then
11:     return                                      // Prune branch
12: end if
13: q_has_children = (not q_only) and length(children[n_q]) > 0
14: r_has_children = (not r_only) and length(children[n_r]) > 0
15: if not q_has_children and not r_has_children then
16:     if pq != C[n_r] then
17:         push_to_heap(H[pq], dpiv, C[n_r])       // Update nearest neighbors
18:     end if
19:     return
20: end if
21: if not q_has_children then
22:     descend_r = true
23: else if not r_has_children then
24:     descend_r = false
25: else if level[n_q] > level[n_r] then
26:     descend_r = false
27: else if level[n_r] > level[n_q] then
28:     descend_r = true
29: else
30:     descend_r = (r_rad > q_rad)
31: end if
32: if descend_r then
33:     DualTreeKNN(n_q, n_r, q_only, true, dpiv)    // Self-point query
34:     for each child c ∈ children[n_r] do
35:         dc = d(C[n_q], C[c])                     // AVX2 accelerated distance
36:         Insert child c in candidate list sorted by: dc - q_rad - R[c]
37:     end for
38:     for each candidate c in sorted list do
39:         DualTreeKNN(n_q, c, q_only, false, dpiv_c)
40:     end for
41: else
42:     DualTreeKNN(n_q, n_r, true, r_only, dpiv)    // Self-point query
43:     for each child c ∈ children[n_q] do
44:         dc = d(C[c], C[n_r])                     // AVX2 accelerated distance
45:         Insert child c in candidate list sorted by: dc - R[c] - r_rad
46:     end for
47:     for each candidate c in sorted list do
48:         DualTreeKNN(c, n_r, false, r_only, dpiv_c)
49:     end for
50: end if
-----------------------------------------------------------------------------
```

---

#### Generic Modular Dual-Tree Traversal Algorithm (Cover Tree Skeleton)

By decoupling problem-specific operations (`PruningBound`, `BaseCase`, and `AdditionalPrune`) from the traversal logic, the generic dual-tree engine is defined as follows:

```text
Algorithm: Generic Dual-Tree Traversal on Simplified Cover Tree (DualTreeTraverseSCT)
-----------------------------------------------------------------------------
Require: n_q: query node, n_r: reference node, dpiv: d(C[n_q], C[n_r]),
         q_only: boolean (traverse only query ancestors),
         r_only: boolean (traverse only reference ancestors)
Ensure: Updates problem-specific state (e.g., neighbor heaps, MST candidate edges)

 1: q_rad = 0 if q_only else R[n_q]
 2: r_rad = 0 if r_only else R[n_r]
 3: dmin = max(0.0, dpiv - q_rad - r_rad)

    // --- STEP 1: Pruning checks ---
 4: b = PruningBound(n_q, q_rad)
 5: if dmin > b then
 6:     return                                      // Geometric prune
 7: end if
 8: if AdditionalPrune(n_q, n_r) then
 9:     return                                      // e.g., same-component prune in Boruvka
10: end if

    // --- STEP 2: Base Case (both are effective leaves) ---
11: q_has_children = (not q_only) and length(children[n_q]) > 0
12: r_has_children = (not r_only) and length(children[n_r]) > 0
13: if not q_has_children and not r_has_children then
14:     BaseCase(n_q, n_r, dpiv)
15:     return
16: end if

    // --- STEP 3: Scale-Synchronized Descent Decision ---
17: if not q_has_children then
18:     descend_r = true
19: else if not r_has_children then
20:     descend_r = false
21: else if level[n_q] > level[n_r] then
22:     descend_r = false                           // Query higher -> expand query
23: else if level[n_r] > level[n_q] then
24:     descend_r = true                            // Reference higher -> expand reference
25: else
26:     descend_r = (r_rad > q_rad)                 // Tie-break: expand wider ball
27: end if

    // --- STEP 4: Recursive Expansion with Self-Child Simulation ---
28: if descend_r then
29:     DualTreeTraverseSCT(n_q, n_r, q_only, true, dpiv)   // Simulate self-child of n_r
30:     for each child c ∈ children[n_r] do
31:         dc = d(C[n_q], C[c])
32:         Insert child c in candidate list sorted by: dc - q_rad - R[c] ascending
33:     end for
34:     for each candidate c in sorted list do
35:         DualTreeTraverseSCT(n_q, c, q_only, false, dc)
36:     end for
37: else
38:     DualTreeTraverseSCT(n_q, n_r, true, r_only, dpiv)   // Simulate self-child of n_q
39:     for each child c ∈ children[n_q] do
40:         dc = d(C[c], C[n_r])
41:         Insert child c in candidate list sorted by: dc - R[c] - r_rad ascending
42:     end for
43:     for each candidate c in sorted list do
44:         DualTreeTraverseSCT(c, n_r, false, r_only, dc)
45:     end for
46: end if
-----------------------------------------------------------------------------
```

##### Pluggable Problem Definitions:

1. **For All-$k$NN Search:**
   - **`PruningBound(n_q, q_rad)`**: Returns $\text{heap\_max\_dist}(H[C[n_q]]) + q\_rad$ (with optional scan of $\le 64$ descendants).
   - **`AdditionalPrune(n_q, n_r)`**: Returns `false`.
   - **`BaseCase(n_q, n_r, dpiv)`**: If $C[n_q] \neq C[n_r]$, inserts $(dpiv, C[n_r])$ into max-heap $H[C[n_q]]$.

2. **For Dual-Tree Borůvka MST:**
   - **`PruningBound(n_q, q_rad)`**: Returns current candidate edge upper bound $\mathit{bounds}[n_q]$.
   - **`AdditionalPrune(n_q, n_r)`**: Returns `true` if all points in $n_q$ and $n_r$ belong to the same connected component.
   - **`BaseCase(n_q, n_r, dpiv)`**: If in different components and core-distance exit fails, computes mutual reachability distance $d_{\mathrm{mr}}$, updates candidate edges, and propagates bounds up ancestors.

---

#### Formal Cover Tree Dual-Tree Borůvka MST Algorithm

Extracted directly from `Hdbscan_original/hdbscan/_hdbscan_boruvka.pyx` (lines 1800–2388):

```text
Algorithm 3 Dual-Tree Cover Tree Borůvka Traversal (_boruvka_dual_eucl)
-----------------------------------------------------------------------------
Require: n_q: query node, n_r: reference node, dpiv: d(C[n_q], C[n_r]),
         q_only: boolean (traverse only query ancestors),
         r_only: boolean (traverse only reference ancestors)
Ensure: Updates candidate outgoing edges for connected components and tightens bounds

 1: q_rad = 0 if q_only else R[n_q]
 2: r_rad = 0 if r_only else R[n_r]
 3: dmin = max(0.0, dpiv - q_rad - r_rad)
 4: p = C[n_q],  q = C[n_r]

    // --- STEP 1: Borůvka Pruning Bound ---
 5: b_nq = bounds[n_q]
 6: if (not q_only) and num_descendants[n_q] ≤ 64 then
 7:     b_exact = max_{p_sub ∈ descendants(n_q)} (cand_dist[comp_of_point[p_sub]])
 8:     if b_exact < b_nq then
 9:         b_nq = b_exact
10:     end if
11: end if
12: if dmin ≥ b_nq then
13:     return                                      // Geometric prune: no edge can improve current best
14: end if

    // --- STEP 2: Same-Component Prune ---
15: if comp_of_node[n_q] == comp_of_node[n_r] and comp_of_node[n_q] ≥ 0 then
16:     return                                      // All points in both subtrees in same component
17: end if

    // --- STEP 3: Base Case (Both are effective leaves) ---
18: q_has_children = (not q_only) and length(children[n_q]) > 0
19: r_has_children = (not r_only) and length(children[n_r]) > 0
20: if not q_has_children and not r_has_children then
21:     if p == q then return end if
22:     comp1 = comp_of_point[p]
23:     comp2 = comp_of_point[q]
24:     if comp1 == comp2 then return end if
25:     if core_dist[p] > cand_dist[comp1] or core_dist[q] > cand_dist[comp1] then
26:         return                                  // Core distance early exit
27:     end if
28:     mr_dist = max(dpiv / alpha, core_dist[p], core_dist[q])
29:     if mr_dist < cand_dist[comp1] then
30:         cand_dist[comp1] = mr_dist
31:         cand_point[comp1] = p
32:         cand_neighbor[comp1] = q
33:     end if
34:     if mr_dist < cand_dist[comp2] then
35:         cand_dist[comp2] = mr_dist
36:         cand_point[comp2] = q
37:         cand_neighbor[comp2] = p
38:     end if
39:     if cand_dist[comp1] < bounds[n_q] then
40:         bounds[n_q] = cand_dist[comp1]
41:         PropagateBoundsUp(n_q)                  // Propagate tighter bound upward
42:     end if
43:     return
44: end if

    // --- STEP 4: Scale-Synchronized Descent Decision ---
45: if not q_has_children then
46:     descend_r = true
47: else if not r_has_children then
48:     descend_r = false
49: else if level[n_q] > level[n_r] then
50:     descend_r = false                           // Query higher -> expand query
51: else if level[n_r] > level[n_q] then
52:     descend_r = true                            // Reference higher -> expand reference
53: else
54:     descend_r = (r_rad > q_rad)                 // Tie-break: expand wider ball
55: end if

    // --- STEP 5: Recursive Expansion with Self-Child Simulation ---
56: if descend_r then
57:     DualTreeBoruvka(n_q, n_r, q_only, true, dpiv)   // Simulate self-child of n_r
58:     for each child c ∈ children[n_r] do
59:         dc = d(C[n_q], C[c])
60:         Insert child c in candidate list sorted by: dc - q_rad - R[c] ascending
61:     end for
62:     for each candidate c in sorted list do
63:         DualTreeBoruvka(n_q, c, q_only, false, dc)
64:     end for
65: else
66:     DualTreeBoruvka(n_q, n_r, true, r_only, dpiv)   // Simulate self-child of n_q
67:     for each child c ∈ children[n_q] do
68:         dc = d(C[c], C[n_r])
69:         Insert child c in candidate list sorted by: dc - R[c] - r_rad ascending
70:     end for
71:     for each candidate c in sorted list do
72:         DualTreeBoruvka(c, n_r, false, r_only, dc)
73:     end for
74: end if
-----------------------------------------------------------------------------
```

```text
Procedure PropagateBoundsUp(start_node)
-----------------------------------------------------------------------------
 1: curr = start_node
 2: parent = parent_of[curr]
 3: while parent ≠ -1 do
 4:     max_ch_bound = 0.0
 5:     for each child c ∈ children[parent] do
 6:         if bounds[c] > max_ch_bound then
 7:             max_ch_bound = bounds[c]
 8:         end if
 9:     end for
10:     if max_ch_bound < bounds[parent] then
11:         bounds[parent] = max_ch_bound
12:         curr = parent
13:         parent = parent_of[curr]
14:     else
15:         break
16:     end if
17: end while
-----------------------------------------------------------------------------
```

```text
Algorithm: Complete Cover Tree Borůvka MST Driver (spanning_tree)
-----------------------------------------------------------------------------
Require: Cover tree T, dataset X, min_samples m_pts, softening parameter alpha
Ensure: MST edges E

 1: core_dist = AllKNN(T, k = m_pts)
 2: Initialize UnionFind with n singleton components
 3: candidate_point[:] = -1,  candidate_neighbor[:] = -1,  candidate_dist[:] = ∞
 4: Initialize candidate edges from k-NN nearest neighbors with smaller/equal core distance
 5: update_components()
 6: bounds[N] = ∞ for all nodes N in T
 7: num_components = n
 8: while num_components > 1 do
 9:     DualTreeBoruvka(T.root, T.root, false, false, 0.0)
10:     for each component c do
11:         if candidate_point[c] ≠ -1 and candidate_neighbor[c] ≠ -1 then
12:             src = Find(candidate_point[c]),  dst = Find(candidate_neighbor[c])
13:             if src ≠ dst then
14:                 Add edge (candidate_point[c], candidate_neighbor[c], candidate_dist[c]) to E
15:                 Union(src, dst)
16:             end if
17:         end if
18:     end for
19:     num_components = update_components()
20:     bounds[N] = ∞ for all nodes N in T
21: end while
22: return E
-----------------------------------------------------------------------------
```
