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