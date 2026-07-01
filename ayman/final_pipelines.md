# Final Pipelines + Implementability Verdict
### Three production-shaped algorithms, grounded in the actual library source

This document gives you (1) a **straight answer on whether Pipeline 1 can be built**, verified against the real code in `hdbscan`, `fast_hdbscan`, and related repos, and (2) the **final, concrete algorithm for all three pipelines** with the actual library functions you'd call. Read Part 0 first — it changes how Pipeline 1 should be implemented.

---
---

# PART 0 — Can Pipeline 1 actually be built? (verdict first)

**Short answer: YES — and more cleanly than the earlier "you must fork everything" framing suggested.** But there's an important prior-art repo you must cite, and a free correctness oracle you should use. Here's exactly what the code allows.

## 0.1 The crux question

Pipeline 1 claims: *build one KD-tree, reuse it for ASNN (Step 1), core distances (Step 2a), and the Borůvka MST (Step 2b), instead of building separate trees.* The whole claim hinges on a single code-level question:

> **Will the existing dual-tree Borůvka accept (a) a prebuilt KD-tree and (b) externally computed core distances?**

I read the source. Here's the verdict, with the exact evidence.

## 0.2 What the code actually allows (four findings)

**Finding 1 — `KDTreeBoruvkaAlgorithm` DOES accept a prebuilt KD-tree.** From `hdbscan/hdbscan_.py`, the `_hdbscan_boruvka_kdtree` function:

```python
tree = KDTree(X, metric=metric, leaf_size=leaf_size)        # built once
alg  = KDTreeBoruvkaAlgorithm(
           tree,                       # <-- YOUR prebuilt tree is the first argument
           min_samples,                # = mpts = λ
           metric=metric,
           leaf_size=leaf_size // 3,   # <-- but it builds a SECOND tree internally
           approx_min_span_tree=approx_min_span_tree,
           n_jobs=core_dist_n_jobs)
min_spanning_tree = alg.spanning_tree()
```

The class docstring (in `_hdbscan_boruvka.pyx`) confirms it: *"The tree passed in is used for a kNN search for core distance. A second tree is constructed with a smaller leaf size for Boruvka; this is that leaf size."* So you **can** hand it the tree you built for ASNN. ✓ (partial reuse: the kNN/core-distance step.)

**Finding 2 — but it recomputes core distances internally and builds a second tree.** Inside `_compute_bounds` (the source of GitHub issue #156), it does its own:

```python
knn_dist, knn_indices = self.core_dist_tree.query(
    self.tree.data, k=self.min_samples, dualtree=True, breadth_first=True)
```

So the stock Borůvka class does **not** expose an "externally supplied core distances" argument, and it constructs a second small-leaf tree for the traversal. Literal "one tree, no recomputation" is not available off-the-shelf in this path. ✗

**Finding 3 — the Prim's path DOES accept external core distances.** From the same file, `_hdbscan_prims_kdtree`:

```python
tree = KDTree(X, metric=metric, leaf_size=leaf_size)
core_distances = tree.query(X, k=min_samples, dualtree=True, breadth_first=True)[0][:, -1]
min_spanning_tree = mst_linkage_core_vector(X, core_distances, dist_metric, alpha)  # <-- external core dists!
single_linkage_tree = label(min_spanning_tree)
```

`mst_linkage_core_vector(X, core_distances, dist_metric, alpha)` takes **externally computed core distances** as a direct argument. The catch: this is Prim's over the implicit mutual-reachability graph — **O(n²)**, not sub-quadratic. But it proves the "feed external core distances into the MST" pattern is fully supported, and it's the perfect exact oracle (see 0.5). ✓ (for correctness, not for speed)

**Finding 4 — `fast_hdbscan` is explicitly built for component reuse.** The Tutte Institute repo README states it is *"much simpler and more approachable for extending or using components from"* and ships a **numba KD-tree, disjoint set, and Borůvka MST** as reusable pieces. This is the cleanest base for a *custom* shared-index pipeline because you control the Borůvka loop directly (so you can feed it your tree and your core distances), with no Cython recompilation.

## 0.3 The verdict — three implementable paths, in increasing reward

| Path | What you do | Sharing achieved | Effort | Speed |
|---|---|---|---|---|
| **A (today)** | Pass your ASNN tree to `KDTreeBoruvkaAlgorithm(tree, λ, ...)` | tree reused for core-dist kNN; 2nd traversal tree + core-dist recompute still internal | **none** (stock library) | sub-quadratic |
| **B (fork)** | Edit `_hdbscan_boruvka.pyx`: skip the 2nd tree, accept external core distances | literal single shared index | Cython edit + recompile | sub-quadratic |
| **C (recommended)** | Build on `fast_hdbscan`'s numba KD-tree + Borůvka; write ASNN on the same numba tree; feed it your core distances | literal single shared index, no Cython pain | moderate (numba) | sub-quadratic, multicore |

**All three are real and buildable.** Path A works this afternoon and already demonstrates index reuse (you stop building a separate tree for the kNN step). Path C is the one to write the paper around — it gives you the literal single-shared-index claim *and* it's the same route a respected library (`multi_mst`, below) already took, so it's proven feasible.

## 0.4 ⚠ Prior art you MUST cite: `vda-lab/multi_mst`

This is the most important thing in this document for your novelty story. The `multi_mst` repo (vda-lab, "Manifold Modelling with Minimum Spanning Trees") states: *"Most code — including the numba KD-tree, disjoint set and Boruvka MST construction implementation — is adapted from fast_hdbscan,"* and: *"We combined Boruvka's algorithm with NN-Descent to find neighbors that are not already connected in the MST being built. This variant supports all distance metrics implemented in pynndescent and precomputed distances."*

**What this means for you:**
- The **"reuse fast_hdbscan's numba Borůvka components" engineering pattern (Path C) is precedented.** Good news — it proves Pipeline 1 is buildable. You're not claiming that pattern as novel; you're using a proven technique.
- The **"Borůvka + NN-Descent for approximate MST" idea (close to your Pipeline 2 spirit) is also precedented** in `multi_mst`. You must distinguish: `multi_mst` is framed for **manifold modelling / UMAP visualization**, not for **GLOSH outlier detection**, not **parameter-free via NNE/λ**, and not **FISHDBC/HNSW**. Your contribution remains the *NNE-driven, parameter-free, GLOSH-outlier-detection* framing with a *shared index across NaN-search + density*. But cite `multi_mst` explicitly and state the difference, or a reviewer will.

## 0.5 The free correctness oracle (use this in your evaluation)

Because `mst_linkage_core_vector(X, core, dist_metric, alpha)` accepts external core distances and computes an **exact** MST (Finding 3), you get a built-in ground-truth check:

```
core_λ      = (your shared-tree core distances at mpts=λ)
mst_exact   = mst_linkage_core_vector(X, core_λ, dist_metric, alpha=1.0)   # exact, O(n²)
mst_yours   = (your shared-index Borůvka MST, Path A/B/C)
assert  total_weight(mst_yours) == total_weight(mst_exact)   # identical for exact Borůvka
```

Report this in the paper's correctness section: it proves your shared-index Borůvka produces the *same* MST as the exact reference, so any accuracy differences come only from ASNN/λ, never from the MST. This pre-empts the "did your optimization break correctness?" question.

---
---

# PART 1 — Baseline: Auto-GLOSH-NNE (Paper 2) — final algorithm

This is your control arm. It exists in code: Paper 1's Auto-GLOSH lives at `NeuralClassifier/ParameterFree-HDBSCAN-Outlier-Detection` (`auto_glosh.py`), and Paper 2's NNE method replaces the elbow with λ and swaps in corrected GLOSH.

```
ALGORITHM  Baseline_AutoGLOSH_NNE(X)
INPUT   X : n×d data
OUTPUT  glosh[1..n], labels[1..n]

# --- Step 1: parameter selection via Natural Neighbor Eigenvalue ---
1.  tree_nn = KDTree(X)                          # tree #1 (for NaN-search)
2.  λ = NaN_SEARCH(X, tree_nn)                   # Paper 2 Algorithm 1; returns the NNE
        # r=1; nb[*]=0
        # loop: for each x: y = r-th NN(x); nb[y]++ ;  cnt=#(nb==0)
        #       break when cnt==0 or cnt unchanged ;  r++
        # λ = r

# --- Step 2: density machinery at mpts = λ (single hierarchy) ---
3.  mpts = λ ;  mclSize = λ
4.  # baseline uses the stock hdbscan pipeline (its OWN tree #2 + Borůvka), O(n²)-bounded
    core = tree.query(X, k=mpts)[:, -1]          # tree #2 built inside the library
    mst  = HDBSCAN_MST(X, core)                  # Borůvka or Prim's, library default
5.  ctree = condense_tree(label(mst), mclSize)

# --- Step 3: corrected GLOSH (NOT the buggy library default) ---
6.  glosh = GLOSH_CORRECTED(ctree)
        # for each cluster C: λ_max[C] = max lambda over ALL descendant leaves of C
        # for each x:  glosh[x] = (λ_max[C_x] − λ_val[x]) / λ_max[C_x]

# --- Step 4: threshold (optional; Paper 2 uses P@n and skips this) ---
7.  labels = POLAR(glosh)        # only if you need actual inlier/outlier labels
8.  return glosh, labels
```

**Key facts.** Two separate trees get built (NaN-search tree + library's internal tree), two separate near-O(n²) costs (NaN-search loop + MST). No CORE-SG (that was Paper 1's multi-minpts machinery; the NNE route needs only one hierarchy). Use **corrected** GLOSH (descendant-aware λ_max) — the stock Python `hdbscan` `outlier_scores_` underestimates (issue #628), which is exactly what Paper 2 fixes. **This is what your two pipelines must beat on speed at equal accuracy.**

---
---

# PART 2 — Pipeline 1: ASNN + shared KD-tree (exact, low/mid-dim) — final algorithm

The single-index version. Below is the **Path C** form (recommended); the inline notes show the **Path A** fallback that works with the stock library today.

```
ALGORITHM  Pipeline1_SharedIndex(X, leaf_size=20)
INPUT   X : n×d data (intended for d ≲ 20)
OUTPUT  glosh[1..n], labels[1..n]

# ================= ONE INDEX, BUILT ONCE =================
1.  tree = NumbaKDTree(X, leaf_size)             # Path C: fast_hdbscan's numba KD-tree
        # Path A fallback:  tree = sklearn.neighbors.KDTree(X, leaf_size=leaf_size)

# --- Step 1: STABILIZED ASNN on the shared tree -> λ ---
#     (stock ASNN's strict stop inflates λ under outliers; we graft NaNS's
#      count-stabilization escape — see "Why we deviate from stock ASNN" below)
2.  λ = ASNN_STABILIZED(X, tree)                 # accelerated NaN-search, reuses `tree`
        # Phase 1 (remote-point setup, once):
        #   for each x: find 1-NN via tree
        #   rd = max over x of dist(x, 1-NN(x))                 # remote radius (Def 5)
        #   for each x: SN(x) = pts within rd of x             # remote-region nbrs (Def 6,7)
        #   RS = { x : |SN(x)| < mean_x |SN(x)| }              # remote set (Def 8)
        #
        # Phase 2 (search loop — THIS is the patched part):
        #   r = 1 ; prev = +inf
        #   while RS not empty:
        #       nbrs = r-th NN (via tree) of the remote-region nbrs of RS
        #       RS  = RS \ (RS ∩ nbrs)            # drop remote pts that just got a reverse nbr
        #       if RS empty:           break       # original ASNN stop (global stable state)
        #       if |RS| == prev:       break       # ← ADDED: count-stabilization escape.
        #                                          #   RS stopped shrinking ⇒ leftovers are
        #                                          #   true outliers; do NOT keep growing r
        #       prev = |RS| ; r += 1
        #   λ = r
        # The leftover RS at break are the global outliers (nb==0 points), exactly as in NaNS.
3.  mpts = λ ;  mclSize = λ

# --- Step 2a: core distances FROM THE SAME TREE ---
4.  core = tree.query(X, k=λ)[:, -1]             # reuse #2 — no new tree

# --- Step 2b: dual-tree Borůvka FROM THE SAME TREE + these core distances ---
5.  mst = SharedBoruvka(tree, core, mpts=λ)      # Path C: fast_hdbscan Borůvka, fed YOUR core[]
        # Path A fallback (partial share, works today, no fork):
        #   alg = KDTreeBoruvkaAlgorithm(tree, λ, leaf_size=leaf_size//3)
        #   mst = alg.spanning_tree()            # reuses tree for kNN; recomputes core internally

# --- Step 2c: hierarchy ---
6.  slt   = label(mst[np.argsort(mst[:,2])])     # sort edges by weight, single-linkage label
7.  ctree = condense_tree(slt, mclSize)
        # ⚠ deterministic tie-break: on equal-weight edges, resolve cluster–cluster
        #   merges before point–cluster merges (Paper 2 §III.C fix)

# --- Step 3: corrected GLOSH ---
8.  glosh = GLOSH_CORRECTED(ctree)               # descendant-aware λ_max (issue #628 fix)

# --- Step 4: threshold ---
9.  labels = POLAR(glosh)
10. return glosh, labels

# ===== CORRECTNESS ORACLE (run once, not in the timed loop) =====
#   mst_exact = mst_linkage_core_vector(X, core, dist_metric, alpha=1.0)
#   assert total_weight(mst) == total_weight(mst_exact)
```

**What's shared, concretely.** One `tree` object answers: ASNN's r-th-NN queries (Step 1), the core-distance kNN (Step 2a), and the Borůvka traversal (Step 2b). In Path C you also avoid recomputing core distances inside Borůvka (you pass `core` in). **Inputs:** `X`, `leaf_size` (performance-only — does not change results; ~15–20 is a good Borůvka value). **Outputs:** scores + labels. **Parameter-free:** every model choice (mpts, mclSize) derives from λ; `leaf_size` is a tuning constant, not a model parameter.

**Why we deviate from stock ASNN (the count-stabilization fix).** Stock ASNN (Cheng et al., CCF BigData 2022, Algorithm 2) terminates only when its remote set `RS` empties — i.e. when *every* remote point has acquired at least one reverse neighbor (their "global stable state," Def 10–11). That is the *strict* form of the natural-stable-state rule. It is fine on clean clustering data — the authors show λ matches the exact NaNS value on 13/15 datasets — but it has a documented failure mode the authors state explicitly: *"in the worst case (with global outliers), the time complexity is similar to that of traditional method"* (i.e. O(n²)). The mechanism: a true global outlier is a remote point that never reciprocates, so `RS` never empties, so the loop keeps inflating `r` (hence λ) while chasing it. **Our task is outlier detection, so our input is by definition full of exactly those points** — the strict rule is unsafe here. The original NaNS algorithm (Cheng et al., Algorithm 1) already avoids this with a *count-stabilization* stop: it breaks when the number of zero-reverse-neighbor points stops changing (`Numb(r) == Numb(r−1)`), even if that number never reaches zero. We graft that escape onto ASNN's faster loop (the single added line in Step 1). This is **decoupled from speed**: ASNN's O(n log n) comes from *what* it searches (only remote points, locally, via the shared KD-tree), which is untouched; we borrow only NaNS's *stopping rule*, an O(1) integer check that can only end the loop *earlier*. So stabilized ASNN keeps O(n log n), stays far faster than NaNS, is *faster* than stock ASNN on outlier-heavy data (it cuts off outlier-chasing early), and — unlike stock ASNN — yields a **bounded λ under contamination**. The leftover `RS` at termination *are* the global outliers, which is a useful free by-product. Framed for the paper, this is a small but honest contribution: *adapting accelerated natural-neighbor search with a stabilization criterion for the contaminated-data regime that outlier detection guarantees.*


**Where it can break (watch list).**
- **Stock ASNN inflates λ on outliers.** If you call ASNN with its native strict stop (RS-empties), a single global outlier can blow up λ and push the cost toward O(n²) — the authors say so themselves. You MUST use the count-stabilization escape (Step 1). With it, λ is bounded and the leftover RS are your outliers. This is the difference between the pipeline working and silently producing a wrong, inflated λ on exactly the data it's meant for.
- **Tie-breaking** in condensation (step 7) must put cluster-merges before point-attachments, or you reproduce the Rust/Java structural bug. This changes λ_max → changes GLOSH, so it's not cosmetic.
- **Path A only partially shares** — fine for a first result, but for the literal single-index claim you need Path B or C. Be transparent about which you used.
- **d > ~20** → KD-tree pruning degrades → this pipeline loses its speed advantage → that's the handoff point to Pipeline 2.

---
---

# PART 3 — Pipeline 2: HNSW + FISHDBC (approximate, high-dim) — final algorithm

For data where exact KD-trees collapse. Uses **exact λ** (cheap, safe) + **approximate MST** (the scalable part) + a **refine-the-suspects** pass to protect outlier fidelity.

```
ALGORITHM  Pipeline2_Approx(X, M=16, efC=200, efS=max(200, λ), top_k)
INPUT   X : n×d data (intended for high d / large n)
OUTPUT  glosh[1..n], labels[1..n]

# --- Step 1: λ EXACTLY (do NOT approximate this) ---
1.  λ = NaN_SEARCH_STABILIZED(X)                 # exact NaN-search, count-stabilization stop
        # use the SAME count-stabilization rule as Pipeline 1 Step 1:
        # break when |zero-reverse-nbr set| stops shrinking, not only when it hits 0.
        # (strict SSS would inflate λ on global outliers here exactly as in Pipeline 1)
        # λ is small, search is ~O(n log n); leftover zero-RNN set = outliers.
        # this sidesteps FISHDBC-problem-1 (approx λ can violate Stable Searching State)
2.  mpts = λ ;  mclSize = λ

# --- Step 2: HNSW + FISHDBC -> approximate hierarchy ---
3.  hnsw = HNSW(X, M=M, efConstruction=efC, efSearch=efS)    # M ≥ λ, efS ≥ λ keeps it λ-tied
4.  # FISHDBC harvests distances HNSW already computed -> approximate MST
    state = FISHDBC_init(MinPts=λ)
    for x in X:
        FISHDBC_ADD(state, x, hnsw)              # rd = max(d(x,y), core(x), core(y)); Kruskal batches
    mst_approx = state.MST
5.  ctree = condense_tree(label(mst_approx), mclSize)        # tie-break rule as in Pipeline 1
6.  glosh = GLOSH_CORRECTED(ctree)               # approximate scores, descendant-aware λ_max

# --- Step 3: EXACT REFINEMENT of the top suspects (fixes FISHDBC-problem-2) ---
7.  suspects = indices of the top_k highest glosh[]           # outliers are rare -> cheap
8.  for x in suspects:
        core_exact[x] = exact_kNN(X, x, k=λ)[-1]              # exact core distance, few points
        recompute glosh[x] against the exact-refined attachment / λ_max
        # restores fidelity exactly where outliers live (the sparse fringe)

# --- Step 4: threshold ---
9.  labels = POLAR(glosh)
10. return glosh, labels
```

**Why this shape.** The two FISHDBC correctness warnings both get neutralized: **problem 1** (approximate λ may violate the Stable Searching State) is gone because λ is computed exactly in Step 1; **problem 2** (approximate GLOSH worst at the fringe) is shrunk by Step 3's exact refinement of just the top-k suspects — cheap because outliers are few, and it restores accuracy precisely where it matters. **Parameters M / efConstruction / efSearch** are index/approximation knobs, not model knobs — fix them to standard values (M=16, efC=200, efS high) and/or tie them to λ (M ≥ λ, efS ≥ λ) so they trace back to the data; report a sensitivity curve over `ef`, since Dell'Amico shows higher `ef` → closer to exact HDBSCAN*. The **two-pass "approximate-then-refine"** is itself a clean, publishable idea and is what distinguishes you from `multi_mst` (which has no outlier-fidelity refinement).

---
---

# PART 4 — Build order and decision points

**Build Pipeline 1 first, Path A, then Path C.**
1. **Reproduce the baseline** with the `auto_glosh.py` repo + corrected GLOSH + λ. Confirm your numbers match Paper 2's Auto-GLOSH-Corrected/NNE columns. (Sanity anchor.)
2. **Pipeline 1, Path A:** pass your ASNN tree into `KDTreeBoruvkaAlgorithm`. Verify identical scores to baseline (use the oracle in 0.5), measure the speed delta from dropping the separate kNN tree.
3. **Pipeline 1, Path C:** port to `fast_hdbscan`'s numba components for the literal single-index + multicore. This is the headline result. Re-run the oracle.
4. **Pipeline 2:** exact λ + FISHDBC + top-k refinement. Validate λ agreement and **outlier-subset** AUC/AP, not just overall.

**Decision points that change the story:**
- If Path A's partial sharing already gives most of the speedup, Path C becomes a "literal single-index" robustness result rather than the main speed win — still worth it, but frame honestly.
- If the oracle ever shows `mst_yours ≠ mst_exact`, your Borůvka or tie-breaking is wrong — fix before any benchmarking.
- If Pipeline 2's top-k refinement closes the outlier-subset gap to near-zero, *that* becomes a headline ("approximate speed, exact-quality outliers"); if it doesn't, pivot to "exact λ + approximate MST, with a measured fidelity cost."

**The honest novelty boundary (restate in your intro):** library bugs and CORE-SG removal are already done by Paper 2 — not yours. The `fast_hdbscan`-component-reuse and Borůvka+NN-descent patterns exist in `multi_mst` — not yours. **Yours** is the unification: a *parameter-free, NNE-driven, shared-index* GLOSH **outlier detector** with an exact low-dim path and an approximate-then-refine high-dim path, benchmarked head-to-head. That's a clean, defensible contribution.
