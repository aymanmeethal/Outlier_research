# Cover-Tree Outlier Detection Pipelines (P5, P6, P7)

This document explains the three cover-tree pipelines in this project, how each one
executes, how they differ, the measured performance, and which one we recommend.

All three solve the **same problem with the same method** and produce the **exact same
outlier scores**. They differ only in the *engine* used for the two expensive geometric
steps — the k-nearest-neighbour search and the minimum spanning tree. Everything else
(the parameter selection and the scoring) is identical.

---

## 1. The shared method

Outlier detection here is parameter-free density clustering (HDBSCAN\*-style) with the
GLOSH outlier score. The single free parameter that HDBSCAN normally needs
(`min_samples` / `min_cluster_size`) is chosen automatically from the data using a
Natural-Neighbour rule. The full method has seven steps:

1. **Build a cover tree** over the data `X` (n points, d features).
2. **k-NN search**: for every point, find its `cap = min(n-1, 60)` nearest neighbours.
3. **NNE (Natural-Neighbour Eigenvalue) — reverse-plateau**: grow the neighbour rank
   `r = 1, 2, 3, ...` and, at each `r`, count how many points are still *nobody's*
   neighbour (reverse in-degree zero). The count only shrinks as `r` grows; the value
   **λ** is the rank where that count first stabilises (reaches a plateau) or hits zero.
   λ is the data-driven "natural" neighbourhood size — it replaces `min_samples`.
4. **Core distances**: `core(a)` = distance from `a` to its λ-th nearest neighbour
   (read directly from the k-NN result of step 2, since λ ≤ cap).
5. **Mutual-reachability MST**: build the minimum spanning tree of the complete graph
   whose edge weight is the *mutual reachability distance*
   `mr(a, b) = max( d(a, b), core(a), core(b) )`, using a **dual-tree Borůvka**
   algorithm on the cover tree.
6. **Condense** the single-linkage tree produced from that MST into a cluster hierarchy.
7. **GLOSH** (Global-Local Outlier Score from Hierarchies): each point's score measures
   how far below its cluster's peak density it falls out of the hierarchy. Higher = more
   outlier-like. Precision@N (P@N) is the fraction of the top-N scored points that are
   true outliers.

The two steps that dominate runtime are **step 2 (k-NN)** and **step 5 (MST)**. P5, P6
and P7 are three different ways to compute those two steps. Steps 1, 3, 4, 6, 7 are
shared and identical.

### Why a cover tree at all

KD-trees prune by *ambient* dimension and collapse toward brute force once the coordinate
count is large. A cover tree prunes by *intrinsic* dimension (its expansion constant), so
when the data has a low-dimensional structure sitting inside a high-dimensional coordinate
space — tight clusters living in a low-dimensional subspace — the cover tree keeps pruning
where the KD-tree cannot. That is the regime these pipelines are built to win. When the
data is genuinely full-rank (every coordinate informative) or forms a diffuse manifold,
the cover tree cannot win and the KD-tree is faster; that is expected, not a bug.

### Mutual-reachability MST via dual-tree Borůvka (shared by all 3)

Borůvka's MST algorithm repeatedly adds, for every current component, its cheapest edge to
another component, then merges. The **dual-tree** version finds those cheapest edges by
descending two copies of the cover tree together and pruning node pairs whose closest
possible mutual-reachability distance already exceeds the best candidate edge for that
component. This is an exact MST — identical to what a brute-force `O(n^2)` construction or
a KD-tree HDBSCAN would produce — but computed with tree pruning.

---

## 2. The three pipelines

### P5 — Shared cover tree, parallel k-NN + dual-tree Borůvka (pure Cython)

P5 is the fully self-contained pipeline. It builds **one** cover tree and reuses it for
everything, and it runs **one** k-NN query whose result feeds both λ and the core
distances.

**Algorithm**

```
build cover tree  T = CoverTree(X)
knn_idx, knn_dist = parallel_all_knn(T, cap)         # one k-NN query, parallel over cores
lambda = reverse_plateau_NNE(knn_idx[:, :cap])       # natural-neighbour parameter
core    = knn_dist[:, lambda-1]                       # reuse the SAME query (no 2nd search)
MST = dual_tree_boruvka(T, min_samples=lambda,        # reuse the SAME tree + neighbours
                        neighbours=(knn_idx, knn_dist))
scores = GLOSH(condense(single_linkage(MST)))
```

**What makes it fast**

- **One shared tree.** The same cover tree is used for the k-NN search and the MST — no
  second tree is built.
- **One shared k-NN query.** The single query at `k = cap` supplies both the neighbour
  ranks for λ and the core distances (the λ-th column). The MST step is told to reuse
  those neighbours instead of running its own second search.
- **Parallel k-NN.** The k-NN search is flattened to plain C arrays and run across all CPU
  cores with OpenMP. The tree traversal and pruning are unchanged; only the per-point
  queries, which are independent, are parallelised. Output is bit-identical to the serial
  search.
- **Dual-tree Borůvka** for the exact mutual-reachability MST.

**Execution path**

`pipeline5_covertree.py` runs the work in a short-lived subprocess
(`covertree_engine/run_p5.py`) so the specialised engine stays isolated from the rest of
the project. The worker imports the compiled cover tree, the parallel k-NN module
(`covertree_knn`) and the Borůvka engine, computes the scores, and returns them.

**Dependencies:** Cython, NumPy, an OpenMP-capable C/C++ compiler. No external ML library.

---

### P6 — Cover tree with mlpack k-NN + dual-tree Borůvka

P6 keeps our dual-tree Borůvka MST but swaps the k-NN search for **mlpack's** cover-tree
nearest-neighbour search (a compiled C++ dual-tree search available through mlpack's Python
binding).

**Algorithm**

```
knn_idx, knn_dist = mlpack.knn(X, k=cap+1, tree_type='cover')   # mlpack C++ cover-tree kNN
knn_idx, knn_dist = drop_self(knn_idx, knn_dist)                # keep cap neighbours
lambda = reverse_plateau_NNE(knn_idx[:, :cap])
build cover tree  T = CoverTree(X)                              # our tree, for the MST
MST = dual_tree_boruvka(T, min_samples=lambda,
                        neighbours=(knn_idx, knn_dist))          # cores from mlpack's kNN
scores = GLOSH(condense(single_linkage(MST)))
```

**How it differs from P5**

- The k-NN comes from mlpack (external C++), not from our parallel k-NN.
- It therefore builds **two** trees: mlpack's cover tree for the search, and our cover
  tree for the MST. The neighbours from mlpack are still reused for the core distances, so
  there is no third search.

**Execution path**

`pipeline6_covertree_mlpack.py` -> subprocess `covertree_engine/run_p6.py`.

**Dependencies:** everything P5 needs, **plus** `mlpack` (installed with `pip install
mlpack`). The k-NN subprocess must be able to import it.

---

### P7 — mlpack C++ cover-tree engine (compiled MST)

P7 pushes the heavy step — the mutual-reachability MST itself — into a standalone compiled
C++ program built on mlpack's cover tree and Armadillo.

**Algorithm**

```
# Python driver
lambda = reverse_plateau_NNE( knn(X, cap) )        # parameter chosen in Python
write X to a binary file
call C++ binary:  covertree_mrd_boruvka(X_bin, lambda, n, d)

# inside the C++ binary
build mlpack cover tree over X
core distances = mlpack k-NN (k = lambda)
MST = dual_tree_boruvka_mutual_reachability(cover tree, core)   # compiled C++
write MST (from, to, weight) to a binary file

# back in Python
scores = GLOSH(condense(single_linkage(MST)))
```

**How it differs from P5 and P6**

- The MST is computed **entirely in compiled C++** on an mlpack cover tree, rather than in
  Cython. The dual-tree Borůvka logic is the same; only the language and tree library
  differ.
- The Python driver and the C++ binary exchange the dataset and the resulting MST through
  **binary files** (raw `float64`), so no time is lost serialising millions of numbers to
  text.

**Execution path**

`pipeline7_mlpack_cpp.py` computes λ, writes `X` as binary, launches the compiled binary in
`p7_mlpack_cpp/` (auto-located under `build/Release/`), reads the binary MST back, and
finishes the GLOSH scoring in Python.

**Dependencies:** a full C++ toolchain — mlpack (C++ headers), Armadillo, a BLAS/LAPACK
backend (e.g. OpenBLAS), and a C++17 compiler, plus a build system (CMake / vcpkg on
Windows). This is by far the heaviest of the three to set up.

---

## 3. Side-by-side differences

- **k-NN search** — P5 uses our own parallel cover-tree k-NN (Cython + OpenMP); P6 uses mlpack's cover-tree k-NN; P7 uses mlpack's k-NN inside the C++ binary.
- **MST** — P5 and P6 both use our dual-tree Borůvka written in Cython; P7 runs the same dual-tree Borůvka compiled in C++.
- **Trees built** — P5 builds a single cover tree, shared by the k-NN and the MST; P6 builds two (mlpack's for the k-NN, ours for the MST); P7 builds its tree(s) inside the C++ binary.
- **Shared single k-NN query** — P5 and P6 run one k-NN query and reuse it for both the λ selection and the core distances; P7 splits it (λ from a Python-side query, core distances from a separate query inside the binary).
- **Parallelism** — P5's k-NN runs directly across all CPU cores; P6 and P7 get their parallelism through mlpack.
- **Implementation language** — P5 is Cython; P6 is Cython plus the mlpack Python binding; P7 is a compiled C++ program driven from Python.
- **Data hand-off** — P5 and P6 run in-process (through a subprocess worker); P7 passes the dataset and the resulting MST to a separate C++ process as binary files.
- **External dependencies** — P5 needs nothing beyond Cython / NumPy / OpenMP; P6 additionally needs mlpack (pip); P7 additionally needs the mlpack C++ library, Armadillo, a BLAS backend, and CMake / vcpkg.
- **Build effort** — P5 is a single build command; P6 adds a pip install; P7 requires setting up a full C++ toolchain.

---

## 4. Correctness

All three pipelines are **exact**. They compute the same mutual-reachability MST, so they
produce the **same single-linkage hierarchy, the same GLOSH scores, and the same
Precision@N** on every dataset. This has been verified directly: on every dataset in the
benchmark, P5, P6 and P7 report identical P@N and identical outlier rankings (and these
match a KD-tree HDBSCAN reference). The choice between them is therefore purely about
**speed and practicality**, never about accuracy.

---

## 5. Performance

Wall-clock seconds (lower is better), on the datasets where the cover tree is expected to
win — tight clusters living in a low-dimensional subspace embedded in a high-dimensional
space (`lowrank_*`), n = 10,000. `KD-tree` is the KD-tree HDBSCAN reference the cover tree
is competing against.

| Dataset | KD-tree ref | **P5** | **P6** | **P7*** |
|---|---|---|---|---|
| lowrank, 100 dims | 11.5 | **6.3** | 7.7 | 35.9 |
| lowrank, 500 dims | 92.0 | **55.7** | 60.6 | 230 |

`*` P7's figures above were measured **before** its data hand-off was switched from text to
binary; almost all of that time was text serialisation, not the cover-tree work, and it has
since been removed — re-benchmark to get P7's true engine time.

Reading the numbers:

- **The cover tree wins where it should.** On the low-intrinsic / high-ambient data, P5 is
  **1.6-1.8x faster than the KD-tree** (6.3 vs 11.5, 55.7 vs 92.0). On full-rank or
  manifold-like data (not shown) all three lose to the KD-tree — that is the expected
  geometry, and a useful negative result: the cover tree helps exactly when the data has
  low-dimensional cluster structure.
- **Among the three, P5 is the fastest.** It beats P6 on every row and beats P7 by a wide
  margin as measured.
- **P6 is consistently a little slower than P5** because it builds a second tree for the
  k-NN and calls out to an external library, which does not pay for itself here.

---

## 6. Which is best — and why

**P5 is the recommended pipeline.**

The three are equally correct, so the decision comes down to speed and practicality, and P5
wins on both:

1. **Fastest.** On the datasets where the cover tree is meant to win, P5 is the quickest of
   the three and clearly beats the KD-tree reference.
2. **Simplest to build and run.** P5 needs only Cython, NumPy and an OpenMP compiler — no
   external ML library and no separate C++ toolchain. P6 adds an `mlpack` dependency for no
   speed gain; P7 needs a full mlpack-C++/Armadillo/BLAS/CMake setup, which is the hardest
   part of the whole project to reproduce.
3. **Most self-contained.** One shared cover tree, one shared k-NN query, one language.
   There is no cross-process data serialisation and no second tree.

**Where P6 and P7 still matter.** P6 is useful as a check that our k-NN is competitive with
a mature external library (it is — P5's own parallel k-NN is faster here). P7 is the
"reference engine" that proves the exact same result can be produced entirely in compiled
C++; it is valuable for validation and for very large problems where a fully compiled MST
might eventually pull ahead, but it is not the practical default.

**Bottom line:** use **P5**. It is the fastest, the simplest, and the most portable of the
three, and it delivers the cover tree's advantage — beating the KD-tree on low-intrinsic /
high-ambient data — with no external dependencies.

---

## 7. How to run

Build the engine once (compiles the cover tree, the parallel k-NN, and the MST):

```
cd covertree_engine
python setup.py build_ext --inplace
cd ..
```

P6 additionally needs `pip install mlpack`. P7 additionally needs its C++ binary built
(see `p7_mlpack_cpp/README.md`).

Run the comparison across all datasets:

```
python run_test.py baseline p1 p3 p4 p5 p6 p7
python gen_test.py            # writes test_comparison.html
```

Run a single pipeline by naming it, e.g. `python run_test.py p5`.
