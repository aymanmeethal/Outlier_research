# Scalable Auto-GLOSH-NNE Outlier Detection — Project Summary

*A start-to-finish account: the two papers we build on, the pipelines we proposed (P1, P4, P5.2), the neighbor-estimation algorithm we corrected, the problems we solved, and what is genuinely new in our work.*

> Note: fill in the exact citation details for "Paper 1" and "Paper 2" from your references. Below they are described by the role they play in the project.

---

## 1. The problem we are working on

The task is **unsupervised outlier detection**: given a dataset with no labels, score every point by how anomalous it is. A powerful family of methods is **density-based**: build a cluster hierarchy (HDBSCAN) and read an outlier score off it (**GLOSH** — the Global-Local Outlier Score from Hierarchies). GLOSH scores a point by how low its density is compared to the densest region of the cluster it belongs to.

The practical catch is that these methods need a **parameter** — `min_samples` / `min_cluster_size`, which we call **λ (lambda)**. It sets the neighborhood scale that defines "density." Pick λ wrong and the scores are wrong. In an unsupervised setting there are no labels to tune it against, so choosing λ by hand is unprincipled.

The whole project is about choosing λ automatically and then computing the GLOSH scores **correctly and fast**, even on high-dimensional and large datasets.

---

## 2. Paper 1 — the benchmark and the outlier taxonomy

Paper 1 gives us the **evaluation ground**: a set of **18 datasets** — 15 real (classical tabular data, plus computer-vision embeddings via ViT and NLP embeddings via BERT) and 3 controlled synthetic shapes (Anisotropic, Banana, Circular).

Its second contribution is a **taxonomy of outlier types**. Each dataset comes in variants that inject different kinds of anomalies:

- **G — global** outliers (far from everything),
- **C — cluster/clumped** outliers,
- **L — local** outliers (anomalous only relative to their local neighborhood),
- **M — the real/mixed** version of the dataset.

This matters because a detector can be good at global outliers and useless at local ones. Paper 1 lets us test against each type. In our comparison we use the **M (real)** variant of the 15 real datasets and the global variant of the 3 synthetic ones.

---

## 3. Paper 2 — Auto-GLOSH-NNE (the method we build on)

Paper 2 removes the manual λ. It selects λ automatically using a **natural-neighbor / reverse-nearest-neighbor** idea (our "NNE" step). The intuition:

> Grow the neighborhood rank `r = 1, 2, 3, …`. At each `r`, look at every point's `r`-th nearest neighbor and give that neighbor a "reverse vote." Keep track of how many points have received **no reverse votes yet**. As `r` grows this count falls. When it **stops changing** — reaches a stable plateau (or hits zero) — the data has revealed its natural neighborhood scale. That `r` becomes **λ**.

Once λ is fixed, Paper 2 runs the standard density-clustering pipeline with it: compute core distances, build the mutual-reachability graph, extract its minimum spanning tree (MST) with HDBSCAN's **Borůvka** algorithm, condense the cluster tree, and read out **GLOSH** scores. Accuracy is measured with **Precision@N** (of the N true outliers, how many are in the top-N scored points).

**The reference implementation — our "baseline."** In the baseline, the NNE step builds a **KD-tree** to do its neighbor search, and then HDBSCAN builds a **second KD-tree** to build the MST. Two separate trees, exact, KD-tree based.

---

## 4. The problems we identified in the baseline

1. **Redundant work.** The baseline builds two spatial indexes over the same data — one for NNE, one for the MST. That is wasted computation.
2. **The curse of dimensionality.** KD-trees lose their pruning power as dimension rises; past a few dozen dimensions they degrade toward brute force. Our stress datasets (synthetic 300-d and 500-d, MVTec 1000-d, 20news 768-d) are exactly where KD-trees struggle.
3. **Poor scaling to large N.** Exact trees become slow as the number of points grows.
4. **A correctness bug in the λ search.** The neighbor search in the NNE step was **capped** (at 60 neighbors). On some datasets the true plateau is beyond that cap, so the search stopped early and returned a **wrong λ** — an artifact of the cap, not a property of the data (e.g., a low-rank dataset whose true λ is 228 was being reported as 60).

---

## 5. What we proposed

### 5.1 A corrected neighbor-estimation algorithm (our modified NNE)

We rewrote the λ selection as an **uncapped, adaptive reverse-plateau** search. Instead of stopping at a fixed cap, it **grows the neighbor budget on demand** (doubling it as needed) so it can always reach the true plateau, however large. It uses a **stability criterion** — the plateau must hold for long enough (a `√`-based patience rule) before λ is accepted — which makes it robust to noise in the reverse-vote counts.

This is both a **correctness fix** (removes the cap artifact — λ values that were wrong become right) and a **fidelity result**: with the corrected λ, our scores reproduce Paper 2's published results on the clean G/C/L variants. So we are faithful to the method *and* we fixed a flaw in how it was being run.

### 5.2 Three faster, more scalable pipelines

All three produce the same GLOSH-based outlier scores as the baseline; they differ in **how** they do the neighbor search and MST. The unifying idea is to **share one spatial index** between the NNE step and the HDBSCAN MST instead of building two.

**P1 — Shared KD-tree (exact).** Build **one** KD-tree and use it for both the NNE λ-search and the HDBSCAN Borůvka MST. Same math as the baseline, but with the redundant second tree removed — roughly **3× faster**, and bit-for-bit exact.

**P4 — HNSW + fast_hdbscan (approximate, high-dimensional).** Replace the exact tree with **HNSW**, an approximate nearest-neighbor graph that stays fast in high dimensions and at large N, and pair it with **fast_hdbscan** for the clustering. This is the pipeline for the regime where exact trees fall apart — high-dimensional, large data — trading a controlled amount of approximation for scalability.

**P5.2 — Cover-tree dual-tree (exact, our main technical contribution).** Use a **cover tree**, which adapts to the *intrinsic* dimension of the data rather than the ambient dimension, so it excels when the data secretly lives on a low-dimensional manifold (our low-rank datasets). One cover tree is shared between an **all-points k-NN dual-tree traversal** (for the NNE step and core distances) and the HDBSCAN **cover-tree Borůvka MST**.

### 5.3 The optimized cover-tree engine behind P5.2 (the deepest work)

P5.2 is where most of the engineering went. The all-k-NN dual-tree traversal is **single-sided with scale-synchronized descent and exact pruning bounds**, and the child ordering uses C++ `std::sort`. The largest wins came from the **distance kernel**: the reference and baseline implementations compute Euclidean distance with a plain scalar loop that the Windows compiler does not vectorize. We wrote **explicit AVX2 SIMD kernels** (processing four doubles per instruction with multiple accumulators) and pointed **both** the k-NN search **and** the HDBSCAN Borůvka MST at them. The result is an engine that stays **exact to machine precision** (verified against brute force) while matching or beating strong reference implementations (mlpack's cover tree, and a competing cover-tree implementation) in speed.

In short: the k-NN part *and* the clustering (MST) part of P5.2 are now both SIMD-accelerated, so the pipeline is fast end-to-end rather than fast in one half and slow in the other.

---

## 6. The full pipeline, end to end

Every pipeline follows the same logical stages; they differ only in the index used:

1. **Build a spatial index** over the data (KD-tree / HNSW / cover tree).
2. **NNE λ selection** — our corrected uncapped reverse-plateau search, using that index for neighbor queries.
3. **Core distances** — each point's λ-th neighbor distance (reused from step 2, not recomputed).
4. **Mutual-reachability MST** — Borůvka, using the *same* index (shared), producing the cluster hierarchy.
5. **Condense the tree → GLOSH scores** (with a corrected GLOSH computation).
6. **Evaluate** with Precision@N against the labels.

---

## 7. What is novel in our work

- **One shared index instead of two.** Auto-GLOSH-NNE as published builds a separate structure for the λ-search and for the clustering. Sharing a single index across both stages is our design change and it removes real redundant work (this is where P1's ~3× comes from).
- **Extending Auto-GLOSH-NNE beyond KD-trees.** We bring two new index families to the method: **HNSW** (approximate, for high-dimensional/large data) and an **exact cover-tree dual-tree** (for low-intrinsic-dimension data). This makes the method usable in regimes where the original KD-tree baseline is impractical.
- **A corrected λ algorithm.** The uncapped adaptive reverse-plateau search fixes the cap artifact and yields the correct λ, while still reproducing the paper's clean-variant results.
- **An exact, SIMD-optimized cover-tree + Borůvka engine.** Hand-written AVX2 distance kernels driving both the dual-tree k-NN and the mutual-reachability MST, with a scale-synchronized dual-tree traversal — exact, yet competitive with or faster than established libraries. This is a systems/engineering contribution on top of the algorithmic one.

---

## 8. Results, in one line

Across the 18 paper datasets plus our high-dimensional and low-rank stress sets, the three pipelines **match the baseline's Precision@N** (they compute the same scores, P1 and P5.2 exactly; P4 near-exactly) while being **faster** — P1 by removing the redundant tree, P4 by scaling into high dimensions, and P5.2 by combining a cover tree with SIMD-accelerated distance kernels in both the k-NN and the MST. The exact per-dataset numbers are in your `test_comparison.html` / `test_comparison18.html` tables.

---

## 9. How to pitch it to your supervisor (30 seconds)

> "Paper 2 automates the hard parameter in density-based outlier detection using a natural-neighbor rule, and validates on Paper 1's 18-dataset benchmark, but its reference implementation is a two-KD-tree pipeline that doesn't scale to high dimensions and had a capped neighbor search that returned wrong λ on some data. We fixed the λ search (uncapped, adaptive, robust), and we re-engineered the pipeline three ways that share a single index: an exact shared KD-tree (~3× faster), an HNSW-based approximate version for high-dimensional/large data, and an exact cover-tree dual-tree engine with hand-written AVX2 kernels for both the k-NN and the clustering MST. Same accuracy as the reference, substantially faster, and now scalable to regimes the original couldn't handle."
