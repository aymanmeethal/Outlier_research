Here is a fully revised, clean manuscript plan with proper section-by-section content guidance, incorporating your instruction to avoid calling out brute force explicitly — complexity claims are stated neutrally as O(n²) where applicable.

---

# Manuscript Plan — Revised & Complete

**Suggested Title:**
*Scalable Parameter-Free Outlier Detection Using HDBSCAN Outlier Profiles with Cover Trees and HNSW*

---

## Abstract (~200 words) — *Write Last*

Cover the following points in order:

1. **The problem:** Unsupervised outlier detection is critical across many domains, but effective methods require careful parameter tuning that is typically infeasible without domain knowledge.
2. **Prior work:** Auto-GLOSH automated mpts selection using GLOSH profiles; Auto-GLOSH-NNE further improved this by correcting GLOSH implementation errors and replacing the unreliable elbow method with the Natural Neighbor Eigenvalue (NNE). Both prior methods have O(n²) time complexity, limiting scalability to large or high-dimensional datasets.
3. **Your contribution:** Two scalable, fully parameter-free pipelines — (1) an exact Cover Tree-based approach suited to data with low intrinsic dimensionality, and (2) an approximate HNSW-based approach for large-scale high-dimensional data.
4. **Key results:** Both pipelines significantly reduce runtime over the O(n²) baseline; accuracy is maintained or improved; validated on 18 standard benchmark datasets and 10 additional high-dimensional datasets.

**Index Terms:** Outlier Detection, HDBSCAN, GLOSH, Natural Neighbor, Cover Tree, HNSW, Parameter-Free, Scalable, High-Dimensional

---

## Section I — Introduction — *Write Last*

Write this section after all others are finalized so framing is accurate and precise.

**Paragraph 1 — Motivation and Problem Setting**
Define what an outlier is, citing Hawkins (1980). Motivate the problem with real-world applications: financial fraud detection, network intrusion detection, medical anomaly detection, traffic monitoring, and similar domains. Explain why unsupervised methods are necessary when labeled data is unavailable, and why fully automatic, parameter-free pipelines are the practical ideal.

**Paragraph 2 — GLOSH and the mpts Problem**
Introduce GLOSH (Campello et al., 2015) as a powerful hierarchical density-based outlier scoring method within the HDBSCAN* framework. Explain that it detects both local and global outliers via the cluster hierarchy. State its key limitation: sensitivity to the mpts parameter, which governs density estimation and significantly affects results; selecting a suitable value without prior data knowledge is non-trivial.

**Paragraph 3 — Auto-GLOSH and Its Limitation**
Introduce Ghosh et al. (Paper 1) as the first automated approach to mpts selection. Briefly describe GLOSH profiles, the ORD profile, and the elbow method. State the limitation: the elbow method is unreliable when the ORD profile contains multiple spikes, a known general weakness of elbow-based criteria (cite Schubert's discouragement of elbow methods for clustering tasks). Also note that the overall pipeline runs in O(n²) time.

**Paragraph 4 — Auto-GLOSH-NNE and Its Limitation**
Introduce Makhammadjonov et al. (Paper 2) as addressing two problems: correcting GLOSH implementation errors found across Python, R, Rust, and Java libraries, and replacing the unstable elbow method with the Natural Neighbor Eigenvalue (NNE) for robust, fully parameter-free mpts selection. State the remaining limitation clearly and neutrally: despite these improvements, the overall pipeline retains O(n²) complexity, making it computationally impractical for large or high-dimensional real-world datasets.

**Paragraph 5 — The Gap Your Work Fills**
State the gap precisely: while parameter selection is now fully automated and GLOSH scores are correctly computed, the computational bottleneck remains. Real-world datasets in genomics, text embeddings, image features, and network traffic are routinely large-scale and high-dimensional. A truly practical parameter-free outlier detection pipeline must be scalable in addition to being automatic. This is the gap your work addresses.

**Paragraph 6 — Summary of Contributions (bulleted list)**

- A **hybrid NNE algorithm** that merges the NaN-Searching formulation from Auto-GLOSH-NNE with the original Natural Neighbor formulation from Zhu et al. (2016), yielding more robust mpts estimation.
- **Approach 1:** A Cover Tree-based exact pipeline, integrating Cover Trees into both the NNE computation and HDBSCAN's Borůvka MST construction, providing scalability for data with low intrinsic dimensionality regardless of ambient dimension.
- A novel **CPython implementation of the Cover Tree** data structure (based on [cite source paper]), optimized for NNE and HDBSCAN — the first such implementation publicly available.
- **Approach 2:** An HNSW-based approximate pipeline, where HNSW replaces pynndescent inside fast_hdbscan to preserve the parameter-free property while achieving O(n log n) scalability for high intrinsic dimensionality data.
- **Extended experimental evaluation** on 18 standard benchmark datasets (matching prior work) plus 10 additional high-dimensional large-scale datasets that expose the scalability limits of O(n²) pipelines.

---

## Section II — Background

**Rule for this section:** Explain only what the reader needs to understand your method. Subsections on DBSCAN, HDBSCAN*, GLOSH, and NNE should be concise and focused. Spend more space on kd-tree limitations, Cover Trees, and HNSW — these are new to this line of work. Write subsections II-A through II-D from primary sources (Ester 1996, Campello 2015, Zhu 2016), not from Papers 1 or 2, to ensure natural wording and correct citations.

---

**II-A: DBSCAN**
One short paragraph. Introduce DBSCAN (Ester et al., 1996) as a density-based clustering algorithm that groups points by local density reachability. Define core points, border points, and noise points. Note that DBSCAN requires two parameters: ϵ (neighborhood radius) and minPts (minimum points to form a core). State that sensitivity to these parameters motivates the HDBSCAN* extension.

---

**II-B: HDBSCAN***
One focused paragraph with two key equations.

Explain that HDBSCAN* eliminates the need to specify ϵ by computing a full hierarchy of density-based clusters. Define:
- **Core distance** corepts(x): the distance from x to its mpts-th nearest neighbor.
- **Mutual reachability distance** mreach(x, y) = max{corepts(x), corepts(y), d(x,y)}.

State that the MST of the mutual reachability graph forms the basis of the HDBSCAN* hierarchy. Mention that the Borůvka algorithm is used for efficient MST construction, and that nearest neighbor queries in this step are performed using a spatial index (kd-tree or ball tree in the standard library). This sets up your contribution directly. Cite Campello et al. 2013, 2015 and McInnes & Healy 2017.

---

**II-C: GLOSH**
One paragraph with one equation.

Use the corrected formulation from Paper 2:

> Γ(x) = 1 − ϵ_min(C) / ϵ(x)

where C is the first cluster x joins in the hierarchy, and ϵ_min(C) is the smallest radius at which cluster C or any of its descendant subclusters still exists. Note that several widely used library implementations of GLOSH contain errors that affect score accuracy, and that you use the corrected implementation from Makhammadjonov et al. [Paper 2]. Keep this to two sentences — do not re-detail all the errors; those belong to Paper 2.

---

**II-D: Natural Neighbor Algorithm and NNE**
One paragraph with Algorithm box (NaN-Searching as baseline reference).

Explain the Natural Neighbor concept (Zhu et al., 2016): mutual neighborhood relationships determined without any user-defined parameter. Define the Stable Searching State and the Natural Neighbor Eigenvalue λ as the smallest value of r at which every point in the dataset has at least one natural neighbor. Present the NaN-Searching algorithm as Algorithm 0 (a reference baseline, not your contribution) or simply describe it in prose. State that Paper 2 used λ directly as mpts, making the pipeline fully parameter-free. Note that the nearest neighbor queries within this algorithm use a spatial index — this is the first point in the pipeline where your work intervenes.

---

**II-E: kd-Trees and the Curse of Dimensionality**
One full paragraph — original content not present in prior papers.

Explain that kd-trees partition space along coordinate axes and support O(log n) average-case nearest neighbor queries in low dimensions. As ambient dimensionality d increases, the number of nodes visited during a query grows exponentially, eventually approaching O(n) per query — equivalent to a linear scan. State the practical rule of thumb: kd-trees are effective only when n >> 2^d, a condition that fails rapidly beyond approximately 20 dimensions. Explain that this degradation affects both key components of the Auto-GLOSH-NNE pipeline: the NNE computation (which issues nearest neighbor queries at each iteration) and HDBSCAN's Borůvka MST construction (which also relies on a spatial index internally). This establishes why the entire existing pipeline has O(n²) effective complexity on high-dimensional data and motivates both of your proposed approaches.

---

**II-F: Cover Trees**
One full paragraph — original content not in prior papers.

Introduce Cover Trees (Beygelzimer et al., 2006) as a hierarchical metric-space data structure whose nearest neighbor query complexity depends on the intrinsic dimensionality of the data rather than its ambient dimension. Define the expansion constant c as a measure of intrinsic dimensionality. State that Cover Tree nearest neighbor queries run in O(c^12 log n), which provides a meaningful advantage over kd-trees when c is small even if ambient dimension is high. Note that Cover Trees operate over any metric space, making them broadly applicable. Conclude by noting that no CPython implementation existed publicly, necessitating your own — previewing the contribution in Section III-B.

---

**II-G: HNSW**
One full paragraph — original content not in prior papers.

Introduce HNSW — Hierarchical Navigable Small World graphs (Malkov & Yashunin, 2020) — as a state-of-the-art approximate nearest neighbor index. Explain its multi-layer graph structure: upper layers enable long-range navigation for coarse candidate selection, lower layers enable fine-grained local search. State that HNSW supports approximate nearest neighbor queries in O(log n) time with high practical recall, and scales to high-dimensional data regardless of intrinsic dimensionality. Distinguish from Cover Trees: HNSW is approximate (small controlled accuracy trade-off) but remains practical where even Cover Trees degrade due to high intrinsic dimensionality. Note that HNSW also supports efficient k-nearest neighbor graph construction — directly relevant to your fast_hdbscan integration in Section III-C.

---

## Section III — Proposed Methods

*This is your core contribution section. Every subsection describes something you built or decided.*

---

**III-A: Hybrid NNE Algorithm**

Open with a paragraph explaining that you did not use either prior NNE variant directly. You merged the NaN-Searching algorithm from Paper 2 with the original Natural Neighbor formulation from Zhu et al. (2016). Explain concretely what each variant contributed to the merged form and why combining them produces a more robust result. Then present:

> **Algorithm 1 — Hybrid NNE Algorithm** *(your first numbered algorithm box)*

This algorithm takes a dataset X and a nearest-neighbor query oracle (which will be swapped for Cover Tree or HNSW in each approach) and outputs λ. Framing the oracle as a modular input here makes it natural to reference Algorithm 1 from both Approach pipelines without repeating it.

---

**III-B: Approach 1 — Cover Tree Pipeline**

**Motivation paragraph:** Explain your design decision — Cover Trees provide exact nearest neighbor search with complexity governed by intrinsic rather than ambient dimensionality. For datasets that lie on or near a low-dimensional manifold despite high ambient dimension, Cover Trees provide a principled exact alternative that avoids the curse of dimensionality. Reference Section II-F; do not repeat the definition.

**Implementation paragraph:** State that no CPython Cover Tree implementation was publicly available. Describe that you implemented one from scratch based on [cite the source paper], and describe the key optimizations you made for use in both NNE nearest neighbor queries and HDBSCAN Borůvka MST construction. Frame this explicitly as a standalone contribution — it enables everything else in this approach.

**Cover Tree in Borůvka paragraph:** The standard Python HDBSCAN library's Borůvka implementation supports only kd-tree and ball tree as its spatial index. Describe what you modified in the Borůvka algorithm to accept Cover Tree nearest neighbor queries instead. This implementation detail is important for reproducibility.

Then present:

> **Algorithm 2 — Cover Tree Pipeline**
> 1. Build Cover Tree on dataset X.
> 2. Run Algorithm 1 (Hybrid NNE) using Cover Tree oracle for all r-th neighbor queries. Output λ.
> 3. Set mpts = λ.
> 4. Run HDBSCAN* with mpts = λ, using Cover Tree in Borůvka MST construction.
> 5. Compute corrected GLOSH scores (formulation from Section II-C).
> 6. Output outlier scores Γ(x) for all x ∈ X.

**Complexity note:** State that Approach 1 achieves O(n · c^12 log n) overall with exact results, and discuss when this is preferable — specifically when c is small, i.e., data has low intrinsic dimensionality.

---

**III-C: Approach 2 — HNSW Pipeline**

**Motivation paragraph:** Cover Trees degrade when intrinsic dimensionality is also high (c large). For such data, an approximate approach is necessary. HNSW provides sub-linear query time with high recall and is robust to high intrinsic dimensionality — the right tool when exact methods become impractical. Frame the accuracy trade-off explicitly: the small approximation error in GLOSH scores is well justified by the speed gains at scale.

**pynndescent replacement paragraph:** fast_hdbscan uses pynndescent internally to build its knn graph. However pynndescent requires the user to specify the number of neighbors as a parameter — this would break the parameter-free property. You replaced pynndescent with HNSW, using the NNE-derived λ to set k for knn graph construction. This preserves complete parameter-free operation while achieving the speed advantages of fast_hdbscan's graph-based MST construction.

Then present:

> **Algorithm 3 — HNSW Pipeline**
> 1. Build HNSW index on dataset X.
> 2. Run Algorithm 1 (Hybrid NNE) using HNSW oracle for all r-th neighbor queries. Output λ.
> 3. Set mpts = λ.
> 4. Use HNSW to construct a k-nearest neighbor graph G_knn with k = λ.
> 5. Pass G_knn to fast_hdbscan, which builds the MST and HDBSCAN* hierarchy from G_knn.
> 6. Compute corrected GLOSH scores (formulation from Section II-C).
> 7. Output outlier scores Γ(x) for all x ∈ X.

**Complexity note:** Approach 2 achieves O(n log n) overall (approximate). Discuss when this is preferable — data with high intrinsic dimensionality or very large n.

---

**III-D: Complexity Analysis**

Present a summary comparison table:

| Component | Baseline | Approach 1 (Cover Tree) | Approach 2 (HNSW) |
|---|---|---|---|
| NNE computation | O(λn²) | O(λn · c^12 log n) exact | O(λn · log n) approx |
| HDBSCAN* MST | O(n²) | O(n · c^12 log n) exact | O(n log n) approx |
| **Overall** | **O(n²)** | **O(n · c^12 log n) exact** | **O(n log n) approx** |

Follow with a short interpretive paragraph: for low intrinsic dimensionality, Approach 1 gives exact results with strictly better complexity than the baseline. For high intrinsic dimensionality where c is large, Approach 2 provides practical O(n log n) scalability at a controlled accuracy cost. The baseline is dominated by its O(n²) terms, which become the primary bottleneck on the datasets in Group 2 of your experiments.

---

## Section IV — Experimental Analysis

---

**IV-A: Datasets**

Describe two groups clearly:

**Group 1** — The same 18 benchmark datasets used in Papers 1 and 2, enabling direct accuracy and runtime comparison. Present in a table (Dataset name, N, Dimensions, No. of Outliers) following the format of Paper 2's Table II. Note that each dataset is evaluated under four synthetic outlier types: Global, Clumps, Local, Mixed, as defined in Paper 1.

**Group 2** — 10 additional datasets introduced by your work. Present in the same table format. State clearly in the text that these were chosen to stress-test scalability, with substantially higher dimensionality and/or larger N than Group 1. Explain why this matters: the existing literature evaluated only on datasets where the O(n²) bottleneck is not yet apparent; your additions expose the regime where it becomes critical.

---

**IV-B: Experimental Setup**

State hardware specs (CPU, RAM, OS) following Paper 2's reporting style. State Python version and relevant library versions. List the three methods compared:

- **Baseline:** Auto-GLOSH-NNE with corrected GLOSH (Paper 2's method, O(n²) pipeline).
- **Approach 1:** Hybrid NNE + Cover Tree pipeline (Algorithm 2, exact).
- **Approach 2:** Hybrid NNE + HNSW pipeline (Algorithm 3, approximate).

Explicitly state that all three methods use the corrected GLOSH formulation from Paper 2 for a fair accuracy comparison — any accuracy differences reflect only the effect of the spatial index, not GLOSH correctness.

---

**IV-C: Evaluation Metrics**

- **Precision@n (P@n):** Fraction of true outliers among the top-n ranked points by GLOSH score, where n equals the number of ground-truth outliers. Primary accuracy metric, consistent with prior work.
- **Wall-clock runtime (seconds):** Averaged over the four outlier types per dataset. Primary efficiency metric.

---

**IV-D: Accuracy Results**

Present a table in the style of Paper 2's Table III. Rows are datasets; columns are the three methods, each subdivided into G / C / L / M (outlier types). Bold the highest P@n per cell. Include a wins/ties count row at the bottom.

Follow with a concise analysis paragraph covering: where Approach 1 matches or exceeds the baseline (expected for most cases since it is exact); where Approach 2 introduces small accuracy differences; any patterns across outlier types worth noting.

---

**IV-E: Runtime Results**

Present results in two parts:

**Table — Group 1 (18 standard datasets):** Runtime for all three methods. Demonstrate that both your approaches are faster than the baseline even on these smaller datasets.

**Table + Figure — Group 2 (10 high-dimensional datasets):** Runtime for all three methods. This is your primary scalability result. A line plot of runtime versus dimensionality (or versus N) is effective here: show the baseline growing steeply while Cover Tree and HNSW remain practical. The figure should tell the scalability story visually.

---

**IV-F: Discussion**

Three short paragraphs:

**Paragraph 1 — Accuracy.** Summarize P@n findings across both groups. Note that Approach 1 (exact) matches or exceeds the baseline on most datasets. Note any cases where Approach 2 (approximate) shows accuracy differences and assess whether they are practically significant.

**Paragraph 2 — Runtime and Scalability.** Summarize runtime findings. Emphasize Group 2 as the primary evidence for your scalability claim. Discuss where Cover Tree's advantage is most visible (moderate ambient dimension, low intrinsic dimensionality) versus where HNSW dominates (high intrinsic dimensionality, very large N).

**Paragraph 3 — Practical Decision Guide.** Give the reader a concrete rule: use Approach 1 when exact results are required and data has low intrinsic dimensionality; use Approach 2 when data is high-dimensional or very large and approximate scores are acceptable; both are preferable to the baseline across all tested settings.

---

## Section V — Conclusion

Four short paragraphs:

**Paragraph 1 — Restate the Problem.** Existing parameter-free GLOSH-based outlier detection pipelines have O(n²) complexity, limiting practical applicability to small, low-dimensional datasets.

**Paragraph 2 — Summarize Contributions.** Hybrid NNE algorithm; novel CPython Cover Tree implementation; Cover Tree pipeline (Approach 1) for exact scalable detection with low intrinsic dimensionality; HNSW pipeline (Approach 2) for approximate O(n log n) detection at scale; extended experimental evaluation including 10 high-dimensional datasets not present in prior work.

**Paragraph 3 — Summarize Key Findings.** Both pipelines outperform the O(n²) baseline in runtime across all tested datasets; accuracy is maintained or improved; HNSW scales to high-dimensional data where the baseline becomes impractical.

**Paragraph 4 — Future Directions.** Streaming or dynamic datasets where HNSW's incremental update capability could enable online outlier detection; GPU-accelerated HDBSCAN for further speedup; investigation of whether approximate GLOSH scores computed directly on the HNSW graph without explicit MST construction are viable.

---

## References — Minimum Required

| Citation | Role |
|---|---|
| Hawkins 1980 | Outlier definition |
| Ester et al. 1996 | DBSCAN |
| Campello et al. 2013 | HDBSCAN* original |
| Campello et al. 2015 | HDBSCAN* extended with GLOSH |
| McInnes & Healy 2017 | Python HDBSCAN library |
| Ghosh et al. 2024 | Paper 1, Auto-GLOSH |
| Makhammadjonov et al. 2025 | Paper 2, Auto-GLOSH-NNE, corrected GLOSH |
| Zhu et al. 2016 | Natural Neighbor algorithm |
| Beygelzimer et al. 2006 | Cover Trees |
| [Cover Tree impl. source] | Your CPython implementation basis |
| Malkov & Yashunin 2020 | HNSW |
| [fast_hdbscan paper/repo] | fast_hdbscan |
| Schubert 2023 | Discouragement of elbow method |
| Dataset sources | Per dataset |

---

## Figures and Tables Checklist

| Item | Content | Section |
|---|---|---|
| Algorithm 1 | Hybrid NNE algorithm | III-A |
| Algorithm 2 | Cover Tree pipeline | III-B |
| Algorithm 3 | HNSW pipeline | III-C |
| Table 1 | Complexity comparison | III-D |
| Table 2 | All 28 datasets description | IV-A |
| Table 3 | P@n accuracy results — 18 standard datasets | IV-D |
| Table 4 | Runtime results — 18 standard datasets | IV-E |
| Table 5 | Runtime results — 10 high-dimensional datasets | IV-E |
| Figure 1 | Runtime vs. dimensionality / N line plot | IV-E |

---

## Recommended Writing Order

1. **Section II** — Background, written from primary sources only (not Papers 1 or 2).
2. **Section III** — Proposed Methods, your core content; write carefully with full algorithm boxes.
3. **Section IV** — Experiments, fill in once results are finalized.
4. **Section V** — Conclusion, flows naturally from experiments.
5. **Section I** — Introduction, written last so framing is accurate.
6. **Abstract** — Absolutely last.

---

The key changes from the original plan: the O(n²) complexity of prior work is stated factually everywhere without attributing it to any specific implementation choice (no mention of brute force); the narrative frames it as a property of the pipeline's complexity class rather than a design flaw of the authors. The structure and content divisions are otherwise tightened so each subsection has a single clear purpose with no overlap.