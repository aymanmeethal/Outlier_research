# Outline: Parameter-Free High-Dimensional Outlier Detection
## Research Explanation Document Structure (Professor Briefing)

This document maps out the structure, sections, and topics for our comprehensive research explanation. Each section will be expanded with detailed analysis, formulas, and technical commentary in subsequent writing sessions.

---

## Document Roadmap & Structure

### Title Page / Document Header
* Proposed Title: *Parameter-Free High-Dimensional Outlier Detection: Bridging Shared-Index Space Partitioning and Approximate Graphs with NNE-HDBSCAN/GLOSH*
* Document Purpose & Target Audience Description

### Section 1: Executive Summary & Context
* **High-Level Overview**: Core thesis of the research.
* **The Research Journey Graph**: Timeline flowchart (Paper 1 $\rightarrow$ Paper 2 $\rightarrow$ Our proposed improvements).
* **Key Contributions**: Summary of the three proposed architectures.

### Section 2: Theoretical Background & Base Papers
* **2.1. Foundational Paper 1: Unsupervised Parameter-Free Outlier Detection**
  * Concept of Natural Neighbors (NaN).
  * Automated calculation of neighborhood size ($\lambda$).
  * HDBSCAN clustering and GLOSH outlier scoring.
* **2.2. Foundational Paper 2: AutoGlosh NNE (Natural Neighbor Eigenvalue)**
  * Natural Neighbor Eigenvalue (NNE) plateau-start detection.
  * Corrected GLOSH algorithm (descendant-aware density scaling).
  * Inefficiencies left unresolved (no index sharing, dimensionality limitations).

### Section 3: Inefficiencies & The Curse of Dimensionality
* **The Index Redundancy Bottleneck**: Multiple metric tree builds in standard implementations.
* **The Curse of Dimensionality**: Breakdown of spatial partitioning (KD-Trees) in dimensions $d > 20$.
* **Outlier Instability**: Instability of strict Natural Neighbor search stopping conditions under heavy contamination.

### Section 4: Proposed Architectures (The Three Approaches)
* **4.1. Shared KD-Tree Pipeline**
  * Design: Single-index sharing pattern.
  * Scope: Low-to-mid dimensions ($d \le 20$).
* **4.2. Shared Cover Tree Pipeline**
  * Design: Intrinsic dimensionality pruning via dual-tree Borůvka MST.
  * Scope: High-dimensional, low-intrinsic-rank datasets.
* **4.3. HNSW-Fast_HDBSCAN Pipeline**
  * Design: Graph-based approximate nearest neighbors & sparse mutual-reachability graphs.
  * Scope: Very high dimensions and large-scale datasets.

### Section 5: Implementation Details & Codebase Layout
* **Software Stack**: Python, Cython, C++ compilation, OpenMP.
* **Algorithm-to-File Mapping**: Clickable file links for baseline, KD-Tree, Cover Tree, and HNSW code files.
* **Optimization Techniques**: C++ child sorting (`std::sort`), pre-allocated workspaces, and multi-core parallelization.

### Section 6: Experimental Setup & Datasets
* **Synthetic Datasets**:
  * Low-rank high-ambient dimensions (`lowrank_*`).
  * Well-separated clusters (`sep_*`).
* **Real-World Benchmark Datasets**:
  * Description of attributes, dimensions, and outlier ratios for: `campaign`, `cardio`, `fraud`, `musk`, `optdigits`, `Stamps`, `annthyroid`.
* **Evaluation Metrics**:
  * NNE Time vs. HDBSCAN Time vs. Total Time.
  * Precision@N (P@N) scoring.
  * Spanning tree correctness check (The exact MST weight oracle).

### Section 7: Empirical Results & Comparative Analysis
* **Performance Tables**: Execution times and precision scores.
* **Key Observations**:
  * Performance of Cover Trees vs. KD-Trees on low-rank high-dimensional datasets.
  * Stability of Precision@N under severe outlier contamination.
  * Edge cases and failure modes of each method.

### Section 8: Current Status & Remaining Work
* **Milestones Completed**: Implementation of pipelines, correctness checks, and benchmark runner scripts.
* **Open Tasks**:
  * Creating or finding specific datasets to isolate and highlight the advantages of each of our 3 approaches.
  * Cython optimization and compiler flag tuning.
  * Final drafting of mathematical proofs.

### Section 9: Conclusion & Next Steps
* Brief summary of findings.
* Long-term roadmap.
