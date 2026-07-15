# Parameter-Free High-Dimensional Outlier Detection: Bridging Shared-Index Space Partitioning and Approximate Graphs with NNE-HDBSCAN/GLOSH

---

## Section 1: Executive Summary & Context

### 1.1 Core Objective
* **Focus**: Addressing the **curse of dimensionality** and **computational runtime inefficiencies** in parameter-free unsupervised outlier detection.
* **Base Framework**: Density-based clustering (HDBSCAN\*) coupled with hierarchical outlier scoring (Global-Local Outlier Score from Hierarchies, or GLOSH).
* **Core Method**: **AutoGLOSH**—a system designed to automatically estimate appropriate neighborhood parameters from the dataset, eliminating the need for manual hyperparameter tuning.

### 1.2 Literature Context & Lineage

Our research builds directly upon a lineage of two key papers:

```mermaid
graph TD
    P1["Paper 1: Foundational AutoGLOSH Framework<br>(Ghosh et al., Univ. of Alberta / UFSCar)"]
    -->|Resolved bugs, corrected GLOSH & introduced NNE| P2["Paper 2: AutoGLOSH NNE Improvement<br>(Makhammadjonov et al., Sejong Univ. / NUU)"]
    P2 -->|Addresses curse of dimensionality & index redundancy| OUR["Our Research: Shared-Index & Graph Architectures<br>(Shared KD-Tree, Shared Cover Tree, HNSW-Fast_HDBSCAN)"]
```

#### Foundational Paper 1: The AutoGLOSH Concept
* **Title**: *Unsupervised Parameter-free Outlier Detection using HDBSCAN\* Outlier Profiles*
* **Authors**:
  * **Kushankur Ghosh** (Department of Computing Science, University of Alberta, Edmonton, Canada – kushanku@ualberta.ca)
  * **Murilo Coelho Naldi** (Department of Computing Science, Federal University of São Carlos, São Paulo, Brazil – naldi@ufscar.br)
  * **Jörg Sander** (Department of Computing Science, University of Alberta, Edmonton, Canada – jsander@ualberta.ca)
  * **Euijin Choo** (Department of Computing Science, University of Alberta, Edmonton, Canada – euijin@ualberta.ca)
* **Contribution**: Proposed the initial unsupervised, parameter-free outlier detection method using HDBSCAN\* outlier profiles to capture global and local outlier characteristics without requiring user-specified threshold tuning.

#### Foundational Paper 2: Revisit & Optimization (AutoGLOSH NNE)
* **Title**: *Revisiting Global Local Outlier Scores based on Hierarchies for Clarity and Parameter-free Use*
* **Authors**:
  * **Shukurillo Makhammadjonov** (Department of Big Data and Artificial Intelligence, MBA, Sejong University, Seoul, South Korea – m.shukurillo2002@gmail.com)
  * **Kayumov Abduaziz** (Department of Computer and Information Security, Sejong University, Seoul, South Korea & Department of Computer Science, New Uzbekistan University, Tashkent, Uzbekistan – kayumovabduaziz@gmail.com)
  * **Karimov Azamatjon** (Department of Computer and Information Security, Sejong University, Seoul, South Korea – a_karimov2001@mail.ru)
  * **Ji Sun Shin** (Department of Computer and Information Security, Sejong University, Seoul, South Korea – jsshin@sejong.ac.kr)
* **Contribution**: Solved critical execution bugs and structural flaws in the original implementation, replaced the unstable "elbow method" of parameter selection with the **Natural Neighbor Eigenvalue (NNE)** algorithm, and introduced **Corrected GLOSH** (using descendant-aware density scaling).

---

### 1.3 Scope of Our Research
* **The Problem**: While Paper 2 solved critical algorithmic bugs, both papers suffer from:
  1. **Redundant Tree Indexing**: Re-building separate spatial partitioning trees for NNE search and clustering.
  2. **Dimensionality Collapse**: KD-trees collapse to brute-force $O(n^2)$ complexity as coordinate dimensions exceed $d \approx 20$.
* **Our Goal**: Scale the AutoGLOSH NNE paradigm to high-dimensional and massive datasets by:
  1. Unifying the indexing space (**Shared KD-Tree** in low-to-mid dimensions).
  2. Indexing by intrinsic dimensionality rather than coordinate complexity (**Shared Cover Tree**).
  3. Scaling to high dimensions and huge datasets via approximate nearest neighbor graphs (**HNSW-Fast_HDBSCAN**).
