# IMPLEMENTATION BRIEF — Parameter-free Outlier Detection (Cowork)

> **Read this whole file before writing any code. Re-read the relevant section before each phase.**
> This brief is authoritative. If something here conflicts with what you remember about
> these libraries, trust this brief and verify against the actual repo source.

---

## 0. WHAT WE ARE BUILDING (scope of THIS session)

Two things, in order:

1. **BASELINE — "Auto-GLOSH-NNE"** (the method from Paper 2, used as the comparison baseline).
2. **PIPELINE 1 — "ASNN + shared KD-tree"** (our exact, low/mid-dimensional method).

**NOT in this session:** Pipeline 2 (HNSW + FISHDBC). Do not implement it. Leave a clearly
marked stub/placeholder only if the harness needs a slot for it; otherwise ignore it.

Everything must be runnable on the **same datasets** so the three methods can be compared
later on identical inputs. Build the harness so adding Pipeline 2 later is a drop-in.

---

## 1. GROUND TRUTH: WHAT EXISTS vs WHAT WE BUILD

There is **no public repository for Paper 2 (Auto-GLOSH-NNE).** Do not waste time searching
for one. The only real repo is **Paper 1's**:

- **Paper 1 repo (USE THIS AS THE STARTING POINT):**
  `https://github.com/NeuralClassifier/ParameterFree-HDBSCAN-Outlier-Detection`
  Key file: `auto_glosh.py`. Paper 1 = "Unsupervised Parameter-free Outlier Detection using
  HDBSCAN* Outlier Profiles", Ghosh/Naldi/Sander/Choo, IEEE BigData 2024.

- **Paper 1 selects minpts via an ELBOW method over GLOSH profiles.**
- **Paper 2 (our baseline) replaces that elbow with the Natural Neighbor Eigenvalue (NNE = λ),
  computed by a NaN-search, used directly as minpts.** Plus Paper 2 documents and fixes GLOSH
  bugs. **WE BUILD Paper 2's variant by modifying Paper 1's code**, not by cloning a Paper-2 repo.

- **Core HDBSCAN* / GLOSH library:** `scikit-learn-contrib/hdbscan` (`pip install hdbscan`).
- **For Pipeline 1's shared-index Borůvka:** `fast_hdbscan`
  (`https://github.com/TutteInstitute/fast_hdbscan`, `pip install fast_hdbscan`).

**The human (project owner) will provide the Paper 2 PDF and a dataset list** (see §2). Do not
invent dataset names, dataset sizes, or Paper 2 implementation details from memory — if a detail
isn't in the provided PDF or this brief, ASK or mark it `# TODO: confirm from Paper 2 PDF`.

---

## 2. INPUTS PROVIDED (all in the workspace)

You have been given exactly these — use them, don't go looking for more:

1. `paper1.pdf` — Auto-GLOSH (Ghosh et al., IEEE BigData 2024). The method we modify.
2. `paper2.pdf` — Auto-GLOSH-NNE. The baseline we reproduce. Its experimental setup is
   already transcribed into §2.1 below, but read the PDF for GLOSH-bug and method details.
3. `final_pipelines.md` — our design doc. **This defines correctness. Follow it exactly.**
   (There is no separate pseudocode file; everything you need is in `final_pipelines.md`.)

### 2.1 CONFIRMED DATASETS (do not invent or substitute — use exactly these 16)

Paper 2 used **only the TEST datasets from Paper 1's repo**, no preprocessing, no external sets.
Pull them from: `NeuralClassifier/ParameterFree-HDBSCAN-Outlier-Detection/tree/main/datasets`.
Each has binary ground-truth outlier labels and an outlier-type category (Global/Clumps/Local/Mixed).

| Dataset          | N    | Dim  | #Outliers | Regime (ours) |
|------------------|------|------|-----------|---------------|
| Spreader         | 1000 | 2    | 20        | low           |
| PIMA             | 231  | 9    | 74        | low           |
| YEAST            | 446  | 9    | 159       | low           |
| STAMPS           | 102  | 10   | 11        | low           |
| BREASTW          | 205  | 10   | 75        | low           |
| VOWELS           | 437  | 13   | 10        | low           |
| WINE             | 39   | 14   | 4         | low           |
| VERTEBRAL        | 72   | 7    | 11        | low           |
| HEPATITIS        | 24   | 20   | 4         | mid           |
| CARDIO           | 550  | 22   | 47        | mid           |
| CARDIOGRAPHY     | 635  | 22   | 126       | mid           |
| WDBC             | 111  | 31   | 3         | mid           |
| LETTER           | 480  | 33   | 32        | mid           |
| WPBC             | 60   | 34   | 16        | mid           |
| 20news           | 3185 | 769  | 7         | high          |
| MVTec-AD zipper  | 118  | 1001 | 29        | high          |

**IMPORTANT NOTE on the high-dim pair:** both high-dim datasets have SMALL N (118 and 3185).
So Pipeline 1 will RUN on them without timing out — the KD-tree is useless at d≈1000 (degrades
to brute force) but brute force over a few hundred points is instant. Expect the high-dim rows
to show an ACCURACY comparison, not a dramatic timing blow-up. Record timings anyway; just don't
be surprised they're fast. (A large-N high-dim timing demo is a Pipeline-2-era concern, not now.)

### 2.2 Paper 2 experimental setup (for reproduction fidelity)
- Env: Python 3.12.3, Ubuntu 24.04, `hdbscan==0.8.40` for the original Auto-GLOSH path.
- Paper 2 compares three variants: **Reproduced Auto-GLOSH** (stock hdbscan GLOSH),
  **Auto-GLOSH-Corrected** (their corrected Rust GLOSH), and **Auto-GLOSH-NNE** (NNE replaces elbow).
- Primary metric: **Precision@n**, n = #ground-truth outliers, reported per outlier-type
  category (Global/Clumps/Local/Mixed) with a per-category "winner count".
- They could NOT fully reproduce Paper 1's reported P@n even with the corrected GLOSH — so do
  NOT treat Paper 1's published numbers as the target; treat Paper 2's Table III as the reference
  behavior, and focus on RELATIVE comparison (our methods vs the baseline on identical inputs).

---

## 3. NON-NEGOTIABLE CORRECTNESS REQUIREMENTS

These are the things that silently produce WRONG results if done naively. The design docs explain
each; here is the checklist form. Every one must be implemented and each must have a test.

### 3.1 ASNN stopping rule = COUNT-STABILIZATION (not strict)
- Stock ASNN stops only when its remote set `RS` empties. On data with global outliers this
  INFLATES λ (the ASNN authors themselves say it degrades to O(n²) "with global outliers").
- **Our task is outlier detection → our data is full of such points → strict rule is unsafe.**
- Implement the loop to ALSO break when `|RS|` stops shrinking between rounds
  (i.e. `if |RS| == prev_RS_size: break`). The leftover `RS` points ARE the outliers.
- See `final_pipelines.md` → Pipeline 1 Step 1 ("STABILIZED ASNN") and the
  "Why we deviate from stock ASNN" note for the exact loop.

### 3.2 GLOSH must be the DESCENDANT-AWARE (corrected) version
- Python `hdbscan`'s default GLOSH UNDERestimates: it uses only the parent cluster's death
  λ, not the max over all descendant subclusters (scikit-learn-contrib/hdbscan issue #628).
- Use the corrected `max_lambda_val` that recurses over all descendant leaves.
- If you call the stock `hdbscan` GLOSH, you MUST verify whether your installed version has the
  fix; if not, implement the corrected version. Document which you used.

### 3.3 Condensation tie-break: cluster-merges BEFORE point-attachments
- On equal-weight MST edges, resolve cluster–cluster merges before point–cluster attachments
  (Paper 2 §III.C). Getting this wrong corrupts λ_max → corrupts GLOSH. Not cosmetic.

### 3.4 Shared-index correctness ORACLE (Pipeline 1)
- After building the shared-index Borůvka MST, assert its total edge weight EQUALS the exact MST
  from `hdbscan`'s `mst_linkage_core_vector(X, core_distances, dist_metric, alpha=1.0)`.
- This proves the shared index didn't break the MST. Run it as a test, NOT inside timed loops.

### 3.5 leaf_size is performance-only
- `leaf_size` changes speed, NEVER results. Don't treat it as a model parameter. Fine to tune
  for wall-clock (~15–20 for Borůvka), but assert results are identical across leaf_size values
  in a test.

### 3.6 POLAR thresholding (required for both methods)
- Both the baseline and Pipeline 1 must end with **POLAR** to turn GLOSH scores into binary
  inlier/outlier labels (knee detection on the sorted scores + linear-regression threshold,
  as in Paper 1's `auto_glosh.py`). Reuse Paper 1's POLAR implementation; don't reinvent it.
- Report BOTH: the threshold-free **Precision@n** on the raw ranking (to match Paper 2's Table III)
  AND **precision/recall/F1** of the POLAR-thresholded labels (our addition). They answer different
  questions: P@n measures ranking quality at the known outlier count; POLAR P/R/F1 measures how
  good the *automatic* threshold is when the count is unknown.

---

## 4. BUILD PLAN (phased — complete and verify each phase before the next)

### PHASE A — Environment & data
- Create a clean Python project (venv or conda). Pin versions in `requirements.txt`.
  Minimum: `numpy scipy scikit-learn hdbscan==0.8.40 fast_hdbscan pandas matplotlib`.
  (Match Paper 2's `hdbscan==0.8.40` for reproduction fidelity on the baseline path.)
- Verify `import hdbscan` and `import fast_hdbscan` both work and print their versions.
- Clone Paper 1's repo and load the **16 confirmed TEST datasets** from its `datasets/` folder
  (see §2.1). Inspect their on-disk format (likely .mat / .csv / .arff — check the repo) and
  confirm each yields features X + binary outlier labels + an outlier-type category.
- Write a single `data_loader.py` that returns, for each dataset, a standard tuple:
  `(X: np.ndarray [n,d], y: np.ndarray [n] of 0/1 where 1=outlier, name, dim, regime, outlier_type)`.
  **Use datasets in their ORIGINAL form — NO preprocessing/scaling** (Paper 2 explicitly used them
  unmodified "to ensure consistency with prior work"). Document this choice.
- Produce `datasets_loaded.md`: a table confirming each of the 16 loaded with the expected
  N / Dim / #outliers from §2.1. If any count mismatches, STOP and flag it.

### PHASE B — Clone & understand Paper 1
- Clone `NeuralClassifier/ParameterFree-HDBSCAN-Outlier-Detection`. Read `auto_glosh.py` fully.
- Get Paper 1's method running unmodified on ONE small dataset end-to-end first. Confirm it
  produces GLOSH scores and a threshold. This is your reference for correct GLOSH/POLAR behavior.
- Write down (in `notes_paper1.md`) exactly where the elbow-based minpts selection lives — that
  is the ONLY part Paper 2 replaces.

### PHASE C — Build the BASELINE (Auto-GLOSH-NNE)
- Implement a NaN-search that returns λ (the NNE) using the **count-stabilization stop** (§3.1).
  This is the canonical NaNS (Cheng et al. Algorithm 1 style): iterate r, track reverse-neighbor
  counts, break when the zero-reverse-neighbor count stabilizes. This is the BASELINE's λ.
  (Baseline uses plain NaNS, NOT ASNN — ASNN is Pipeline 1's accelerator. Keep them separate.)
- Plug that λ in as minpts, replacing Paper 1's elbow. Keep Paper 1's GLOSH + POLAR threshold
  but ensure GLOSH is the corrected descendant-aware version (§3.2) and tie-break is correct (§3.3).
- This module is `baseline_auto_glosh_nne.py`, exposing:
  `run_baseline(X) -> dict(glosh_scores, labels, lambda_used, minpts, timing_breakdown)`.
- Validate: on a small dataset, confirm it runs, λ is a sane small integer, scores look reasonable.

### PHASE D — Build PIPELINE 1 (ASNN + shared KD-tree)
- Follow `final_pipelines.md` PART 2 exactly. Two implementation paths — **do Path A first, then C**:
  - **Path A (works today, no fork):** build ONE `sklearn.neighbors.KDTree`. Compute λ via
    **STABILIZED ASNN** (§3.1) using that tree. Compute core distances from the SAME tree.
    Run Borůvka via `hdbscan`'s `KDTreeBoruvkaAlgorithm(tree, min_samples=λ, leaf_size=leaf_size//3)`
    and `.spanning_tree()`. (Partial sharing: it reuses the tree for kNN but builds a 2nd internal
    tree + recomputes core distances — that's expected for Path A.)
  - **Path C (the headline, do after A passes):** build on `fast_hdbscan`'s numba KD-tree +
    disjoint-set + Borůvka so ONE index is literally reused across ASNN, core distances, and
    Borůvka, with your external core distances fed in (no internal recompute). Multicore.
- Same hierarchy → corrected GLOSH (§3.2) → tie-break (§3.3) → POLAR.
- Module `pipeline1_shared_index.py`, exposing:
  `run_pipeline1(X, leaf_size=20, path='A'|'C') -> dict(glosh_scores, labels, lambda_used, minpts,
   timing_breakdown, mst_weight)`.
- **RUN THE ORACLE (§3.4)** as a pytest test. Pipeline 1's MST weight must equal the exact MST.
- **Sanity cross-check:** on the SAME dataset, Pipeline 1 and the Baseline should produce
  effectively identical GLOSH scores (both are exact; they differ only in HOW they compute the
  same MST/λ, not in the result). Any large divergence = a bug. Add this as a test with a
  tolerance, and investigate divergences rather than hiding them.

### PHASE E — Benchmark harness (over ALL datasets)
- `run_all.py`: for every one of the 16 datasets, run BOTH methods (baseline + pipeline1,
  Path A and Path C). Record per method per dataset:
  - **timing** (total + per-stage: λ/NaN-search, core dist, MST, GLOSH),
  - **PRIMARY accuracy metric = Precision@n** (n = #ground-truth outliers in that dataset),
    computed on the raw GLOSH ranking. This is Paper 2's headline metric — match it exactly.
  - **Secondary accuracy:** ROC-AUC and Average Precision on the GLOSH scores.
  - **POLAR labels (our addition):** also run POLAR on the GLOSH scores to get binary
    inlier/outlier labels, and score those against ground truth with **precision, recall, F1**.
    So every row has BOTH the threshold-free P@n (matches Paper 2) AND POLAR's thresholded
    precision/recall/F1 (our extra deliverable).
  - λ used, minpts, n, d, regime, **outlier_type** (Global/Clumps/Local/Mixed).
- **Group results by outlier_type** and compute a "winner count" per category the way Paper 2
  does (highest P@n per dataset-category wins) — so the output is directly comparable to their
  Table III, now with our two methods added as columns.
- **Run Pipeline 1 on the HIGH-dim datasets too** (20news, MVTec-AD zipper). They have small N
  so they won't time out; the point is the accuracy comparison. Label rows clearly.
- Output: a tidy `results.csv` (one row per method×dataset, all metrics as columns) + plots
  (wall-clock vs n; P@n bars per dataset; per-outlier-type winner-count summary). Build a
  leaderboard grouped by regime AND by outlier type.
- Build the harness with a clean `METHODS` registry dict so Pipeline 2 slots in later by adding
  one entry. Do NOT hardcode a two-method assumption.

---

## 5. TESTING (write tests as you go, not at the end)

Use `pytest`. Minimum tests:
- `test_asnn_stabilization`: on a dataset with injected far-away outliers, STRICT ASNN inflates
  λ while STABILIZED ASNN keeps λ small. Demonstrate the difference numerically. (Implement BOTH
  stops so you can show the contrast — this table goes in the paper.)
- `test_lambda_agreement`: stabilized ASNN λ == canonical NaNS λ on clean data (they should match,
  per the ASNN paper's Fig 3: equal on 13/15 datasets — small diffs allowed, document them).
- `test_oracle_mst`: §3.4 — shared-index MST weight == exact MST weight.
- `test_leaf_size_invariance`: §3.5 — results identical across leaf_size ∈ {10, 20, 40}.
- `test_baseline_vs_pipeline1`: same scores within tolerance on ≥2 datasets.
- `test_glosh_corrected`: corrected GLOSH ≥ stock GLOSH on known under-estimation cases.

---

## 6. DELIVERABLES (what this session should produce)

```
project/
  requirements.txt
  data_loader.py             # loads the 16 confirmed datasets from Paper 1's repo, unmodified
  datasets_loaded.md         # confirmation table: each dataset's N/Dim/#outliers matches §2.1
  notes_paper1.md            # where the elbow lives, what Paper 2 changes
  nan_search.py              # canonical NaNS with count-stabilization (baseline's λ)
  asnn.py                    # ASNN: BOTH strict + stabilized stops (pipeline 1's λ + the contrast test)
  glosh_corrected.py         # descendant-aware GLOSH + correct tie-break (or documented use of fixed lib)
  polar.py                   # POLAR threshold -> binary inlier/outlier labels
  baseline_auto_glosh_nne.py # Phase C
  pipeline1_shared_index.py  # Phase D (Path A + Path C)
  run_all.py                 # Phase E harness with METHODS registry; P@n + ROC/AP + POLAR P/R/F1
  results.csv
  plots/                     # timing + P@n + winner-count figures
  tests/                     # all of §5
  README.md                  # how to reproduce, which library versions, known caveats
```

---

## 7. RULES OF ENGAGEMENT FOR YOU (Cowork)

- **Read real source code, not memory.** Before calling any `hdbscan` / `fast_hdbscan` internal
  (e.g. `KDTreeBoruvkaAlgorithm`, `mst_linkage_core_vector`, `condense_tree`), open the installed
  package source and confirm the signature and return type. APIs drift; verify.
- **Get ONE dataset working end-to-end before scaling to all.** No big-bang runs.
- **When something is ambiguous or not specified in the provided PDF/docs, STOP and ask the human**
  rather than guessing. Mark guesses as `# TODO: confirm`.
- **Keep the baseline and Pipeline 1 as separate, independently runnable modules.** They share the
  GLOSH/threshold code but must not get tangled.
- **Preserve every divergence as a signal.** If baseline and Pipeline 1 disagree, or the oracle
  fails, that's a bug to surface — never silently paper over it.
- **Determinism:** set random seeds; record library versions in the README so results reproduce.
- Commit your work in logical chunks with clear messages if git is available.
