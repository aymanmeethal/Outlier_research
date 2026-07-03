# Datasets Loaded — Phase A Verification (FINAL)

> **Status:** All 15 datasets verified and wired. `data_loader.py` complete. Ready for Phase B.

---

## Final Dataset Selection — 15 Datasets (5 low + 5 mid + 5 high)

Datasets restructured from the original brief (which listed 16 and included synthetic variants).
Changes from prior version:
- Dropped: WINE (only 4 outliers, statistically weak), VERTEBRAL (unreliable per literature), WDBC (3 outliers)
- Dropped: all 9 synthetic dataset entries (Anisotropic/Banana/Circular — not in benchmark scope)
- Added: AgNews, Amazon, Yelp — ADBench NLP BERT-embedding datasets (768-dim, N=10,000 each)

---

## Verified Dataset Table — TRUE FEATURE DIMS

`dim` = true feature count after dropping `Unnamed: 0` row-index column from Paper 1 CSVs.  
`N` and `#Out` verified against actual files.

### Low-dim datasets (d ≤ 15) — source: Paper 1 repo CSVs

| Dataset   |   N | Dim | #Out | Ratio | Outlier Type |
|-----------|----:|----:|-----:|------:|--------------|
| STAMPS    | 102 |   9 |   11 |  10.8% | Mixed       |
| PIMA      | 231 |   8 |   74 |  32.0% | Mixed       |
| YEAST     | 446 |   8 |  159 |  35.7% | Mixed       |
| BREASTW   | 205 |   9 |   75 |  36.6% | Mixed       |
| VOWELS    | 437 |  12 |   10 |   2.3% | Mixed       |

### Mid-dim datasets (15 < d ≤ 35) — source: Paper 1 repo CSVs

| Dataset      |   N | Dim | #Out | Ratio | Outlier Type |
|--------------|----:|----:|-----:|------:|--------------|
| HEPATITIS    |  24 |  19 |    4 |  16.7% | Mixed       |
| CARDIO       | 550 |  21 |   47 |   8.5% | Mixed       |
| CARDIOGRAPHY | 635 |  21 |  126 |  19.8% | Mixed       |
| LETTER       | 480 |  32 |   32 |   6.7% | Mixed       |
| WPBC         |  60 |  33 |   16 |  26.7% | Mixed       |

### High-dim datasets (d > 35) — mixed sources

| Dataset         |     N |  Dim | #Out | Ratio | Source             | Outlier Type |
|-----------------|------:|-----:|-----:|------:|--------------------|--------------|
| 20news          |   185 |  768 |    7 |   3.8% | Paper 1 repo CSV   | Mixed       |
| MVTec-AD_zipper |   118 | 1000 |   29 |  24.6% | Paper 1 repo CSV   | Mixed       |
| AgNews          | 10000 |  768 |  500 |   5.0% | ADBench .npz       | Mixed       |
| Amazon          | 10000 |  768 |  500 |   5.0% | ADBench .npz       | Mixed       |
| Yelp            | 10000 |  768 |  500 |   5.0% | ADBench .npz       | Mixed       |

> Brief's dim values were all `true_dim + 1` (counted the row-index artifact column).  
> Brief's N=3185 for 20news is a typo; corrected to N=185 (confirmed in Paper 2 Table II and file).

---

## ADBench .npz File Verification

Files: `agnews_0.npz`, `amazon.npz`, `yelp.npz` — placed in workspace root alongside `data_loader.py`.

| File          | X.shape      | X.dtype | y.shape  | y.dtype | #Anomalies | Ratio  | NaN/Inf | Status |
|---------------|-------------|---------|----------|---------|------------|--------|---------|--------|
| agnews_0.npz  | (10000, 768) | float32 | (10000,) | int64   | 500        | 5.00%  | None    | ✓ PASS |
| amazon.npz    | (10000, 768) | float32 | (10000,) | int64   | 500        | 5.00%  | None    | ✓ PASS |
| yelp.npz      | (10000, 768) | float32 | (10000,) | int64   | 500        | 5.00%  | None    | ✓ PASS |

**agnews_0 suffix clarification:** `_0` is ADBench's naming convention (dataset index), not a sub-variant.
The file contains the full AgNews set (10,000 × 768), confirmed by inspecting y-values (only {0,1}) and count.

**No index-column artifact:** `.npz` files are loaded via `np.load()['X']` / `['y']` — no pandas,
no `Unnamed: 0` column possible.

**Keys in each file:** `['X', 'y']` only.

---

## Embedding Scale Notes

No preprocessing is applied to any dataset. Relevant observations:

| Source        | Datasets             | Row-norm mean | Row-norm std | Value range   |
|---------------|----------------------|---------------|--------------|---------------|
| ADBench .npz  | AgNews, Amazon, Yelp | ~17–18        | 1.3–2.0      | [-1.0, 1.0]   |
| Paper 1 CSV   | 20news               | ~90.7         | ~1015.9      | varies widely |

The ADBench embeddings are clipped to [-1.0, 1.0] and have consistent norms (likely from a fixed
normalisation step during ADBench preprocessing). The 20news embeddings from Paper 1's repo have
extremely wide norm variation (max ~13,871) — consistent with raw BERT CLS-token outputs without
post-processing. This scale mismatch is expected given different provenance; no correction is applied
per Paper 2's no-preprocessing policy.

---

## Artifact Finding — `Unnamed: 0` Row-Index Column

**What it is:** Paper 1's CSVs were written with `pd.DataFrame.to_csv()` defaults, which writes the
pandas row index as column `Unnamed: 0`. Values are exactly `0, 1, …, N−1` — confirmed for PIMA,
WINE, CARDIO.

**What Paper 1's code does:** loads with `pd.read_csv(path)` then `data.iloc[:, :-1]`, retaining
the row-index as a feature. Paper 2 reproduced the same loading convention, so its published Table III
scores are based on these corrupted feature matrices.

**Impact:** index std on PIMA is ~67; true feature mean std is ~0.15. The index is **~435× larger**
in scale and dominates all pairwise Euclidean distances. HDBSCAN*'s neighbourhood structure
degenerates to "adjacent rows in file" rather than "nearby points in feature space."

**Measured P@n on PIMA** (HDBSCAN* GLOSH, corrected vs artifact):

| mpts | WITH row-index (Paper 1/2 style) | WITHOUT row-index (correct) | Δ P@n |
|-----:|---------------------------------:|----------------------------:|------:|
|    2 |                           0.3514 |                      0.5405 | +0.19 |
|    3 |                           0.3784 |                      0.5541 | +0.18 |
|    5 |                           0.4054 |                      0.5405 | +0.13 |
|   10 |                           0.3784 |                      0.5270 | +0.15 |
|   20 |                           0.4595 |                      0.5135 | +0.05 |

**How we handle it:**
- `include_index_artifact=False` (default): loads with `index_col=0`, drops row-index. All primary experiments use this.
- `include_index_artifact=True`: replicates Paper 1's loading. Used only in `baseline_reproduction_check.md` to confirm our baseline code matches Paper 2's Table III before we switch to correct loading.
- Paper 2's Table III is cited as-is with a footnote noting the artifact. No "Paper 2 numbers" column is recomputed.

---

## Subsampling for High-Dim Timing Sweep

The three ADBench datasets (N=10,000 each) are used at full size for accuracy comparisons. For the
Pipeline 1 wall-clock scaling sweep (measuring how runtime grows with N at fixed d=768), they are
subsampled via `data_loader.subsample(record, n, seed=42)`.

`subsample()` behaviour:
- Stratified: preserves the original anomaly ratio (5.0% for all three ADBench sets → exactly 50 anomalies per 1000 points)
- Reproducible: seeded RNG, result sorted by original index
- Returns the original record unchanged if `n >= len(record.y)`
- Intended sweep sizes: [250, 500, 1000, 2000, 5000, 10000]

Verified: `subsample(AgNews, n=1000, seed=42)` → N=1000, #out=50, ratio=5.0% ✓

---

## Files

| File                  | Notes |
|-----------------------|-------|
| `data_loader.py`      | Final loader: 15 datasets, `load_all()` / `load_one()` / `subsample()` API. `include_index_artifact=False` default. |
| `paper1_repo/`        | Paper 1 repo clone. CSVs under `datasets/real/`. |
| `agnews_0.npz`        | ADBench AgNews BERT embeddings. (10000, 768), 500 anomalies. |
| `amazon.npz`          | ADBench Amazon BERT embeddings. (10000, 768), 500 anomalies. |
| `yelp.npz`            | ADBench Yelp BERT embeddings. (10000, 768), 500 anomalies. |

---

## Known Caveats

### High-dim regime: embedding scale mismatch

The five high-dim datasets do not share a common embedding scale:

| Dataset         |  N   | Row-norm mean | Row-norm std | Preprocessing  |
|-----------------|-----:|---------------|--------------|----------------|
| AgNews          | 10000| ~17–18        | ~2.0         | Clipped [-1,1] |
| Amazon          | 10000| ~17–18        | ~1.3         | Clipped [-1,1] |
| Yelp            | 10000| ~17–18        | ~1.3         | Clipped [-1,1] |
| 20news          |  185 | ~90.7         | ~1015.9      | Raw BERT       |
| MVTec-AD_zipper |  118 | (ViT, unknown)| —            | Unknown        |

**What this means for each experiment type:**

1. **No-preprocessing policy (primary runs):** All datasets run as-is throughout. This matches
   Paper 2 §VI.B exactly and is the correct setting for reporting. No action needed.

2. **High-dim scaling sweep (subsample timing):** Uses *only* AgNews / Amazon / Yelp, which
   are mutually consistent in scale and preprocessing. The scaling curve (wall-clock vs N at
   fixed d=768) is therefore unaffected by the 20news/MVTec scale mismatch.

3. **Cross-dataset accuracy comparisons within the high-dim regime:** Should be read with the
   caveat that 20news is raw-scale (norm std ~1016) while the ADBench three are normalized
   (norm std ~1.3–2.0). Observed differences in P@n between these groups may partly reflect
   normalization, not just method behavior or dimensionality.

**Planned robustness check (not now — flag for later):** Re-run the high-dim datasets with
per-feature standardization (zero mean, unit variance) and confirm that the main conclusions
do not hinge on scale. This is a sensitivity check, not a primary result. File it under
Phase E or post-submission.

