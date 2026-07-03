# Notes on Paper 1's Auto-GLOSH Implementation

> Phase B audit. Corrected loader used throughout (include_index_artifact=False).
> PIMA: N=231, dim=8, #outliers=74.

---

## File map

```
paper1_repo/
├── auto_glosh.py          ← main algorithm (35 lines). Entry point: auto_glosh(profiles, data)
├── polar.py               ← threshold selector. Entry point: polar(glosh_scores, data)
├── utils.py               ← line_through_points(), find_max_index()
├── find_elbow/
│   └── elbow.py           ← ElbowMptsFinder class (max-distance-from-chord elbow)
├── find_knee/
│   └── knee.py            ← KneeThersholdFinder class (same geometry, used by POLAR)
└── datasets/
    ├── real/
    └── synthetic/
```

---

## auto_glosh.py — full annotated walkthrough

`auto_glosh(profiles, data)` receives:
- `profiles`: DataFrame shape (N, 100). Column i-1 contains GLOSH scores for all N points
  at mpts=i. Built by the driver loop (not in this file) by calling hdbscan.HDBSCAN for
  each mpts 1..100 and collecting `outlier_scores_`.
- `data`: DataFrame with feature columns + a `labels` column at the end.

### Step 1 — inter-profile dissimilarity (lines 16–19)

```python
similarity = []
for mpts in range(1, 101):
    similarity.append(1 - abs(stats.pearsonr(profiles.iloc[:, mpts-1], profiles.iloc[:, mpts])[0]))
similarity = np.array(similarity[:-2] if len(profiles) < 100 else similarity)
```

For each consecutive mpts pair (1,2), (2,3), …, (99,100), compute:

    similarity[i] = 1 − |ρ(glosh_profile[i], glosh_profile[i+1])|

High similarity → the profiles are dissimilar (ρ near 0).
Low similarity  → the profiles are nearly identical (ρ near ±1), meaning scores have stabilised.

Trimming: if N < 100 (e.g. HEPATITIS N=24), last two entries are dropped to avoid artifacts
where very-large mpts exceeds cluster size and scores collapse trivially.

On PIMA: similarity array length = 49 (capped at MAX_MPTS=50 in our run; production uses 100).
First values: [0.5998, 0.0287, 0.0096, 0.0050, 0.0040, …] — the big jump at mpts=1→2 is
typical: the very first neighbourhood is highly unstable.

### Step 2 — find the "arg" anchor (line 20)

```python
arg = find_max_index(similarity)
```

`find_max_index` (utils.py lines 10–22) is NOT a simple argmax. It walks the array and
updates `max_index` whenever `value > supreme_max / 2`. Effect: it finds the LAST index
whose similarity value is at least half the global maximum. On PIMA: arg=0 (mpts=1 pair
dominates at 0.5998; nothing else exceeds 0.2999).

Purpose: skip the initial high-instability region before searching for the elbow.

### Step 3 — ElbowMptsFinder on the tail (lines 23–25)  ← THE REPLACEMENT TARGET

```python
elbowf = ElbowMptsFinder(range(len(similarity[arg:])), similarity[arg:])
elbow_idx, _ = elbowf.find_elbow()
mpts_star = int(elbow_idx[0]) + arg + 1
```

`ElbowMptsFinder.find_elbow()` (elbow.py):
1. `_clean_data()` strips leading duplicate similarity values and trailing duplicates.
2. Draws a chord from (x_first, sim_first) to (x_last, sim_last).
3. For each point, computes `|cross(line_vector, (start - point))|` — the orthogonal
   distance from the point to the chord (standard Kneedle geometry).
4. Returns the point with maximum distance = the elbow.

Index arithmetic: `mpts_star = elbow_index_in_tail + arg + 1`
- `+arg`: offset back to full-array index
- `+1`: mpts is 1-indexed; similarity[0] corresponds to the mpts=1→2 transition

On PIMA: elbow_idx=2 (within tail), arg=0 → **mpts* = 3**.

### Step 4 — final HDBSCAN with mpts* (lines 28–34)

```python
clusterer = hdbscan.HDBSCAN(
    algorithm='generic', alpha=1.0, approx_min_span_tree=False,
    gen_min_span_tree=True, metric='euclidean',
    min_cluster_size=mpts_star + 2, min_samples=mpts_star + 2
)
clusterer.fit(data.iloc[:, :-1])
glosh_scores = np.nan_to_num(clusterer.outlier_scores_, nan=0)
```

Note: `data.iloc[:, :-1]` — when `data` has the row-index artifact column, it is included
as a feature here. With corrected loading it is correctly excluded.

`min_cluster_size = min_samples = mpts_star + 2`. The +2 offset is unexplained in the paper;
likely ensures the minimum cluster size is always strictly larger than mpts*.

`np.nan_to_num(..., nan=0)`: GLOSH assigns NaN to points in clusters with no valid
density estimate. These are zeroed out, ranking them as inliers by default. This is the
**known GLOSH bug** (hdbscan issue #628): the library uses the parent cluster's death λ
instead of the max over all descendant leaves. The baseline will correct this.

---

## PIMA end-to-end results (corrected loader, mpts capped at 50)

```
N=231, dim=8, #outliers=74

Step 1: similarity[0] = 0.5998  (largest; rest < 0.03)
Step 2: arg = 0
Step 3: elbow_idx = 2 in tail  →  mpts* = 3
Step 4: HDBSCAN min_cluster_size=5, min_samples=5

GLOSH scores:  min=0.0000  max=0.7616  mean=0.3746  nonzero=225/231

Precision@74  = 0.5541  (41 true outliers in top 74 by GLOSH rank)

POLAR knee_threshold          = 0.2245
POLAR adjusted_knee_threshold = 0.6451
POLAR binary predictions:      20 outliers (TP=11, FP=9, FN=63)
  Precision=0.550  Recall=0.149
```

POLAR is conservative: its adjusted threshold (0.645) is high, retaining only the
most extreme 20 points. Recall suffers because many real outliers fall below it.
P@n (ranking-based) is the more informative metric for our benchmark.

---

## polar.py — bugs found

polar.py cannot be called as-is. It has two bugs:

| # | Line | Bug | Fix |
|---|------|-----|-----|
| 1 | 24 | `kneeThres.find_intersection_point()` (missing 's') | → `find_intersection_points()` |
| 2 | — | Missing `from utils import line_through_points` | → add import |

Additionally, the `intersection()` function from the `intersect` package returns a 4-tuple
`(x, y, i, j)`, not `(x, y)`. Paper 1's line:

```python
x_intersects, _ = intersection(...)   # crashes: too many values to unpack
```

must be written as:

```python
result = intersection(...)
x_intersects = result[0]
```

These bugs mean polar.py cannot be imported or called without patching. In our baseline
we will inline the POLAR logic with these fixes applied.

---

## Replacement target for the NNE baseline

**Everything in `auto_glosh()` from lines 14–25 is replaced.** Specifically:

```
REMOVE:
  similarity computation (Step 1)
  find_max_index / arg anchor (Step 2)
  ElbowMptsFinder call (Step 3)
  mpts_star = int(elbow_idx[0]) + arg + 1

REPLACE WITH:
  NaN-search (ASNN) on X to obtain λ (the natural neighbor eigenvalue)
  mpts_star = round(λ)   [or nearest int, per Paper 2 §IV.B]
```

**Everything else is kept unchanged:**
- HDBSCAN call (Step 4, lines 28–33) — same params (mpts rule TBC from Paper 2 §IV.B)
- POLAR threshold (polar.py) — same logic, with the three bugs fixed inline

**CORRECTED GLOSH replaces stock GLOSH in both baseline AND Pipeline 1.**
`np.nan_to_num(clusterer.outlier_scores_, nan=0)` is replaced by the
descendant-aware λ_max recursion (COWORK_BRIEF §3.2/§3.6). This is NOT
Pipeline-1-only. The baseline IS Auto-GLOSH-NNE = NNE-replaces-elbow +
corrected GLOSH. The only differences between baseline and Pipeline 1 are:
  - λ computation: plain NaNS (baseline) vs stabilized ASNN (Pipeline 1)
  - architecture: no shared index (baseline) vs shared KD-tree (Pipeline 1)

---

## What the baseline does NOT change (compared to Paper 1)

- HDBSCAN library version: `hdbscan==0.8.40`, same `algorithm='generic'` params
- GLOSH extraction: stock `clusterer.outlier_scores_` is REPLACED by corrected
  descendant-aware λ_max in BOTH baseline and Pipeline 1 (BRIEF §3.2/§3.6).
- `min_cluster_size = min_samples = mpts_star + 2` offset retained
- POLAR thresholding: retained, bugs fixed inline
- No preprocessing: artifact=False for correct features; no scaling

---

## Notes on the driver loop (not in Paper 1 repo)

`auto_glosh(profiles, data)` assumes profiles are pre-built. Paper 1's repo doesn't
include the driver script that builds them. For the baseline we must build the profiles
ourselves: run HDBSCAN for mpts=1..100, collect `outlier_scores_`, assemble into a
DataFrame. This is straightforward but expensive (100 HDBSCAN fits per dataset).

For the NNE baseline this loop is not needed at all — we run HDBSCAN only once at mpts*.
