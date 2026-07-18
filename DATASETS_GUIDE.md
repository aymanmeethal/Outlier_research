# Benchmark Datasets for the Three Pipelines (speed + accuracy)

Pipelines:
- **P1 — KD-tree Borůvka HDBSCAN** (exact). Sweet spot: **d ≤ ~70**, large N.
- **P2 — Cover-tree Borůvka HDBSCAN** (exact). Sweet spot: **~70 < d ≤ ~300**, large N, **correlated / low intrinsic dimension**.
- **P3 — HNSW → fast_hdbscan** (approximate). Sweet spot: **d > ~300** or **massive N**.

All datasets below are **real** and **labeled** (so you can measure accuracy *and* speed). Specs are verified from the ADBench table (NeurIPS 2022), UCI, and the EMBER repo. Euclidean throughout; cosine-native sets are L2-normalized first (see §4).

---

## 0. Read this first — why your accuracy came out low

This was almost certainly **methodology, not the datasets** (this is the single most important part of this doc):

1. **Score, don't threshold.** HDBSCAN's `-1` noise label is *not* an outlier decision. Rank every point by an outlier **score** and evaluate against ground truth. Use `clusterer.outlier_scores_` (GLOSH; higher = more anomalous) or, for fast_hdbscan/sklearn which don't expose GLOSH, `score = 1 - probabilities_` (noise → prob 0 → score 1). **Use the same score definition for all three pipelines**, or the comparison is meaningless.
2. **Right metrics.** Report **AUROC + Average Precision (AP) + Precision@n** (n = number of true anomalies). Plain "accuracy" is useless at 2–11% contamination (predicting "all normal" scores 90%+).
3. **Extraction settings.** Use `cluster_selection_method='leaf'` with small `min_cluster_size` (5–15) and small `min_samples` (1–5). The default `eom` swallows anomalies into big clusters and destroys sensitivity.
4. **Standardize.** At 60–70 dims with mixed-scale columns, Euclidean is dominated by a few high-variance features. `StandardScaler` at minimum; for heavy-tailed sets (campaign, news, fraud) use a quantile/log transform first. This alone often moves AUROC by 0.1–0.3.
5. **Force the algorithm** explicitly (`algorithm='boruvka_kdtree'` for P1, your cover-tree path for P2) so you're actually comparing what you think you are.

---

## 1. P1 — KD-tree (d ≤ 70)

**Accuracy datasets (60–70 dims, labeled):**

| Dataset | N | dims | anomaly % | notes |
|---|---|---|---|---|
| **campaign** | 41,188 | 62 | 11.27% | *best single P1 dataset* — 60–70d + large N + labels (finance) |
| **optdigits** | 5,216 | 64 | 2.88% | digit images; density methods do well |
| **SpamBase** | 4,207 | 57 | 39.91% | just under 60d; high contamination → lean on P@n |

**Speed datasets (large N, lower d — to show KD-tree throughput):**

| Dataset | N | dims | anomaly % | notes |
|---|---|---|---|---|
| **fraud** | 284,807 | 29 | 0.17% | classic; PCA space, ideal Euclidean |
| **cover** (ForestCover) | 286,048 | 10 | 0.96% | huge N, tiny d — KD-tree flies |
| **celeba** | 202,599 | 39 | 2.24% | large N, mid-d |
| **donors** | 619,326 | 10 | 5.93% | largest N — memory/scaling stress |
| **shuttle** | 49,097 | 9 | 7.15% | fast baseline |

---

## 2. P2 — Cover-tree (70 < d ≤ 300, correlated / low intrinsic dim)

The cover tree wins when **ambient d is high but the data lives on a low-dimensional manifold** (correlated features, tight clusters). Pick sets with that structure.

| Dataset | N | dims | anomaly % | why it fits P2 |
|---|---|---|---|---|
| **backdoor** | 95,329 | 196 | 2.44% | *best single P2 dataset* — large N, 196d, correlated network features |
| **musk** | 3,062 | 166 | 3.17% | molecular conformations, highly correlated coordinates |
| **mnist** (ADBench) | 7,603 | 100 | 9.21% | digit pixels → very low intrinsic dim (manifold) |
| **APS Failure (Scania)** | 60,000 | 171 | ~1.67% | mechanical sensors, heavily correlated; large N in the "KD danger zone" (UCI, not ADBench) |
| **census** | 299,285 | 500 | 6.20% | 500d but huge N — great **P2-vs-P3 crossover** test |

---

## 3. P3 — HNSW → fast_hdbscan (d > 300 or massive N)

Where exact trees choke and approximation is the only way. All labeled.

| Dataset | N | dims | anomaly % | notes |
|---|---|---|---|---|
| **census** | 299,285 | 500 | 6.20% | *best labeled high-d + large-N* set — 500d × 300k |
| **speech** | 3,686 | 400 | 1.65% | 400d audio features |
| **InternetAds** | 1,966 | 1,555 | 18.72% | extreme ambient dim, small N |
| **CV embeddings** (CIFAR10 / FashionMNIST / MNIST-C / SVHN) | 5k–10k | 512 | 5.00% | ResNet embeddings; **cosine → L2-normalize** |
| **NLP embeddings** (Agnews / Amazon / Imdb / Yelp) | 10,000 | 768 | 5.00% | BERT embeddings; **cosine → L2-normalize** |
| **EMBER** | ~800k labeled (1.1M total) | 2,381 | ~50% (subsample) | the ultimate scale flex — 2,381d × ~1M PE-malware (elastic/ember, not ADBench) |

For a **pure speed-scaling curve** without needing labels, you can also use ANN-Benchmarks sets (SIFT1M 128d, GIST1M 960d, GloVe-300 1.18M×300) and **inject synthetic outliers** (uniform-noise vectors or a handful of cross-domain vectors) to still get an accuracy read.

---

## 4. Cosine → Euclidean (the CV/NLP/GloVe sets)

L2-normalize each row to unit length, then feed with `metric='euclidean'`:

```python
from sklearn.preprocessing import normalize
X = normalize(X, norm='l2')   # now Euclidean² = 2·(1 − cosine) → identical NN ranking
```

Do **not** pass `metric='cosine'` to the tree pipelines — cosine isn't a true metric and the dual-tree Borůvka will reject it or silently fall back to a quadratic generic path (which also wrecks your speed numbers).

---

## 5. Suggested "main test" ladder (one combined run)

A clean dimension/scale ladder that exercises all three pipelines' zones:

| Dataset | N | dims | zone |
|---|---|---|---|
| campaign | 41,188 | 62 | P1 |
| optdigits | 5,216 | 64 | P1 edge |
| mnist | 7,603 | 100 | P2 (low intrinsic) |
| musk | 3,062 | 166 | P2 |
| backdoor | 95,329 | 196 | P2 large-N |
| speech | 3,686 | 400 | P3 |
| census | 299,285 | 500 | P2↔P3 crossover |
| FashionMNIST | 6,315 | 512 | P3 (cosine) |
| Agnews | 10,000 | 768 | P3 (cosine) |

Plus, for the pure **speed curve**: fraud (29d/285k), cover (10d/286k), donors (10d/619k), EMBER (2381d/~1M).

---

## 6. Where to get them + what you already have

- **ADBench** (all the labeled sets above except APS/EMBER), same `.npz` format you already use: https://github.com/Minqi824/ADBench/tree/main/datasets — or `pip install adbench` then `utils.download_datasets()`. Files are `number_data.npz` (e.g. `3_backdoor.npz`, `24_mnist.npz`, `36_speech.npz`, `9_census.npz`; CV/NLP are `number_data_class.npz`).
- **You already have** (`dataset_new/`): campaign (5), optdigits (26), musk (25), fraud (13), census (9), cardio (6), annthyroid, Stamps (37).
- **Still to download from ADBench:** backdoor (3), mnist (24), speech (36), celeba (8), cover (10), donors (11), shuttle (32), SpamBase (35), InternetAds (17), CV embeddings (48/49/50/52), NLP embeddings (53–56).
- **APS Failure (Scania):** UCI / Kaggle.
- **EMBER:** https://github.com/elastic/ember.

Loading (matches your `load_any`):
```python
import numpy as np
d = np.load('3_backdoor.npz', allow_pickle=True)
X, y = d['X'], d['y']
```
