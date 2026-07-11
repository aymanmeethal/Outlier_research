import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from hdbscan import HDBSCAN

def test_hdbscan_boruvka_covertree_basic():
    # Generate random data
    X, y = make_blobs(n_samples=100, random_state=42)
    X = StandardScaler().fit_transform(X)

    # Fit using KDTree Boruvka
    model_kd = HDBSCAN(algorithm="boruvka_kdtree", approx_min_span_tree=False).fit(X)
    
    # Fit using CoverTree Boruvka
    model_ct = HDBSCAN(algorithm="boruvka_covertree", approx_min_span_tree=False).fit(X)

    # Assert labels are identical
    np.testing.assert_array_equal(model_kd.labels_, model_ct.labels_)
    
    # Assert number of clusters is the same
    assert len(set(model_kd.labels_)) == len(set(model_ct.labels_))

def test_hdbscan_boruvka_covertree_approx():
    X, y = make_blobs(n_samples=100, random_state=42)
    X = StandardScaler().fit_transform(X)

    # Fit using KDTree Boruvka with approx MST
    model_kd = HDBSCAN(algorithm="boruvka_kdtree", approx_min_span_tree=True).fit(X)
    
    # Fit using CoverTree Boruvka with approx MST
    model_ct = HDBSCAN(algorithm="boruvka_covertree", approx_min_span_tree=True).fit(X)

    # They should produce extremely similar labels
    np.testing.assert_array_equal(model_kd.labels_, model_ct.labels_)

def test_hdbscan_boruvka_covertree_metrics():
    X, y = make_blobs(n_samples=50, random_state=42)
    X = StandardScaler().fit_transform(X)

    for metric in ["euclidean", "manhattan", "chebyshev"]:
        model_kd = HDBSCAN(algorithm="boruvka_kdtree", metric=metric, approx_min_span_tree=False).fit(X)
        model_ct = HDBSCAN(algorithm="boruvka_covertree", metric=metric, approx_min_span_tree=False).fit(X)
        np.testing.assert_array_equal(model_kd.labels_, model_ct.labels_)

def test_hdbscan_boruvka_covertree_edge_cases():
    # 1. Very small dataset (N < 10)
    X_small, _ = make_blobs(n_samples=8, random_state=42)
    model_kd = HDBSCAN(algorithm="boruvka_kdtree", approx_min_span_tree=False).fit(X_small)
    model_ct = HDBSCAN(algorithm="boruvka_covertree", approx_min_span_tree=False).fit(X_small)
    np.testing.assert_array_equal(model_kd.labels_, model_ct.labels_)

    # 2. Duplicate points
    X_dupes = np.vstack([X_small, X_small])
    model_kd = HDBSCAN(algorithm="boruvka_kdtree", approx_min_span_tree=False).fit(X_dupes)
    model_ct = HDBSCAN(algorithm="boruvka_covertree", approx_min_span_tree=False).fit(X_dupes)
    np.testing.assert_array_equal(model_kd.labels_, model_ct.labels_)

    # 3. High-dimensional data (D > 20)
    X_high, _ = make_blobs(n_samples=50, n_features=25, random_state=42)
    model_kd = HDBSCAN(algorithm="boruvka_kdtree", approx_min_span_tree=False).fit(X_high)
    model_ct = HDBSCAN(algorithm="boruvka_covertree", approx_min_span_tree=False).fit(X_high)
    np.testing.assert_array_equal(model_kd.labels_, model_ct.labels_)

if __name__ == "__main__":
    print("Running basic test...")
    test_hdbscan_boruvka_covertree_basic()
    print("Running approx test...")
    test_hdbscan_boruvka_covertree_approx()
    print("Running metrics test...")
    test_hdbscan_boruvka_covertree_metrics()
    print("Running edge cases test...")
    test_hdbscan_boruvka_covertree_edge_cases()
    print("ALL TESTS PASSED SUCCESSFULLY!")
