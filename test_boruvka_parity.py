import numpy as np
from hdbscan._hdbscan_boruvka import KDTreeBoruvkaAlgorithm, CoverTreeBoruvkaAlgorithm
from sklearn.neighbors import KDTree
from CoverTree import CoverTree
import time

def test_boruvka_parity():
    print("Generating random dataset...")
    np.random.seed(42)
    # 5000 points, 10 dimensions
    data = np.random.rand(5000, 10).astype(np.float64)
    min_samples = 5

    print("Building KD-Tree...")
    kd_tree = KDTree(data)
    print("Running KDTree Boruvka...")
    start = time.time()
    kd_algo = KDTreeBoruvkaAlgorithm(kd_tree, min_samples=min_samples)
    kd_edges = kd_algo.spanning_tree()
    kd_time = time.time() - start
    print(f"KDTree Boruvka finished in {kd_time:.4f} seconds.")

    print("Building Cover Tree...")
    ct = CoverTree.build(data)
    print("Running CoverTree Boruvka...")
    start = time.time()
    ct_algo = CoverTreeBoruvkaAlgorithm(ct, min_samples=min_samples)
    ct_edges = ct_algo.spanning_tree()
    ct_time = time.time() - start
    print(f"CoverTree Boruvka finished in {ct_time:.4f} seconds.")

    # Sort edges to compare them properly
    # Edges are shape (num_points - 1, 3) where columns are (point1, point2, distance)
    def normalize_edges(edges):
        # Sort each row so that point1 < point2
        normalized = np.copy(edges)
        for i in range(len(normalized)):
            p1, p2 = int(normalized[i, 0]), int(normalized[i, 1])
            if p1 > p2:
                normalized[i, 0], normalized[i, 1] = p2, p1
        
        # Sort by distance, then p1, then p2
        order = np.lexsort((normalized[:, 1], normalized[:, 0], normalized[:, 2]))
        return normalized[order]

    kd_norm = normalize_edges(kd_edges)
    ct_norm = normalize_edges(ct_edges)

    print("\nComparing edges...")
    # Check if distances match (ignoring exact point connections if there are ties, but we can just sum up the MST weight)
    kd_mst_weight = np.sum(kd_norm[:, 2])
    ct_mst_weight = np.sum(ct_norm[:, 2])

    print(f"KDTree MST weight: {kd_mst_weight:.6f}")
    print(f"CoverTree MST weight: {ct_mst_weight:.6f}")

    diff = np.abs(kd_mst_weight - ct_mst_weight)
    if diff < 1e-5:
        print("SUCCESS! The MST weights match.")
    else:
        print(f"FAILURE! MST weights differ by {diff}")
        print("KD Edges (first 10):")
        print(kd_norm[:10])
        print("CT Edges (first 10):")
        print(ct_norm[:10])

if __name__ == "__main__":
    test_boruvka_parity()
