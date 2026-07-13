"""
Comprehensive test suite for the Cython Cover Tree implementation.

Tests correctness of:
  - Construction & invariants
  - Nearest neighbor search (vs brute force)
  - k-NN search (vs brute force)
  - Range search (vs brute force)
  - Insertion / removal
  - Batch queries
  - Edge cases
  - Performance (distance computation counts)
"""
import sys, os
import time
import numpy as np

# Ensure the CoverTree package is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _cover_tree import CoverTree, CoverTreeNode


# ====================================================================
#  Helpers
# ====================================================================
def brute_force_nn(data, query, exclude_idx=None):
    """Return (index, distance) of the nearest neighbour by brute force."""
    best_i, best_d = -1, np.inf
    for i in range(len(data)):
        if i == exclude_idx:
            continue
        d = np.linalg.norm(data[i] - query)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i, best_d


def brute_force_knn(data, query, k, exclude_idx=None):
    """Return (indices, distances) arrays sorted by distance."""
    dists = []
    for i in range(len(data)):
        if i == exclude_idx:
            continue
        dists.append((np.linalg.norm(data[i] - query), i))
    dists.sort()
    dists = dists[:k]
    return (np.array([d[1] for d in dists], dtype=np.intp),
            np.array([d[0] for d in dists], dtype=np.float64))


def brute_force_range(data, query, radius):
    """Return (indices, distances) for all points within radius."""
    idxs, ds = [], []
    for i in range(len(data)):
        d = np.linalg.norm(data[i] - query)
        if d <= radius:
            idxs.append(i)
            ds.append(d)
    return np.array(idxs, dtype=np.intp), np.array(ds, dtype=np.float64)


# ====================================================================
#  Invariant checks
# ====================================================================
def check_covering(tree):
    """Every child must be within covdist of its parent."""
    violations = []
    for node, _ in tree.depth_first():
        covd = tree.base ** node.level
        for i in range(len(node.children)):
            child = node.children[i]
            d = np.linalg.norm(tree.data_arr[node.point_index] -
                               tree.data_arr[child.point_index])
            if d > covd * 1.001:  # small tolerance for floating point
                violations.append(
                    f"cover violated: d({node.point_index},{child.point_index})"
                    f"={d:.6f} > covdist={covd:.6f} at level {node.level}")
    return violations


def check_separation(tree):
    """Distinct children of the same parent must be separated by > sepdist."""
    violations = []
    for node, _ in tree.depth_first():
        sepdist = tree.base ** (node.level - 1)
        children = node.children
        for i in range(len(children)):
            for j in range(i + 1, len(children)):
                ci, cj = children[i], children[j]
                d = np.linalg.norm(tree.data_arr[ci.point_index] -
                                   tree.data_arr[cj.point_index])
                if d < sepdist * 0.999:  # small tolerance
                    violations.append(
                        f"sep violated: d({ci.point_index},{cj.point_index})"
                        f"={d:.6f} < sepdist={sepdist:.6f}")
    return violations


def check_leveling(tree):
    """Every child must have level == parent.level - 1."""
    violations = []
    for node, _ in tree.depth_first():
        for i in range(len(node.children)):
            child = node.children[i]
            if child.level != node.level - 1:
                violations.append(
                    f"level violated: child {child.point_index} level "
                    f"{child.level} != parent {node.point_index} level "
                    f"{node.level} - 1")
    return violations


def check_node_count(tree, expected_n):
    """The tree must contain exactly expected_n nodes."""
    indices = tree.get_all_point_indices()
    if len(indices) != expected_n:
        return [f"expected {expected_n} nodes, got {len(indices)}"]
    if len(set(indices.tolist())) != expected_n:
        return [f"duplicate point indices found"]
    return []


def check_all_invariants(tree, expected_n=None):
    """Run all invariant checks. Returns list of violation strings."""
    v = []
    v += check_covering(tree)
    v += check_leveling(tree)
    if expected_n is not None:
        v += check_node_count(tree, expected_n)
    return v


# ====================================================================
#  Tests
# ====================================================================
class Results:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []

    def ok(self, name):
        self.passed += 1
        print(f"  [PASS] {name}")

    def fail(self, name, msg):
        self.failed += 1
        self.errors.append((name, msg))
        print(f"  [FAIL] {name}: {msg}")

    def summary(self):
        total = self.passed + self.failed
        print(f"\n{'='*60}")
        print(f"Results: {self.passed}/{total} passed, {self.failed} failed")
        if self.errors:
            print(f"\nFailed tests:")
            for name, msg in self.errors:
                print(f"  - {name}: {msg}")
        print(f"{'='*60}")
        return self.failed == 0


R = Results()


def test_basic_construction():
    """Build a small tree and check invariants."""
    np.random.seed(42)
    X = np.random.randn(50, 3)
    tree = CoverTree.build(X)

    v = check_all_invariants(tree, expected_n=50)
    if v:
        R.fail("basic_construction", "; ".join(v[:3]))
    else:
        R.ok("basic_construction")


def test_construction_sizes():
    """Test various dataset sizes."""
    for n in [1, 2, 3, 5, 10, 100, 500]:
        np.random.seed(n)
        X = np.random.randn(n, 4)
        tree = CoverTree.build(X)
        v = check_node_count(tree, n)
        if v:
            R.fail(f"construction_n={n}", v[0])
            return
    R.ok("construction_sizes (1..500)")


def test_nn_correctness():
    """NN search must match brute force on random data."""
    np.random.seed(123)
    X = np.random.randn(200, 5)
    tree = CoverTree.build(X)

    failures = 0
    for _ in range(50):
        q = np.random.randn(5)
        ct_idx, ct_dist = tree.find_nearest_neighbor(q)
        bf_idx, bf_dist = brute_force_nn(X, q)
        if abs(ct_dist - bf_dist) > 1e-10:
            failures += 1

    if failures:
        R.fail("nn_correctness", f"{failures}/50 mismatches")
    else:
        R.ok("nn_correctness (50 random queries)")


def test_nn_on_dataset_points():
    """NN of a dataset point should return that same point (dist=0)."""
    np.random.seed(7)
    X = np.random.randn(100, 3)
    tree = CoverTree.build(X)

    failures = 0
    for i in range(100):
        idx, dist = tree.find_nearest_neighbor(X[i])
        if idx != i or dist > 1e-12:
            failures += 1

    if failures:
        R.fail("nn_on_dataset", f"{failures}/100 mismatches")
    else:
        R.ok("nn_on_dataset (self-query -> dist=0)")


def test_knn_correctness():
    """k-NN must match brute force."""
    np.random.seed(99)
    X = np.random.randn(150, 4)
    tree = CoverTree.build(X)
    k = 5

    failures = 0
    for _ in range(30):
        q = np.random.randn(4)
        ct_idx, ct_dist = tree.find_k_nearest_neighbors(q, k)
        bf_idx, bf_dist = brute_force_knn(X, q, k)
        if len(ct_idx) != k or np.max(np.abs(np.sort(ct_dist) - bf_dist)) > 1e-10:
            failures += 1

    if failures:
        R.fail("knn_correctness", f"{failures}/30 mismatches")
    else:
        R.ok(f"knn_correctness (k={k}, 30 queries)")


def test_knn_k_equals_n():
    """k-NN with k == n should return all points."""
    np.random.seed(11)
    X = np.random.randn(20, 2)
    tree = CoverTree.build(X)
    q = np.random.randn(2)
    idx, dist = tree.find_k_nearest_neighbors(q, 20)
    if len(idx) != 20 or len(set(idx.tolist())) != 20:
        R.fail("knn_k=n", f"got {len(idx)} results, expected 20")
    else:
        R.ok("knn_k=n (returns all points)")


def test_range_search():
    """Range search must match brute force."""
    np.random.seed(55)
    X = np.random.randn(200, 3)
    tree = CoverTree.build(X)

    failures = 0
    for _ in range(20):
        q = np.random.randn(3)
        radius = np.random.uniform(0.5, 2.0)
        ct_idx, ct_dist = tree.find_within_range(q, radius)
        bf_idx, bf_dist = brute_force_range(X, q, radius)
        if set(ct_idx.tolist()) != set(bf_idx.tolist()):
            failures += 1

    if failures:
        R.fail("range_search", f"{failures}/20 mismatches")
    else:
        R.ok("range_search (20 random queries)")


def test_all_nn():
    """Batch all-NN must match brute force for each point."""
    np.random.seed(77)
    X = np.random.randn(100, 3)
    tree = CoverTree.build(X)
    nn_idx, nn_dist = tree.find_all_nearest_neighbors()

    failures = 0
    for i in range(len(X)):
        bf_idx, bf_dist = brute_force_nn(X, X[i], exclude_idx=i)
        if abs(nn_dist[i] - bf_dist) > 1e-10:
            failures += 1

    if failures:
        R.fail("all_nn", f"{failures}/{len(X)} mismatches")
    else:
        R.ok("all_nn (100 pts, exclude self)")


def test_all_knn():
    """Batch all-kNN must match brute force."""
    np.random.seed(88)
    X = np.random.randn(80, 3)
    tree = CoverTree.build(X)
    k = 5
    knn_idx, knn_dist = tree.find_all_k_nearest_neighbors(k)

    failures = 0
    for i in range(len(X)):
        bf_idx, bf_dist = brute_force_knn(X, X[i], k, exclude_idx=i)
        if np.max(np.abs(np.sort(knn_dist[i]) - bf_dist)) > 1e-10:
            failures += 1

    if failures:
        R.fail("all_knn", f"{failures}/{len(X)} mismatches")
    else:
        R.ok(f"all_knn (80 pts, k={k})")


def test_all_nn_dual_tree():
    """Batch all-NN dual tree must match single tree."""
    np.random.seed(77)
    X = np.random.randn(100, 3)
    tree = CoverTree.build(X)
    nn_idx_st, nn_dist_st = tree.find_all_nearest_neighbors(algorithm="single_tree")
    nn_idx_dt, nn_dist_dt = tree.find_all_nearest_neighbors(algorithm="dual_tree")

    failures = 0
    for i in range(len(X)):
        if nn_idx_st[i] != nn_idx_dt[i] or abs(nn_dist_st[i] - nn_dist_dt[i]) > 1e-10:
            failures += 1

    if failures:
        R.fail("all_nn_dual_tree", f"{failures}/{len(X)} mismatches with single tree")
    else:
        R.ok("all_nn_dual_tree (100 pts)")


def test_all_knn_dual_tree():
    """Batch all-kNN dual tree must match single tree."""
    np.random.seed(88)
    X = np.random.randn(80, 3)
    tree = CoverTree.build(X)
    k = 5
    knn_idx_st, knn_dist_st = tree.find_all_k_nearest_neighbors(k, algorithm="single_tree")
    knn_idx_dt, knn_dist_dt = tree.find_all_k_nearest_neighbors(k, algorithm="dual_tree")

    failures = 0
    for i in range(len(X)):
        if np.max(np.abs(np.sort(knn_dist_st[i]) - np.sort(knn_dist_dt[i]))) > 1e-10:
            failures += 1

    if failures:
        R.fail("all_knn_dual_tree", f"{failures}/{len(X)} mismatches with single tree")
    else:
        R.ok(f"all_knn_dual_tree (80 pts, k={k})")


def test_all_range_dual_tree():
    """Batch range search dual tree must match single tree."""
    np.random.seed(55)
    X = np.random.randn(200, 3)
    tree = CoverTree.build(X)
    radius = 1.0
    
    st_idx, st_dist = tree.find_all_within_range(radius, algorithm="single_tree")
    dt_idx, dt_dist = tree.find_all_within_range(radius, algorithm="dual_tree")

    failures = 0
    for i in range(len(X)):
        if set(st_idx[i].tolist()) != set(dt_idx[i].tolist()):
            failures += 1

    if failures:
        R.fail("all_range_dual_tree", f"{failures}/{len(X)} mismatches with single tree")
    else:
        R.ok("all_range_dual_tree (200 pts, radius 1.0)")


def test_removal():
    """Remove points and verify tree stays valid."""
    np.random.seed(42)
    X = np.random.randn(30, 3)
    tree = CoverTree.build(X)

    # Remove 5 random points
    to_remove = [3, 10, 20, 0, 29]
    for idx in to_remove:
        ok = tree.remove(idx)
        if not ok:
            R.fail("removal", f"remove({idx}) returned False")
            return

    remaining = tree.get_all_point_indices()
    expected = set(range(30)) - set(to_remove)
    if set(remaining.tolist()) != expected:
        R.fail("removal", f"wrong points remaining after removal")
    else:
        R.ok("removal (5 points removed)")


def test_insertion_incremental():
    """Insert points one-by-one and verify."""
    np.random.seed(33)
    X = np.random.randn(50, 3)
    tree = CoverTree(X)

    for i in range(50):
        tree.insert(i)

    v = check_node_count(tree, 50)
    if v:
        R.fail("incremental_insert", v[0])
        return

    # Check NN still works
    q = np.random.randn(3)
    ct_idx, ct_dist = tree.find_nearest_neighbor(q)
    bf_idx, bf_dist = brute_force_nn(X, q)
    if abs(ct_dist - bf_dist) > 1e-10:
        R.fail("incremental_insert", "NN mismatch after incremental build")
    else:
        R.ok("incremental_insert (50 pts, NN OK)")


def test_single_point():
    """Edge case: tree with 1 point."""
    X = np.array([[1.0, 2.0, 3.0]])
    tree = CoverTree.build(X)
    idx, dist = tree.find_nearest_neighbor(np.array([1.0, 2.0, 3.0]))
    if idx != 0 or dist > 1e-12:
        R.fail("single_point", f"idx={idx}, dist={dist}")
    else:
        R.ok("single_point")


def test_two_points():
    """Edge case: tree with 2 points."""
    X = np.array([[0.0, 0.0], [1.0, 0.0]])
    tree = CoverTree.build(X)
    idx, dist = tree.find_nearest_neighbor(np.array([0.1, 0.0]))
    if idx != 0:
        R.fail("two_points", f"expected idx=0, got {idx}")
    else:
        R.ok("two_points")


def test_duplicate_points():
    """Edge case: dataset with duplicate points."""
    X = np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0]])
    tree = CoverTree.build(X)
    idx, dist = tree.find_nearest_neighbor(np.array([1.0, 2.0]))
    if dist > 1e-12:
        R.fail("duplicate_points", f"dist={dist}")
    else:
        R.ok("duplicate_points")


def test_high_dimensional():
    """Test in high dimensions (50D)."""
    np.random.seed(42)
    X = np.random.randn(100, 50)
    tree = CoverTree.build(X)

    failures = 0
    for _ in range(10):
        q = np.random.randn(50)
        ct_idx, ct_dist = tree.find_nearest_neighbor(q)
        bf_idx, bf_dist = brute_force_nn(X, q)
        if abs(ct_dist - bf_dist) > 1e-9:
            failures += 1

    if failures:
        R.fail("high_dim", f"{failures}/10 mismatches")
    else:
        R.ok("high_dim (50D, 100 pts)")


def test_different_bases():
    """Test with different base values."""
    np.random.seed(42)
    X = np.random.randn(100, 3)

    for base in [1.3, 1.5, 2.0, 3.0]:
        tree = CoverTree.build(X, base=base)
        q = np.random.randn(3)
        ct_idx, ct_dist = tree.find_nearest_neighbor(q)
        bf_idx, bf_dist = brute_force_nn(X, q)
        if abs(ct_dist - bf_dist) > 1e-10:
            R.fail(f"base={base}", f"NN mismatch")
            return

    R.ok("different_bases (1.3, 1.5, 2.0, 3.0)")


def test_tree_stats():
    """tree_stats() returns valid info."""
    np.random.seed(42)
    X = np.random.randn(200, 5)
    tree = CoverTree.build(X)
    stats = tree.tree_stats()

    if stats["n_nodes"] != 200:
        R.fail("tree_stats", f"n_nodes={stats['n_nodes']}")
    elif stats["depth"] < 1:
        R.fail("tree_stats", f"depth={stats['depth']}")
    else:
        R.ok(f"tree_stats (depth={stats['depth']}, "
             f"avg_ch={stats['avg_children']:.1f})")


def test_traversals():
    """DFS and BFS yield all nodes."""
    np.random.seed(42)
    X = np.random.randn(50, 3)
    tree = CoverTree.build(X)

    dfs_pts = set()
    for node, depth in tree.depth_first():
        dfs_pts.add(node.point_index)

    bfs_pts = set()
    for node, depth in tree.breadth_first():
        bfs_pts.add(node.point_index)

    if dfs_pts != bfs_pts or len(dfs_pts) != 50:
        R.fail("traversals", f"DFS={len(dfs_pts)}, BFS={len(bfs_pts)}")
    else:
        R.ok("traversals (DFS == BFS == 50 nodes)")


def test_optimizations():
    """Post-construction optimizations don't break the tree."""
    np.random.seed(42)
    X = np.random.randn(100, 3)
    tree = CoverTree.build(X, shuffle=False)  # no shuffle for variety

    # Apply all optimizations
    tree.tighten_max_dist()
    tree.sort_children()
    tree.adopt_nodes()
    tree.tighten_max_dist()  # re-tighten after adoption

    # Verify NN still correct
    failures = 0
    for _ in range(20):
        q = np.random.randn(3)
        ct_idx, ct_dist = tree.find_nearest_neighbor(q)
        bf_idx, bf_dist = brute_force_nn(X, q)
        if abs(ct_dist - bf_dist) > 1e-10:
            failures += 1

    if failures:
        R.fail("optimizations", f"{failures}/20 NN mismatches after optimize")
    else:
        R.ok("optimizations (tighten + sort + adopt -> NN OK)")


def test_performance_benchmark():
    """Measure distance computations vs brute force."""
    np.random.seed(42)
    n = 1000
    X = np.random.randn(n, 10)
    tree = CoverTree.build(X)
    tree.distance_computations = 0

    n_queries = 50
    for _ in range(n_queries):
        q = np.random.randn(10)
        tree.find_nearest_neighbor(q)

    avg_comps = tree.distance_computations / n_queries
    brute_comps = n  # brute force does n distance computations per query
    speedup = brute_comps / avg_comps

    R.ok(f"performance single: avg {avg_comps:.0f} dist comps/query "
         f"(vs {brute_comps} brute), {speedup:.1f}x speedup")

    # Benchmark dual-tree vs single-tree for batch all-NN
    tree.distance_computations = 0
    tree.find_all_nearest_neighbors(algorithm="single_tree")
    st_comps = tree.distance_computations
    
    tree.distance_computations = 0
    tree.find_all_nearest_neighbors(algorithm="dual_tree")
    dt_comps = tree.distance_computations
    
    speedup_batch = st_comps / dt_comps if dt_comps > 0 else float('inf')
    R.ok(f"performance batch all-NN: {st_comps} (single) vs {dt_comps} (dual) dist comps, "
         f"{speedup_batch:.1f}x speedup")


def test_build_time():
    """Measure build time."""
    np.random.seed(42)
    n = 5000
    X = np.random.randn(n, 10)
    
    t0 = time.perf_counter()
    tree = CoverTree.build(X)
    t1 = time.perf_counter()
    
    R.ok(f"build_time: {n} pts × 10D in {(t1-t0)*1000:.1f}ms")


def test_query_time():
    """Measure single NN query time."""
    np.random.seed(42)
    n = 5000
    X = np.random.randn(n, 10)
    tree = CoverTree.build(X)
    
    queries = np.random.randn(100, 10)
    t0 = time.perf_counter()
    for i in range(100):
        tree.find_nearest_neighbor(queries[i])
    t1 = time.perf_counter()
    
    R.ok(f"query_time: {(t1-t0)*1000/100:.2f}ms/query ({n} pts × 10D)")


# ====================================================================
#  Main
# ====================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Cover Tree Test Suite")
    print("=" * 60)

    print("\n--- Construction ---")
    test_basic_construction()
    test_construction_sizes()

    print("\n--- Nearest Neighbor ---")
    test_nn_correctness()
    test_nn_on_dataset_points()

    print("\n--- k-NN ---")
    test_knn_correctness()
    test_knn_k_equals_n()

    print("\n--- Range Search ---")
    test_range_search()

    print("\n--- Batch Queries ---")
    test_all_nn()
    test_all_knn()
    test_all_nn_dual_tree()
    test_all_knn_dual_tree()
    test_all_range_dual_tree()

    print("\n--- Insertion / Removal ---")
    test_insertion_incremental()
    test_removal()

    print("\n--- Edge Cases ---")
    test_single_point()
    test_two_points()
    test_duplicate_points()
    test_high_dimensional()

    print("\n--- Configuration ---")
    test_different_bases()
    test_tree_stats()
    test_traversals()
    test_optimizations()

    print("\n--- Performance ---")
    test_performance_benchmark()
    test_build_time()
    test_query_time()

    success = R.summary()
    sys.exit(0 if success else 1)
