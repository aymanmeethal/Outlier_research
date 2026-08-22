# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
# cython: language_level=3
"""
Optimized Cover Tree implementation in Cython.

Based on:
  - "Faster Cover Trees" (Izbicki & Shelton, ICML 2015) — simplified + nearest ancestor variants
  - "Fast Nearest Neighbors" (Kollar) — corrected insertion algorithm
  - "Cover Trees for Nearest Neighbor" (Beygelzimer et al., 2006) — original invariants

Design: each node stores exactly one data point (simplified cover tree, n nodes total).
Supports nearest-ancestor insertion for improved query performance.
"""

import numpy as np
cimport numpy as np
from libc.math cimport sqrt, log, ceil, floor, pow, fabs, INFINITY
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy

np.import_array()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEF STACK_BUF = 64        # stack-allocated buffer for child sorting/distances


# ---------------------------------------------------------------------------
# C-level distance functions  (pure C, nogil)
# Use normal scalar implementations instead of AVX2-optimized versions.
# AVX2 functions (euclidean_avx2 etc.) are still available in avx_dist.h.
# ---------------------------------------------------------------------------
cdef inline double _euclidean_c(const double* a, const double* b,
                                Py_ssize_t dim) noexcept nogil:
    return euclidean_scalar(a, b, dim)


cdef inline double _manhattan_c(const double* a, const double* b,
                                Py_ssize_t dim) noexcept nogil:
    return manhattan_scalar(a, b, dim)


cdef inline double _chebyshev_c(const double* a, const double* b,
                                Py_ssize_t dim) noexcept nogil:
    return chebyshev_scalar(a, b, dim)


# ---------------------------------------------------------------------------
# Max-heap for k-NN  (pure C, nogil)
# ---------------------------------------------------------------------------
cdef struct NeighborHeap:
    double* dists
    Py_ssize_t* idxs
    Py_ssize_t size
    Py_ssize_t cap


cdef inline void _hsift_up(NeighborHeap* h, Py_ssize_t pos) noexcept nogil:
    cdef Py_ssize_t parent
    cdef double td
    cdef Py_ssize_t ti
    while pos > 0:
        parent = (pos - 1) >> 1
        if h.dists[pos] > h.dists[parent]:
            td = h.dists[pos]; h.dists[pos] = h.dists[parent]; h.dists[parent] = td
            ti = h.idxs[pos]; h.idxs[pos] = h.idxs[parent]; h.idxs[parent] = ti
            pos = parent
        else:
            break


cdef inline void _hsift_down(NeighborHeap* h, Py_ssize_t pos) noexcept nogil:
    cdef Py_ssize_t child, rc
    cdef double td
    cdef Py_ssize_t ti
    while True:
        child = 2 * pos + 1
        if child >= h.size:
            break
        rc = child + 1
        if rc < h.size and h.dists[rc] > h.dists[child]:
            child = rc
        if h.dists[child] > h.dists[pos]:
            td = h.dists[pos]; h.dists[pos] = h.dists[child]; h.dists[child] = td
            ti = h.idxs[pos]; h.idxs[pos] = h.idxs[child]; h.idxs[child] = ti
            pos = child
        else:
            break


cdef inline void _hpush(NeighborHeap* h, double d, Py_ssize_t idx) noexcept nogil:
    if h.size < h.cap:
        h.dists[h.size] = d
        h.idxs[h.size] = idx
        h.size += 1
        _hsift_up(h, h.size - 1)
    elif d < h.dists[0]:
        h.dists[0] = d
        h.idxs[0] = idx
        _hsift_down(h, 0)


cdef inline double _hmax(NeighborHeap* h) noexcept nogil:
    if h.size < h.cap:
        return INFINITY
    return h.dists[0]


# ---------------------------------------------------------------------------
# Insertion-sort on index array by distances (for small n)
# ---------------------------------------------------------------------------
cdef inline void _isort(Py_ssize_t* order, const double* vals,
                        Py_ssize_t n) noexcept nogil:
    """In-place insertion sort of *order* using *vals* as keys."""
    cdef Py_ssize_t i, j, tmp
    for i in range(1, n):
        j = i
        while j > 0 and vals[order[j]] < vals[order[j - 1]]:
            tmp = order[j]
            order[j] = order[j - 1]
            order[j - 1] = tmp
            j -= 1


cdef inline void _flat_sift_up(double* hd, Py_ssize_t* hi, Py_ssize_t pos) noexcept nogil:
    cdef Py_ssize_t parent, ti
    cdef double td
    while pos > 0:
        parent = (pos - 1) >> 1
        if hd[pos] > hd[parent]:
            td = hd[pos]; hd[pos] = hd[parent]; hd[parent] = td
            ti = hi[pos]; hi[pos] = hi[parent]; hi[parent] = ti
            pos = parent
        else:
            break

cdef inline void _flat_sift_down(double* hd, Py_ssize_t* hi, Py_ssize_t size, Py_ssize_t pos) noexcept nogil:
    cdef Py_ssize_t child, rc, ti
    cdef double td
    while True:
        child = 2 * pos + 1
        if child >= size:
            break
        rc = child + 1
        if rc < size and hd[rc] > hd[child]:
            child = rc
        if hd[child] > hd[pos]:
            td = hd[pos]; hd[pos] = hd[child]; hd[child] = td
            ti = hi[pos]; hi[pos] = hi[child]; hi[child] = ti
            pos = child
        else:
            break

cdef inline void _flat_push(double* hd, Py_ssize_t* hi, Py_ssize_t* size, Py_ssize_t k, double d, Py_ssize_t idx) noexcept nogil:
    if size[0] < k:
        hd[size[0]] = d; hi[size[0]] = idx; size[0] += 1
        _flat_sift_up(hd, hi, size[0] - 1)
    elif d < hd[0]:
        hd[0] = d; hi[0] = idx
        _flat_sift_down(hd, hi, size[0], 0)

cdef inline double _flat_kth(Ctx* x, Py_ssize_t p) noexcept nogil:
    if x.hs[p] < x.k:
        return INFINITY
    return x.hd[p * x.k]

# ===================================================================
#  CoverTreeNode
# ===================================================================
cdef class CoverTreeNode:
    """A single node in the cover tree.

    Each node holds exactly one data point (by index into the shared data
    array) and meta-information used for pruning during queries.
    """

    def __init__(self, Py_ssize_t point_index, int level):
        self.point_index = point_index
        self.level = level
        self.children = []
        self.max_dist = 0.0
        self.num_descendants = 1
        self.parent_dist = 0.0

    cdef inline bint _is_leaf(self):
        return len(self.children) == 0

    cdef inline Py_ssize_t _n_children(self):
        return <Py_ssize_t>len(self.children)

    cdef inline CoverTreeNode _child(self, Py_ssize_t i):
        return <CoverTreeNode>(self.children[i])

    @property
    def is_leaf(self):
        return self._is_leaf()

    def __repr__(self):
        return (f"CoverTreeNode(idx={self.point_index}, level={self.level}, "
                f"n_children={self._n_children()}, max_dist={self.max_dist:.4f}, "
                f"n_desc={self.num_descendants})")


# ===================================================================
#  CoverTree
# ===================================================================
cdef class CoverTree:
    """Optimised cover tree for arbitrary metric spaces.

    Parameters
    ----------
    data : ndarray of shape (n_samples, n_features), dtype float64
    metric : str  ('euclidean' | 'manhattan' | 'chebyshev')
    base : float  (expansion ratio, default 1.3 per Faster CoverTrees)
    use_nearest_ancestor : bool
        If True (default) insertion picks the *closest* covering child,
        yielding tighter trees and faster queries.
    """

    # ==================================================================
    #  __init__
    # ==================================================================
    def __init__(self, np.ndarray data not None,
                 str metric="euclidean", double base=1.3,
                 bint use_nearest_ancestor=True):
        cdef np.ndarray[double, ndim=2] arr
        if data.ndim == 1:
            arr = np.ascontiguousarray(data.reshape(1, -1), dtype=np.float64)
        else:
            arr = np.ascontiguousarray(data, dtype=np.float64)
        self.data_arr = arr
        self._data = arr
        if arr.shape[0] > 0:
            self._data_ptr = &self._data[0, 0]
        else:
            self._data_ptr = NULL
        self.n_samples = arr.shape[0]
        self.n_features = arr.shape[1]
        self.root = None
        self.base = base
        self._log_base = log(base)
        self._inv_log_base = 1.0 / self._log_base
        self.distance_computations = 0
        self._use_nearest_ancestor = use_nearest_ancestor
        self._flat_cache = None
        self._is_dirty = True
        self.metric = metric
        if metric == "euclidean":
            self._metric_id = 0
        elif metric == "manhattan":
            self._metric_id = 1
        elif metric == "chebyshev":
            self._metric_id = 2
        else:
            raise ValueError(f"Unsupported metric: {metric!r}")

    # ==================================================================
    #  Distance helpers  (inline, C speed)
    # ==================================================================
    cdef inline double _dist(self, Py_ssize_t i, Py_ssize_t j):
        """Distance between data points i and j."""
        self.distance_computations += 1
        cdef const double* pi = self._data_ptr + i * self.n_features
        cdef const double* pj = self._data_ptr + j * self.n_features
        cdef Py_ssize_t d = self.n_features
        if self._metric_id == 0:
            return _euclidean_c(pi, pj, d)
        elif self._metric_id == 1:
            return _manhattan_c(pi, pj, d)
        else:
            return _chebyshev_c(pi, pj, d)

    cdef inline double _qdist(self, Py_ssize_t i, const double* q):
        """Distance from data point i to an external query vector q."""
        self.distance_computations += 1
        cdef const double* pi = self._data_ptr + i * self.n_features
        cdef Py_ssize_t d = self.n_features
        if self._metric_id == 0:
            return _euclidean_c(pi, q, d)
        elif self._metric_id == 1:
            return _manhattan_c(pi, q, d)
        else:
            return _chebyshev_c(pi, q, d)

    # ==================================================================
    #  Level / distance helpers
    # ==================================================================
    cdef inline double _covdist(self, CoverTreeNode node):
        """Covering distance = base^level."""
        return pow(self.base, <double>node.level)

    cdef inline double _sepdist(self, CoverTreeNode node):
        """Separation distance = base^(level-1)."""
        return pow(self.base, <double>(node.level - 1))

    cdef inline int _lvl_up(self, double dist):
        """Smallest level whose covdist >= dist  → ceil(log(dist)/log(base))."""
        if dist <= 0.0:
            return -2147483647
        return <int>ceil(log(dist) * self._inv_log_base)

    cdef inline int _lvl_down(self, double dist):
        """Largest level whose covdist <= dist  → floor(log(dist)/log(base))."""
        if dist <= 0.0:
            return -2147483647
        return <int>floor(log(dist) * self._inv_log_base)

    # ==================================================================
    #  Internal tree manipulation
    # ==================================================================
    cdef CoverTreeNode _remove_leaf(self, CoverTreeNode node):
        """Remove and return *any* leaf from the subtree rooted at *node*.

        Updates ``num_descendants`` on the path.  Returns None if *node*
        itself is a leaf (nothing to remove).
        """
        cdef Py_ssize_t i, n = node._n_children()
        cdef CoverTreeNode child, leaf
        for i in range(n):
            child = node._child(i)
            if child._is_leaf():
                node.children.pop(i)
                node.num_descendants -= 1
                return child
        # No immediate leaf child → recurse into first child
        if n > 0:
            child = node._child(0)
            leaf = self._remove_leaf(child)
            if leaf is not None:
                node.num_descendants -= 1
            return leaf
        return None

    cdef void _raise_root(self, int target_level):
        """Raise the root's level to *target_level* by promoting leaves.

        Each step removes a leaf, makes it the new root at (old_level + 1),
        and attaches the old tree as a child.  Mirrors HLearn's
        ``raiseRootLevel``.
        """
        cdef CoverTreeNode leaf, new_root
        cdef double d
        while self.root.level < target_level:
            if self.root._is_leaf():
                self.root.level = target_level
                break
            leaf = self._remove_leaf(self.root)
            if leaf is None:
                self.root.level = target_level
                break
            d = self._dist(leaf.point_index, self.root.point_index)
            new_root = CoverTreeNode(leaf.point_index, self.root.level + 1)
            new_root.children = [self.root]
            new_root.num_descendants = self.root.num_descendants + 1
            new_root.max_dist = d + self.root.max_dist
            self.root.parent_dist = d
            self.root = new_root

    # ==================================================================
    #  Insertion  (simplified cover tree, optionally nearest-ancestor)
    # ==================================================================
    cpdef void insert(self, Py_ssize_t point_idx):
        """Insert data point *point_idx* into the tree."""
        self._is_dirty = True
        if self.root is None:
            self.root = CoverTreeNode(point_idx, 0)
            return

        cdef double dist = self._dist(point_idx, self.root.point_index)
        if dist == 0.0:
            return  # duplicate point at root

        cdef double covd = self._covdist(self.root)
        cdef CoverTreeNode new_root
        cdef int new_level

        if dist > covd:
            # Point outside root cover → raise then re-root
            new_level = self._lvl_up(dist)
            target = new_level - 1
            if target > self.root.level:
                self._raise_root(target)
            new_root = CoverTreeNode(point_idx, new_level)
            new_root.children = [self.root]
            new_root.num_descendants = self.root.num_descendants + 1
            new_root.max_dist = dist + self.root.max_dist
            self.root.parent_dist = dist
            self.root = new_root
        else:
            self._insert_under(self.root, point_idx, dist)

    cdef void _insert_under(self, CoverTreeNode node,
                            Py_ssize_t pt, double d_to_node):
        """Insert *pt* underneath *node*.

        Pre: d(pt, node) <= covdist(node).
        """
        cdef Py_ssize_t i, n = node._n_children()
        cdef CoverTreeNode child
        cdef double d_to_child, child_cov

        # --- find a covering child ---
        cdef double best_d = INFINITY
        cdef Py_ssize_t best_i = -1

        for i in range(n):
            child = node._child(i)
            d_to_child = self._dist(pt, child.point_index)
            child_cov = self._covdist(child)
            if d_to_child <= child_cov:
                if self._use_nearest_ancestor:
                    if d_to_child < best_d:
                        best_d = d_to_child
                        best_i = i
                else:
                    # Simplified: take the first covering child
                    self._insert_under(child, pt, d_to_child)
                    node.num_descendants += 1
                    if d_to_node > node.max_dist:
                        node.max_dist = d_to_node
                    return

        if self._use_nearest_ancestor and best_i >= 0:
            child = node._child(best_i)
            self._insert_under(child, pt, best_d)
            node.num_descendants += 1
            if d_to_node > node.max_dist:
                node.max_dist = d_to_node
            return

        # --- no covering child → add as new child ---
        cdef CoverTreeNode nc = CoverTreeNode(pt, node.level - 1)
        nc.parent_dist = d_to_node
        node.children.append(nc)
        node.num_descendants += 1
        if d_to_node > node.max_dist:
            node.max_dist = d_to_node

    # ==================================================================
    #  Nearest-neighbour (single query)
    # ==================================================================
    def find_nearest_neighbor(self, np.ndarray[double, ndim=1] query not None):
        """Return ``(index, distance)`` for the nearest neighbour of *query*."""
        if self.root is None:
            return -1, INFINITY
        cdef const double* qp = &query[0]
        cdef Py_ssize_t best_idx = self.root.point_index
        cdef double best_d = self._qdist(self.root.point_index, qp)
        self._nn(self.root, qp, best_d, &best_idx, &best_d)
        return best_idx, best_d

    cdef void _nn(self, CoverTreeNode node, const double* q,
                  double d_node, Py_ssize_t* bi, double* bd) noexcept:
        """Depth-first NN with pruning (Algorithm 1, Faster CoverTrees)."""
        if d_node < bd[0]:
            bd[0] = d_node
            bi[0] = node.point_index

        cdef Py_ssize_t n = node._n_children()
        if n == 0:
            return

        # --- compute child distances and sort ---
        cdef double  buf_d[STACK_BUF]
        cdef Py_ssize_t buf_o[STACK_BUF]
        cdef double* cd = buf_d
        cdef Py_ssize_t* co = buf_o
        cdef bint heap = False
        if n > STACK_BUF:
            cd = <double*>malloc(n * sizeof(double))
            co = <Py_ssize_t*>malloc(n * sizeof(Py_ssize_t))
            heap = True

        cdef Py_ssize_t i
        cdef CoverTreeNode ch
        for i in range(n):
            ch = node._child(i)
            cd[i] = self._qdist(ch.point_index, q)
            co[i] = i

        _isort(co, cd, n)

        # --- recurse with pruning ---
        cdef Py_ssize_t idx
        for i in range(n):
            idx = co[i]
            ch = node._child(idx)
            if bd[0] > cd[idx] - ch.max_dist:
                self._nn(ch, q, cd[idx], bi, bd)

        if heap:
            free(cd); free(co)

    # ==================================================================
    #  k-NN (single query)
    # ==================================================================
    def find_k_nearest_neighbors(self,
                                 np.ndarray[double, ndim=1] query not None,
                                 Py_ssize_t k=1):
        """Return ``(indices, distances)`` arrays of the *k* nearest neighbours."""
        if self.root is None or k <= 0:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)

        cdef const double* qp = &query[0]
        cdef double* hd = <double*>malloc(k * sizeof(double))
        cdef Py_ssize_t* hi = <Py_ssize_t*>malloc(k * sizeof(Py_ssize_t))
        cdef NeighborHeap H
        H.dists = hd; H.idxs = hi; H.size = 0; H.cap = k

        cdef double d0 = self._qdist(self.root.point_index, qp)
        self._knn(self.root, qp, d0, &H)

        # extract sorted
        cdef Py_ssize_t m = H.size
        cdef np.ndarray[double, ndim=1] out_d = np.empty(m, dtype=np.float64)
        cdef np.ndarray[np.intp_t, ndim=1] out_i = np.empty(m, dtype=np.intp)
        cdef Py_ssize_t j
        for j in range(m):
            out_d[j] = hd[j]; out_i[j] = hi[j]
        free(hd); free(hi)

        cdef np.ndarray[np.intp_t, ndim=1] si = np.argsort(out_d)
        return out_i[si], out_d[si]

    cdef void _knn(self, CoverTreeNode node, const double* q,
                   double d_node, NeighborHeap* H) noexcept:
        """Depth-first k-NN with heap pruning."""
        _hpush(H, d_node, node.point_index)

        cdef Py_ssize_t n = node._n_children()
        if n == 0:
            return

        cdef double  buf_d[STACK_BUF]
        cdef Py_ssize_t buf_o[STACK_BUF]
        cdef double* cd = buf_d
        cdef Py_ssize_t* co = buf_o
        cdef bint ha = False
        if n > STACK_BUF:
            cd = <double*>malloc(n * sizeof(double))
            co = <Py_ssize_t*>malloc(n * sizeof(Py_ssize_t))
            ha = True

        cdef Py_ssize_t i, idx
        cdef CoverTreeNode ch
        for i in range(n):
            ch = node._child(i)
            cd[i] = self._qdist(ch.point_index, q)
            co[i] = i
        _isort(co, cd, n)

        for i in range(n):
            idx = co[i]
            ch = node._child(idx)
            if _hmax(H) > cd[idx] - ch.max_dist:
                self._knn(ch, q, cd[idx], H)

        if ha:
            free(cd); free(co)

    # ==================================================================
    #  Range search
    # ==================================================================
    def find_within_range(self,
                          np.ndarray[double, ndim=1] query not None,
                          double radius):
        """Return ``(indices, distances)`` of all points within *radius*."""
        if self.root is None:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)
        cdef const double* qp = &query[0]
        cdef list ri = [], rd = []
        cdef double d0 = self._qdist(self.root.point_index, qp)
        self._range(self.root, qp, d0, radius, ri, rd)
        return np.asarray(ri, dtype=np.intp), np.asarray(rd, dtype=np.float64)

    cdef void _range(self, CoverTreeNode node, const double* q,
                     double d_node, double r, list ri, list rd) noexcept:
        if d_node <= r:
            ri.append(node.point_index)
            rd.append(d_node)

        cdef Py_ssize_t i, n = node._n_children()
        cdef CoverTreeNode ch
        cdef double dc
        for i in range(n):
            ch = node._child(i)
            dc = self._qdist(ch.point_index, q)
            if dc - ch.max_dist <= r:
                self._range(ch, q, dc, r, ri, rd)

    # ==================================================================
    #  Removal
    # ==================================================================
    cpdef bint remove(self, Py_ssize_t point_idx):
        """Remove the point at *point_idx*.  Returns True on success."""
        self._is_dirty = True
        if self.root is None:
            return False
        if self.root.point_index == point_idx:
            return self._remove_root()
        return self._remove_rec(self.root, point_idx)

    cdef bint _remove_root(self):
        cdef Py_ssize_t n = self.root._n_children()
        if n == 0:
            self.root = None
            return True
        # Promote first child to root; re-insert others
        cdef CoverTreeNode new_root = self.root._child(0)
        cdef list orphans = []
        cdef Py_ssize_t i
        for i in range(1, n):
            self._collect(self.root._child(i), orphans)
        new_root.level = self.root.level
        self.root = new_root
        self._restat(self.root)
        for i in range(len(orphans)):
            self.insert(<Py_ssize_t>orphans[i])
        return True

    cdef bint _remove_rec(self, CoverTreeNode parent, Py_ssize_t pt):
        cdef Py_ssize_t i, j, n = parent._n_children()
        cdef CoverTreeNode child
        cdef list orphans
        for i in range(n):
            child = parent._child(i)
            if child.point_index == pt:
                parent.children.pop(i)
                orphans = []
                for j in range(child._n_children()):
                    self._collect(child._child(j), orphans)
                parent.num_descendants -= child.num_descendants
                self._recalc_max(parent)
                for j in range(len(orphans)):
                    self.insert(<Py_ssize_t>orphans[j])
                return True
            # Could descendant contain pt?
            if self._dist(pt, child.point_index) <= child.max_dist + self._covdist(child):
                if self._remove_rec(child, pt):
                    parent.num_descendants -= 1
                    self._recalc_max(parent)
                    return True
        return False

    cdef void _collect(self, CoverTreeNode node, list out):
        """Collect all point indices in a subtree."""
        out.append(node.point_index)
        cdef Py_ssize_t i
        for i in range(node._n_children()):
            self._collect(node._child(i), out)

    cdef object _flatten(self):
        if not self._is_dirty and self._flat_cache is not None:
            return self._flat_cache
            
        cdef list C = [], R = [], cst = [], cnm = [], cval = []
        cdef list dst = [], den = [], ndc = [], subpts = [], lv = []

        def build(CoverTreeNode nd):
            cdef Py_ssize_t e = len(C)
            C.append(nd.point_index)
            R.append(nd.max_dist)
            lv.append(nd.level)
            cst.append(0)
            cnm.append(0)
            dst.append(0)
            den.append(0)
            ndc.append(0)
            cdef Py_ssize_t ds = len(subpts)
            subpts.append(nd.point_index)
            cdef list ch = []
            cdef CoverTreeNode c
            for i in range(nd._n_children()):
                c = nd._child(i)
                ch.append(build(c))
            cdef Py_ssize_t de = len(subpts)
            dst[e] = ds
            den[e] = de
            ndc[e] = de - ds
            cst[e] = len(cval)
            cnm[e] = len(ch)
            cval.extend(ch)
            return e

        cdef Py_ssize_t rootE = build(self.root)
        self._flat_cache = (rootE,
                np.array(C, dtype=np.intp), np.array(R, dtype=np.float64),
                np.array(cst, dtype=np.intp), np.array(cnm, dtype=np.intp),
                np.array(cval, dtype=np.intp) if cval else np.zeros(1, dtype=np.intp),
                np.array(dst, dtype=np.intp), np.array(den, dtype=np.intp),
                np.array(ndc, dtype=np.intp), np.array(subpts, dtype=np.intp),
                np.array(lv, dtype=np.intp))
        self._is_dirty = False
        return self._flat_cache

    # ==================================================================
    #  All-NN  (batch: one NN per dataset point, excluding self)
    # ==================================================================
    def find_all_nearest_neighbors(self, str algorithm="single_tree"):
        """Return ``(indices, distances)`` arrays of shape ``(n,)``."""
        cdef Py_ssize_t n = self.n_samples
        cdef np.ndarray[np.intp_t, ndim=1] oi = np.empty(n, dtype=np.intp)
        cdef np.ndarray[double, ndim=1]    od = np.full(n, INFINITY,
                                                         dtype=np.float64)
        cdef Py_ssize_t i
        cdef Py_ssize_t bi
        cdef double bd, d0
        cdef const double* qp

        if algorithm == "single_tree":
            for i in range(n):
                qp = &self._data[i, 0]
                bi = -1; bd = INFINITY
                d0 = self._qdist(self.root.point_index, qp)
                self._nn_ex(self.root, qp, i, d0, &bi, &bd)
                oi[i] = bi; od[i] = bd
        elif algorithm == "dual_tree":
            knn_i, knn_d = self.find_all_k_nearest_neighbors(1, algorithm="dual_tree")
            return knn_i[:, 0], knn_d[:, 0]
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
            
        return oi, od

    cdef void _nn_ex(self, CoverTreeNode node, const double* q,
                     Py_ssize_t ex, double d_node,
                     Py_ssize_t* bi, double* bd) noexcept:
        """NN search excluding point *ex*."""
        if node.point_index != ex and d_node < bd[0]:
            bd[0] = d_node; bi[0] = node.point_index

        cdef Py_ssize_t n = node._n_children()
        if n == 0:
            return

        cdef double  buf_d[STACK_BUF]
        cdef Py_ssize_t buf_o[STACK_BUF]
        cdef double* cd = buf_d
        cdef Py_ssize_t* co = buf_o
        cdef bint ha = False
        if n > STACK_BUF:
            cd = <double*>malloc(n * sizeof(double))
            co = <Py_ssize_t*>malloc(n * sizeof(Py_ssize_t))
            ha = True

        cdef Py_ssize_t i, idx
        cdef CoverTreeNode ch
        for i in range(n):
            ch = node._child(i)
            cd[i] = self._qdist(ch.point_index, q)
            co[i] = i
        _isort(co, cd, n)

        for i in range(n):
            idx = co[i]
            ch = node._child(idx)
            if bd[0] > cd[idx] - ch.max_dist:
                self._nn_ex(ch, q, ex, cd[idx], bi, bd)

        if ha:
            free(cd); free(co)

    # ==================================================================
    #  All-kNN  (batch)
    # ==================================================================
    def find_all_k_nearest_neighbors(self, Py_ssize_t k=1, str algorithm="single_tree"):
        """Return ``(indices, distances)`` arrays of shape ``(n, k)``."""
        cdef Py_ssize_t n = self.n_samples
        cdef np.ndarray[np.intp_t, ndim=2] oi = np.full((n, k), -1,
                                                          dtype=np.intp)
        cdef np.ndarray[double, ndim=2]    od = np.full((n, k), INFINITY,
                                                         dtype=np.float64)
        cdef double* hd = NULL
        cdef Py_ssize_t* hi = NULL
        cdef NeighborHeap H
        cdef Py_ssize_t i, j, m
        cdef double td
        cdef Py_ssize_t ti, jj
        cdef const double* qp
        cdef double d0
        
        # dual tree support arrays
        cdef Py_ssize_t* hs = NULL

        # small scratch for final sort (only used in single_tree)
        cdef ChildData* final_sort_buf = NULL
        
        # dual tree vars
        cdef tuple flat_res
        cdef Py_ssize_t re
        cdef np.ndarray[np.intp_t] a1, a3, a4, a5, a6, a7, a8, a9, a10
        cdef np.ndarray[double] a2
        cdef Ctx x

        if algorithm == "single_tree":
            hd = <double*>malloc(k * sizeof(double))
            hi = <Py_ssize_t*>malloc(k * sizeof(Py_ssize_t))
            final_sort_buf = <ChildData*>malloc(k * sizeof(ChildData))
            for i in range(n):
                qp = &self._data[i, 0]
                H.dists = hd; H.idxs = hi; H.size = 0; H.cap = k
                d0 = self._qdist(self.root.point_index, qp)
                self._knn_ex(self.root, qp, i, d0, &H)

                m = H.size
                if m == 0:
                    continue
                for j in range(m):
                    final_sort_buf[j].d = hd[j]
                    final_sort_buf[j].idx = hi[j]
                
                std_sort(final_sort_buf, final_sort_buf + m)
                
                for j in range(min(k, m)):
                    od[i, j] = final_sort_buf[j].d
                    oi[i, j] = final_sort_buf[j].idx
            free(hd); free(hi); free(final_sort_buf)

        elif algorithm == "dual_tree":
            flat_res = self._flatten()
            re = flat_res[0]
            a1 = flat_res[1]
            a2 = flat_res[2]
            a3 = flat_res[3]
            a4 = flat_res[4]
            a5 = flat_res[5]
            a6 = flat_res[6]
            a7 = flat_res[7]
            a8 = flat_res[8]
            a9 = flat_res[9]
            a10 = flat_res[10]

            x.data = self._data_ptr
            x.nfeat = self.n_features
            x.C = <Py_ssize_t*> &a1[0]; x.R = &a2[0]
            x.cstart = <Py_ssize_t*> &a3[0]; x.cnum = <Py_ssize_t*> &a4[0]; x.cval = <Py_ssize_t*> &a5[0]
            x.dstart = <Py_ssize_t*> &a6[0]; x.dend = <Py_ssize_t*> &a7[0]; x.ndc = <Py_ssize_t*> &a8[0]
            x.subpts = <Py_ssize_t*> &a9[0]; x.lvl = <Py_ssize_t*> &a10[0]

            
            hd = <double*>malloc(n * k * sizeof(double))
            hi = <Py_ssize_t*>malloc(n * k * sizeof(Py_ssize_t))
            hs = <Py_ssize_t*>malloc(n * sizeof(Py_ssize_t))
            for i in range(n):
                hs[i] = 0
            
            x.hd = hd
            x.hi = hi
            x.hs = hs
            x.k = k
                
            if self._metric_id == 0:
                _dt_knn_free_eucl(&x, re, re, False, False, 0.0)
            elif self._metric_id == 1:
                _dt_knn_free_manh(&x, re, re, False, False, 0.0)
            else:
                _dt_knn_free_cheb(&x, re, re, False, False, 0.0)
            
            for i in range(n):
                m = hs[i]
                if m == 0:
                    continue

                for j in range(1, m):
                    td = hd[i * k + j]
                    ti = hi[i * k + j]
                    jj = j
                    while jj > 0 and hd[i * k + jj - 1] > td:
                        hd[i * k + jj] = hd[i * k + jj - 1]
                        hi[i * k + jj] = hi[i * k + jj - 1]
                        jj -= 1
                    hd[i * k + jj] = td
                    hi[i * k + jj] = ti
                
                for j in range(min(k, m)):
                    od[i, j] = hd[i * k + j]
                    oi[i, j] = hi[i * k + j]
                    
            free(hd); free(hi); free(hs)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        return oi, od

    cdef void _knn_ex(self, CoverTreeNode node, const double* q,
                      Py_ssize_t ex, double d_node, NeighborHeap* H) noexcept:
        """k-NN excluding point *ex*."""
        if node.point_index != ex:
            _hpush(H, d_node, node.point_index)

        cdef Py_ssize_t n = node._n_children()
        if n == 0:
            return

        cdef double  buf_d[STACK_BUF]
        cdef Py_ssize_t buf_o[STACK_BUF]
        cdef double* cd = buf_d
        cdef Py_ssize_t* co = buf_o
        cdef bint ha = False
        if n > STACK_BUF:
            cd = <double*>malloc(n * sizeof(double))
            co = <Py_ssize_t*>malloc(n * sizeof(Py_ssize_t))
            ha = True

        cdef Py_ssize_t i, idx
        cdef CoverTreeNode ch
        for i in range(n):
            ch = node._child(i)
            cd[i] = self._qdist(ch.point_index, q)
            co[i] = i
        _isort(co, cd, n)

        for i in range(n):
            idx = co[i]
            ch = node._child(idx)
            if _hmax(H) > cd[idx] - ch.max_dist:
                self._knn_ex(ch, q, ex, cd[idx], H)

        if ha:
            free(cd); free(co)


    def find_all_within_range(self, double radius, str algorithm="single_tree"):
        """
        Find all points within a given radius for all points in the tree.
        algorithm: "single_tree" or "dual_tree"
        Returns: list of (indices, distances) arrays.
        """
        cdef list all_ri = [[] for _ in range(self.n_samples)]
        cdef list all_rd = [[] for _ in range(self.n_samples)]
        cdef Py_ssize_t i
        cdef double d0
        cdef Ctx x

        if algorithm == "single_tree":
            for i in range(self.n_samples):
                self._range(self.root, &self._data[i, 0], 
                            self._qdist(self.root.point_index, &self._data[i, 0]), 
                            radius, all_ri[i], all_rd[i])
        elif algorithm == "dual_tree":
            x.data = self._data_ptr
            x.nfeat = self.n_features

            if self._metric_id == 0:
                _dt_range_free_eucl(&x, self.root, self.root, False, False, 0.0, radius, all_ri, all_rd)
            elif self._metric_id == 1:
                _dt_range_free_manh(&x, self.root, self.root, False, False, 0.0, radius, all_ri, all_rd)
            else:
                _dt_range_free_cheb(&x, self.root, self.root, False, False, 0.0, radius, all_ri, all_rd)
        else:
            raise ValueError("Unknown algorithm")
            
        for i in range(self.n_samples):
            all_ri[i] = np.array(all_ri[i], dtype=np.intp)
            all_rd[i] = np.array(all_rd[i], dtype=np.float64)
            
        return all_ri, all_rd


    # ==================================================================
    #  Post-construction optimisations
    # ==================================================================
    cpdef void tighten_max_dist(self):
        """Tighten ``max_dist`` bounds bottom-up (triangle-inequality bound)."""
        if self.root is not None:
            self._tight(self.root)

    cdef double _tight(self, CoverTreeNode node):
        if node._is_leaf():
            node.max_dist = 0.0
            return 0.0
        cdef Py_ssize_t i, n = node._n_children()
        cdef CoverTreeNode ch
        cdef double d, md = 0.0
        for i in range(n):
            ch = node._child(i)
            self._tight(ch)
            d = self._dist(node.point_index, ch.point_index)
            ch.parent_dist = d
            d += ch.max_dist          # triangle-inequality upper bound
            if d > md:
                md = d
        node.max_dist = md
        return md

    cpdef void sort_children(self):
        """Sort every node's children by distance to parent (ascending)."""
        if self.root is not None:
            self._sortch(self.root)

    cdef void _sortch(self, CoverTreeNode node):
        if node._is_leaf():
            return
        cdef Py_ssize_t i, n = node._n_children()
        cdef CoverTreeNode ch
        for i in range(n):
            ch = node._child(i)
            ch.parent_dist = self._dist(node.point_index, ch.point_index)
        node.children.sort(key=_pdist_key)
        for i in range(node._n_children()):
            self._sortch(node._child(i))

    cpdef void adopt_nodes(self):
        """Uncle-adoption: move nephews to closer uncles (optional rebalance)."""
        if self.root is not None:
            self._adopt(self.root)

    cdef void _adopt(self, CoverTreeNode node):
        cdef Py_ssize_t n = node._n_children()
        if n <= 1:
            if n == 1:
                self._adopt(node._child(0))
            return
        cdef Py_ssize_t i, j, k
        cdef CoverTreeNode uncle, sib, gc
        cdef double du, ds
        cdef list moves
        cdef bint changed = True
        while changed:
            changed = False
            n = node._n_children()
            for i in range(n):
                uncle = node._child(i)
                for j in range(n):
                    if i == j:
                        continue
                    sib = node._child(j)
                    moves = []
                    for k in range(sib._n_children()):
                        gc = sib._child(k)
                        du = self._dist(uncle.point_index, gc.point_index)
                        ds = self._dist(sib.point_index, gc.point_index)
                        if du < ds and du <= self._covdist(uncle):
                            moves.append(k)
                    if moves:
                        changed = True
                        moves.sort(reverse=True)
                        for k in range(len(moves)):
                            gc = <CoverTreeNode>sib.children.pop(moves[k])
                            uncle.children.append(gc)
                            uncle.num_descendants += gc.num_descendants
                            sib.num_descendants -= gc.num_descendants
                        self._recalc_max(uncle)
                        self._recalc_max(sib)
        for i in range(node._n_children()):
            self._adopt(node._child(i))

    # ==================================================================
    #  Internal stat helpers
    # ==================================================================
    cdef void _recalc_max(self, CoverTreeNode node):
        cdef double md = 0.0, d
        cdef Py_ssize_t i
        cdef CoverTreeNode ch
        for i in range(node._n_children()):
            ch = node._child(i)
            d = self._dist(node.point_index, ch.point_index) + ch.max_dist
            if d > md:
                md = d
        node.max_dist = md

    cdef void _restat(self, CoverTreeNode node):
        """Recompute num_descendants and max_dist for the whole subtree."""
        cdef Py_ssize_t i
        cdef CoverTreeNode ch
        cdef double d
        node.num_descendants = 1
        node.max_dist = 0.0
        for i in range(node._n_children()):
            ch = node._child(i)
            self._restat(ch)
            node.num_descendants += ch.num_descendants
            d = self._dist(node.point_index, ch.point_index) + ch.max_dist
            if d > node.max_dist:
                node.max_dist = d

    # ==================================================================
    #  Traversal utilities
    # ==================================================================
    def depth_first(self):
        """Yield ``(node, depth)`` in DFS order."""
        if self.root is None:
            return
        cdef list stack = [(self.root, 0)]
        cdef CoverTreeNode nd
        cdef int dep
        cdef Py_ssize_t i
        while stack:
            nd, dep = stack.pop()
            yield nd, dep
            # push children in reverse so left-most is visited first
            for i in range(nd._n_children() - 1, -1, -1):
                stack.append((nd._child(i), dep + 1))

    def breadth_first(self):
        """Yield ``(node, depth)`` in BFS order."""
        if self.root is None:
            return
        from collections import deque
        cdef object q = deque()
        q.append((self.root, 0))
        cdef CoverTreeNode nd
        cdef int dep
        cdef Py_ssize_t i
        while q:
            nd, dep = q.popleft()
            yield nd, dep
            for i in range(nd._n_children()):
                q.append((nd._child(i), dep + 1))

    def get_all_point_indices(self):
        """Return all point indices in the tree as a NumPy array."""
        if self.root is None:
            return np.empty(0, dtype=np.intp)
        cdef list pts = []
        self._collect(self.root, pts)
        return np.asarray(pts, dtype=np.intp)

    # ==================================================================
    #  Properties / stats
    # ==================================================================
    @property
    def tree_depth(self):
        if self.root is None:
            return 0
        return self._depth(self.root)

    cdef int _depth(self, CoverTreeNode node):
        cdef int mx = 0, d
        cdef Py_ssize_t i
        for i in range(node._n_children()):
            d = self._depth(node._child(i))
            if d > mx:
                mx = d
        return mx + 1

    @property
    def n_nodes(self):
        if self.root is None:
            return 0
        return self.root.num_descendants

    def tree_stats(self):
        """Return a dict of tree statistics."""
        if self.root is None:
            return {"n_nodes": 0, "depth": 0}
        cdef int min_lv = self.root.level, max_lv = self.root.level
        cdef int n_leaves = 0, n_internal = 0, tot_ch = 0
        cdef CoverTreeNode nd
        for nd, _ in self.depth_first():
            if nd.level < min_lv:
                min_lv = nd.level
            if nd.level > max_lv:
                max_lv = nd.level
            if nd._is_leaf():
                n_leaves += 1
            else:
                n_internal += 1
                tot_ch += nd._n_children()
        return {
            "n_nodes": self.root.num_descendants,
            "depth": self.tree_depth,
            "root_level": self.root.level,
            "min_level": min_lv,
            "max_level": max_lv,
            "n_leaves": n_leaves,
            "n_internal": n_internal,
            "avg_children": tot_ch / max(n_internal, 1),
            "max_dist_root": self.root.max_dist,
            "distance_computations": self.distance_computations,
        }

    # ==================================================================
    #  build  (class method)
    # ==================================================================
    @classmethod
    def build(cls, np.ndarray data not None, str metric="euclidean",
              double base=1.3, bint use_nearest_ancestor=True,
              bint shuffle=True, unsigned int random_state=42):
        """Construct a cover tree from *data*.

        Parameters
        ----------
        data : ndarray (n, d)
        metric : 'euclidean' | 'manhattan' | 'chebyshev'
        base : float (default 1.3)
        use_nearest_ancestor : bool (default True)
        shuffle : bool — randomise insertion order (recommended)
        random_state : int

        Returns
        -------
        CoverTree
        """
        cdef np.ndarray[double, ndim=2] d2
        if data.ndim == 1:
            d2 = np.ascontiguousarray(data.reshape(1, -1), dtype=np.float64)
        else:
            d2 = np.ascontiguousarray(data, dtype=np.float64)
        cdef Py_ssize_t n = d2.shape[0]
        if n == 0:
            return cls(d2, metric, base, use_nearest_ancestor)

        cdef CoverTree tree = cls(d2, metric, base, use_nearest_ancestor)
        cdef np.ndarray[np.intp_t, ndim=1] order
        if shuffle:
            rng = np.random.RandomState(random_state)
            order = rng.permutation(n).astype(np.intp)
        else:
            order = np.arange(n, dtype=np.intp)

        cdef Py_ssize_t i
        for i in range(n):
            tree.insert(order[i])

        tree.tighten_max_dist()
        tree.sort_children()
        return tree

    # ==================================================================
    #  Pretty-print
    # ==================================================================
    def __repr__(self):
        return (f"CoverTree(n={self.n_samples}, d={self.n_features}, "
                f"base={self.base}, metric='{self.metric}', "
                f"nodes={self.n_nodes}, depth={self.tree_depth})")

    def print_tree(self, int max_depth=-1):
        """Print a visual representation (for debugging)."""
        if self.root is None:
            print("(empty)")
            return
        self._pt(self.root, 0, max_depth)

    cdef void _pt(self, CoverTreeNode nd, int dep, int mx):
        if 0 <= mx < dep:
            return
        cdef str pre = "  " * dep + ("├─" if dep else "")
        print(f"{pre}[L{nd.level}] idx={nd.point_index} "
              f"md={nd.max_dist:.3f} desc={nd.num_descendants}")
        cdef Py_ssize_t i
        for i in range(nd._n_children()):
            self._pt(nd._child(i), dep + 1, mx)


# ===================================================================
# Helper used as sort key  (module-level so it's picklable)
# ===================================================================
def _pdist_key(CoverTreeNode nd):
    return nd.parent_dist


cdef void _dt_knn_free_eucl(Ctx* x, Py_ssize_t nq, Py_ssize_t nr, 
                       bint q_only, bint r_only, double dpiv) noexcept nogil:
    cdef double q_max = 0.0 if q_only else x.R[nq]
    cdef double r_max = 0.0 if r_only else x.R[nr]
    
    cdef double dmin = dpiv - q_max - r_max
    if dmin < 0.0: 
        dmin = 0.0
    
    cdef Py_ssize_t pq = x.C[nq]
    cdef double b_nq = _flat_kth(x, pq) + q_max
    cdef double b_exact, v
    cdef Py_ssize_t i
    cdef const double* qp
    
    if not q_only and x.ndc[nq] <= 64:
        b_exact = 0.0
        for i in range(x.dstart[nq], x.dend[nq]):
            v = _flat_kth(x, x.subpts[i])
            if v > b_exact:
                b_exact = v
                #if b_exact >= b_nq:
                #    break
        if b_exact < b_nq:
            b_nq = b_exact
            
    if dmin > b_nq:
        return
        
    cdef bint q_has_children = (not q_only) and (x.cnum[nq] > 0)
    cdef bint r_has_children = (not r_only) and (x.cnum[nr] > 0)
    
    if not q_has_children and not r_has_children:
        if pq != x.C[nr]:
            _flat_push(x.hd + pq * x.k, x.hi + pq * x.k, &x.hs[pq], x.k, dpiv, x.C[nr])
        return
        
    cdef bint descend_r
    if not q_has_children:
        descend_r = True
    elif not r_has_children:
        descend_r = False
    elif x.lvl[nq] > x.lvl[nr]:
        descend_r = False
    elif x.lvl[nr] > x.lvl[nq]:
        descend_r = True
    else:
        descend_r = (r_max > q_max)
        
    cdef Py_ssize_t n, ce
    cdef ChildData cebuf[128]
    cdef ChildData* cd = cebuf
    cdef bint alloc = False
    
    if descend_r:
        _dt_knn_free_eucl(x, nq, nr, q_only, True, dpiv)
        n = x.cnum[nr]
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            qp = x.data + pq * x.nfeat
            for i in range(n):
                ce = x.cval[x.cstart[nr] + i]
                cd[i].dpiv = _euclidean_c(qp, (x.data + (x.C[ce]) * x.nfeat), x.nfeat)
                cd[i].d = cd[i].dpiv - q_max - x.R[ce]
                cd[i].idx = ce
            std_sort(cd, cd + n)
            for i in range(n):
                _dt_knn_free_eucl(x, nq, cd[i].idx, q_only, False, cd[i].dpiv)
    else:
        _dt_knn_free_eucl(x, nq, nr, True, r_only, dpiv)
        n = x.cnum[nq]
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            qp = x.data + x.C[nr] * x.nfeat
            for i in range(n):
                ce = x.cval[x.cstart[nq] + i]
                cd[i].dpiv = _euclidean_c((x.data + (x.C[ce]) * x.nfeat), qp, x.nfeat)
                cd[i].d = cd[i].dpiv - x.R[ce] - r_max
                cd[i].idx = ce
            std_sort(cd, cd + n)
            for i in range(n):
                _dt_knn_free_eucl(x, cd[i].idx, nr, False, r_only, cd[i].dpiv)
                
    if alloc:
        free(cd)



cdef void _dt_knn_free_manh(Ctx* x, Py_ssize_t nq, Py_ssize_t nr, 
                       bint q_only, bint r_only, double dpiv) noexcept nogil:
    cdef double q_max = 0.0 if q_only else x.R[nq]
    cdef double r_max = 0.0 if r_only else x.R[nr]
    
    cdef double dmin = dpiv - q_max - r_max
    if dmin < 0.0: 
        dmin = 0.0
    
    cdef Py_ssize_t pq = x.C[nq]
    cdef double b_nq = _flat_kth(x, pq) + q_max
    cdef double b_exact, v
    cdef Py_ssize_t i
    cdef const double* qp
    
    if not q_only and x.ndc[nq] <= 64:
        b_exact = 0.0
        for i in range(x.dstart[nq], x.dend[nq]):
            v = _flat_kth(x, x.subpts[i])
            if v > b_exact:
                b_exact = v
                #if b_exact >= b_nq:
                #    break
        if b_exact < b_nq:
            b_nq = b_exact
            
    if dmin > b_nq:
        return
        
    cdef bint q_has_children = (not q_only) and (x.cnum[nq] > 0)
    cdef bint r_has_children = (not r_only) and (x.cnum[nr] > 0)
    
    if not q_has_children and not r_has_children:
        if pq != x.C[nr]:
            _flat_push(x.hd + pq * x.k, x.hi + pq * x.k, &x.hs[pq], x.k, dpiv, x.C[nr])
        return
        
    cdef bint descend_r
    if not q_has_children:
        descend_r = True
    elif not r_has_children:
        descend_r = False
    elif x.lvl[nq] > x.lvl[nr]:
        descend_r = False
    elif x.lvl[nr] > x.lvl[nq]:
        descend_r = True
    else:
        descend_r = (r_max > q_max)
        
    cdef Py_ssize_t n, ce
    cdef ChildData cebuf[128]
    cdef ChildData* cd = cebuf
    cdef bint alloc = False
    
    if descend_r:
        _dt_knn_free_manh(x, nq, nr, q_only, True, dpiv)
        n = x.cnum[nr]
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            qp = x.data + pq * x.nfeat
            for i in range(n):
                ce = x.cval[x.cstart[nr] + i]
                cd[i].dpiv = _manhattan_c(qp, (x.data + (x.C[ce]) * x.nfeat), x.nfeat)
                cd[i].d = cd[i].dpiv - q_max - x.R[ce]
                cd[i].idx = ce
            std_sort(cd, cd + n)
            for i in range(n):
                _dt_knn_free_manh(x, nq, cd[i].idx, q_only, False, cd[i].dpiv)
    else:
        _dt_knn_free_manh(x, nq, nr, True, r_only, dpiv)
        n = x.cnum[nq]
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            qp = x.data + x.C[nr] * x.nfeat
            for i in range(n):
                ce = x.cval[x.cstart[nq] + i]
                cd[i].dpiv = _manhattan_c((x.data + (x.C[ce]) * x.nfeat), qp, x.nfeat)
                cd[i].d = cd[i].dpiv - x.R[ce] - r_max
                cd[i].idx = ce
            std_sort(cd, cd + n)
            for i in range(n):
                _dt_knn_free_manh(x, cd[i].idx, nr, False, r_only, cd[i].dpiv)
                
    if alloc:
        free(cd)



cdef void _dt_knn_free_cheb(Ctx* x, Py_ssize_t nq, Py_ssize_t nr, 
                       bint q_only, bint r_only, double dpiv) noexcept nogil:
    cdef double q_max = 0.0 if q_only else x.R[nq]
    cdef double r_max = 0.0 if r_only else x.R[nr]
    
    cdef double dmin = dpiv - q_max - r_max
    if dmin < 0.0: 
        dmin = 0.0
    
    cdef Py_ssize_t pq = x.C[nq]
    cdef double b_nq = _flat_kth(x, pq) + q_max
    cdef double b_exact, v
    cdef Py_ssize_t i
    cdef const double* qp
    
    if not q_only and x.ndc[nq] <= 64:
        b_exact = 0.0
        for i in range(x.dstart[nq], x.dend[nq]):
            v = _flat_kth(x, x.subpts[i])
            if v > b_exact:
                b_exact = v
                #if b_exact >= b_nq:
                #    break
        if b_exact < b_nq:
            b_nq = b_exact
            
    if dmin > b_nq:
        return
        
    cdef bint q_has_children = (not q_only) and (x.cnum[nq] > 0)
    cdef bint r_has_children = (not r_only) and (x.cnum[nr] > 0)
    
    if not q_has_children and not r_has_children:
        if pq != x.C[nr]:
            _flat_push(x.hd + pq * x.k, x.hi + pq * x.k, &x.hs[pq], x.k, dpiv, x.C[nr])
        return
        
    cdef bint descend_r
    if not q_has_children:
        descend_r = True
    elif not r_has_children:
        descend_r = False
    elif x.lvl[nq] > x.lvl[nr]:
        descend_r = False
    elif x.lvl[nr] > x.lvl[nq]:
        descend_r = True
    else:
        descend_r = (r_max > q_max)
        
    cdef Py_ssize_t n, ce
    cdef ChildData cebuf[128]
    cdef ChildData* cd = cebuf
    cdef bint alloc = False
    
    if descend_r:
        _dt_knn_free_cheb(x, nq, nr, q_only, True, dpiv)
        n = x.cnum[nr]
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            qp = x.data + pq * x.nfeat
            for i in range(n):
                ce = x.cval[x.cstart[nr] + i]
                cd[i].dpiv = _chebyshev_c(qp, (x.data + (x.C[ce]) * x.nfeat), x.nfeat)
                cd[i].d = cd[i].dpiv - q_max - x.R[ce]
                cd[i].idx = ce
            std_sort(cd, cd + n)
            for i in range(n):
                _dt_knn_free_cheb(x, nq, cd[i].idx, q_only, False, cd[i].dpiv)
    else:
        _dt_knn_free_cheb(x, nq, nr, True, r_only, dpiv)
        n = x.cnum[nq]
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            qp = x.data + x.C[nr] * x.nfeat
            for i in range(n):
                ce = x.cval[x.cstart[nq] + i]
                cd[i].dpiv = _chebyshev_c((x.data + (x.C[ce]) * x.nfeat), qp, x.nfeat)
                cd[i].d = cd[i].dpiv - x.R[ce] - r_max
                cd[i].idx = ce
            std_sort(cd, cd + n)
            for i in range(n):
                _dt_knn_free_cheb(x, cd[i].idx, nr, False, r_only, cd[i].dpiv)
                
    if alloc:
        free(cd)



cdef void _dt_range_free_eucl(Ctx* x, CoverTreeNode nq, CoverTreeNode nr, 
                         bint q_only, bint r_only, double dpiv, double radius, 
                         list all_ri, list all_rd) noexcept:
    cdef double q_max = 0.0 if q_only else nq.max_dist
    cdef double r_max = 0.0 if r_only else nr.max_dist
    
    cdef double dmin = dpiv - q_max - r_max
    if dmin > radius:
        return
        
    cdef bint q_has_children = (not q_only) and (nq._n_children() > 0)
    cdef bint r_has_children = (not r_only) and (nr._n_children() > 0)
    
    if not q_has_children and not r_has_children:
        if dpiv <= radius:
            all_ri[nq.point_index].append(nr.point_index)
            all_rd[nq.point_index].append(dpiv)
        return

    cdef bint descend_r
    if not q_has_children:
        descend_r = True
    elif not r_has_children:
        descend_r = False
    elif nq.level > nr.level:
        descend_r = False
    elif nr.level > nq.level:
        descend_r = True
    else:
        descend_r = (r_max > q_max)
        
    cdef Py_ssize_t i, n
    cdef CoverTreeNode ch
    cdef ChildData cebuf[128]
    cdef ChildData* cd = cebuf
    cdef bint alloc = False

    if descend_r:
        _dt_range_free_eucl(x, nq, nr, q_only, True, dpiv, radius, all_ri, all_rd)
        n = nr._n_children()
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            for i in range(n):
                ch = <CoverTreeNode>nr.children[i]
                cd[i].dpiv = _euclidean_c((x.data + (nq.point_index) * x.nfeat), (x.data + (ch.point_index) * x.nfeat), x.nfeat)
                cd[i].d = cd[i].dpiv - q_max - ch.max_dist
                cd[i].idx = i
            std_sort(cd, cd + n)
            for i in range(n):
                ch = <CoverTreeNode>nr.children[cd[i].idx]
                _dt_range_free_eucl(x, nq, ch, q_only, False, cd[i].dpiv, radius, all_ri, all_rd)
    else:
        _dt_range_free_eucl(x, nq, nr, True, r_only, dpiv, radius, all_ri, all_rd)
        n = nq._n_children()
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            for i in range(n):
                ch = <CoverTreeNode>nq.children[i]
                cd[i].dpiv = _euclidean_c((x.data + (ch.point_index) * x.nfeat), (x.data + (nr.point_index) * x.nfeat), x.nfeat)
                cd[i].d = cd[i].dpiv - ch.max_dist - r_max
                cd[i].idx = i
            std_sort(cd, cd + n)
            for i in range(n):
                ch = <CoverTreeNode>nq.children[cd[i].idx]
                _dt_range_free_eucl(x, ch, nr, False, r_only, cd[i].dpiv, radius, all_ri, all_rd)
                
    if alloc:
        free(cd)


cdef void _dt_range_free_manh(Ctx* x, CoverTreeNode nq, CoverTreeNode nr, 
                         bint q_only, bint r_only, double dpiv, double radius, 
                         list all_ri, list all_rd) noexcept:
    cdef double q_max = 0.0 if q_only else nq.max_dist
    cdef double r_max = 0.0 if r_only else nr.max_dist
    
    cdef double dmin = dpiv - q_max - r_max
    if dmin > radius:
        return
        
    cdef bint q_has_children = (not q_only) and (nq._n_children() > 0)
    cdef bint r_has_children = (not r_only) and (nr._n_children() > 0)
    
    if not q_has_children and not r_has_children:
        if dpiv <= radius:
            all_ri[nq.point_index].append(nr.point_index)
            all_rd[nq.point_index].append(dpiv)
        return

    cdef bint descend_r
    if not q_has_children:
        descend_r = True
    elif not r_has_children:
        descend_r = False
    elif nq.level > nr.level:
        descend_r = False
    elif nr.level > nq.level:
        descend_r = True
    else:
        descend_r = (r_max > q_max)
        
    cdef Py_ssize_t i, n
    cdef CoverTreeNode ch
    cdef ChildData cebuf[128]
    cdef ChildData* cd = cebuf
    cdef bint alloc = False

    if descend_r:
        _dt_range_free_manh(x, nq, nr, q_only, True, dpiv, radius, all_ri, all_rd)
        n = nr._n_children()
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            for i in range(n):
                ch = <CoverTreeNode>nr.children[i]
                cd[i].dpiv = _manhattan_c((x.data + (nq.point_index) * x.nfeat), (x.data + (ch.point_index) * x.nfeat), x.nfeat)
                cd[i].d = cd[i].dpiv - q_max - ch.max_dist
                cd[i].idx = i
            std_sort(cd, cd + n)
            for i in range(n):
                ch = <CoverTreeNode>nr.children[cd[i].idx]
                _dt_range_free_manh(x, nq, ch, q_only, False, cd[i].dpiv, radius, all_ri, all_rd)
    else:
        _dt_range_free_manh(x, nq, nr, True, r_only, dpiv, radius, all_ri, all_rd)
        n = nq._n_children()
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            for i in range(n):
                ch = <CoverTreeNode>nq.children[i]
                cd[i].dpiv = _manhattan_c((x.data + (ch.point_index) * x.nfeat), (x.data + (nr.point_index) * x.nfeat), x.nfeat)
                cd[i].d = cd[i].dpiv - ch.max_dist - r_max
                cd[i].idx = i
            std_sort(cd, cd + n)
            for i in range(n):
                ch = <CoverTreeNode>nq.children[cd[i].idx]
                _dt_range_free_manh(x, ch, nr, False, r_only, cd[i].dpiv, radius, all_ri, all_rd)
                
    if alloc:
        free(cd)


cdef void _dt_range_free_cheb(Ctx* x, CoverTreeNode nq, CoverTreeNode nr, 
                         bint q_only, bint r_only, double dpiv, double radius, 
                         list all_ri, list all_rd) noexcept:
    cdef double q_max = 0.0 if q_only else nq.max_dist
    cdef double r_max = 0.0 if r_only else nr.max_dist
    
    cdef double dmin = dpiv - q_max - r_max
    if dmin > radius:
        return
        
    cdef bint q_has_children = (not q_only) and (nq._n_children() > 0)
    cdef bint r_has_children = (not r_only) and (nr._n_children() > 0)
    
    if not q_has_children and not r_has_children:
        if dpiv <= radius:
            all_ri[nq.point_index].append(nr.point_index)
            all_rd[nq.point_index].append(dpiv)
        return

    cdef bint descend_r
    if not q_has_children:
        descend_r = True
    elif not r_has_children:
        descend_r = False
    elif nq.level > nr.level:
        descend_r = False
    elif nr.level > nq.level:
        descend_r = True
    else:
        descend_r = (r_max > q_max)
        
    cdef Py_ssize_t i, n
    cdef CoverTreeNode ch
    cdef ChildData cebuf[128]
    cdef ChildData* cd = cebuf
    cdef bint alloc = False

    if descend_r:
        _dt_range_free_cheb(x, nq, nr, q_only, True, dpiv, radius, all_ri, all_rd)
        n = nr._n_children()
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            for i in range(n):
                ch = <CoverTreeNode>nr.children[i]
                cd[i].dpiv = _chebyshev_c((x.data + (nq.point_index) * x.nfeat), (x.data + (ch.point_index) * x.nfeat), x.nfeat)
                cd[i].d = cd[i].dpiv - q_max - ch.max_dist
                cd[i].idx = i
            std_sort(cd, cd + n)
            for i in range(n):
                ch = <CoverTreeNode>nr.children[cd[i].idx]
                _dt_range_free_cheb(x, nq, ch, q_only, False, cd[i].dpiv, radius, all_ri, all_rd)
    else:
        _dt_range_free_cheb(x, nq, nr, True, r_only, dpiv, radius, all_ri, all_rd)
        n = nq._n_children()
        if n > 0:
            if n > 128:
                cd = <ChildData*>malloc(n * sizeof(ChildData))
                alloc = True
            for i in range(n):
                ch = <CoverTreeNode>nq.children[i]
                cd[i].dpiv = _chebyshev_c((x.data + (ch.point_index) * x.nfeat), (x.data + (nr.point_index) * x.nfeat), x.nfeat)
                cd[i].d = cd[i].dpiv - ch.max_dist - r_max
                cd[i].idx = i
            std_sort(cd, cd + n)
            for i in range(n):
                ch = <CoverTreeNode>nq.children[cd[i].idx]
                _dt_range_free_cheb(x, ch, nr, False, r_only, cd[i].dpiv, radius, all_ri, all_rd)
                
    if alloc:
        free(cd)


