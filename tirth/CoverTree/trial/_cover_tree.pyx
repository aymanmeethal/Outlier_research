# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
# cython: language_level=3
# distutils: language = c++
"""
Optimized C++-backed Cover Tree implementation in Cython.
Uses global Best-First Search (BFS) for queries via std::priority_queue.
Keeps original invariants and interface compatible with Python and other Cython code.
"""

import numpy as np
cimport numpy as np
from libc.math cimport sqrt, log, ceil, floor, pow, fabs, INFINITY
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy
from libcpp.vector cimport vector
from libcpp.queue cimport priority_queue
from libcpp cimport bool
from libc.stdint cimport uintptr_t

np.import_array()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEF STACK_BUF = 64        # stack-allocated buffer for child sorting/distances

# ---------------------------------------------------------------------------
# C-level distance functions (pure C, nogil)
# ---------------------------------------------------------------------------
cdef inline double _euclidean_c(const double* a, const double* b,
                                Py_ssize_t dim) noexcept nogil:
    cdef double s = 0.0, diff
    cdef Py_ssize_t i
    for i in range(dim):
        diff = a[i] - b[i]
        s += diff * diff
    return sqrt(s)


cdef inline double _manhattan_c(const double* a, const double* b,
                                Py_ssize_t dim) noexcept nogil:
    cdef double s = 0.0
    cdef Py_ssize_t i
    for i in range(dim):
        s += fabs(a[i] - b[i])
    return s


cdef inline double _chebyshev_c(const double* a, const double* b,
                                Py_ssize_t dim) noexcept nogil:
    cdef double s = 0.0, diff
    cdef Py_ssize_t i
    for i in range(dim):
        diff = fabs(a[i] - b[i])
        if diff > s:
            s = diff
    return s


# ---------------------------------------------------------------------------
# Max-heap for k-NN (pure C, nogil)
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


# ===================================================================
#  CoverTreeNode
# ===================================================================
cdef class CoverTreeNode:
    """A wrapper class for CoverTreeNodeCpp pointers to maintain Python 
    and Cython compatibility.
    """
    def __init__(self, Py_ssize_t point_index, int level):
        self._node = new CoverTreeNodeCpp(point_index, level)
        self.point_index = point_index
        self.level = level
        self.children = []
        self.max_dist = 0.0
        self.num_descendants = 1
        self.parent_dist = 0.0

    cdef inline bint _is_leaf(self):
        return self._node.is_leaf() if self._node != NULL else True

    cdef inline Py_ssize_t _n_children(self):
        return self._node.n_children() if self._node != NULL else 0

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
    """Optimised cover tree for arbitrary metric spaces using C++ structures.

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
        self.n_samples = arr.shape[0]
        self.n_features = arr.shape[1]
        self.root = None
        self._root_cpp = NULL
        self._wrapper_cache = {}
        self._is_building = False
        self.base = base
        self._log_base = log(base)
        self._inv_log_base = 1.0 / self._log_base
        self.distance_computations = 0
        self._use_nearest_ancestor = use_nearest_ancestor
        self.metric = metric
        if metric == "euclidean":
            self._metric_id = 0
        elif metric == "manhattan":
            self._metric_id = 1
        elif metric == "chebyshev":
            self._metric_id = 2
        else:
            raise ValueError(f"Unsupported metric: {metric!r}")

    def __dealloc__(self):
        if self._root_cpp != NULL:
            del self._root_cpp
            self._root_cpp = NULL
        if self._wrapper_cache is not None:
            for val in self._wrapper_cache.values():
                if val is not None:
                    (<CoverTreeNode>val)._node = NULL

    # ==================================================================
    #  C++-to-Python Wrapper Logic
    # ==================================================================
    cdef CoverTreeNode _wrap_node(self, CoverTreeNodeCpp* ptr):
        if ptr == NULL:
            return None
        cdef uintptr_t addr = <uintptr_t>ptr
        if addr in self._wrapper_cache:
            return <CoverTreeNode>self._wrapper_cache[addr]
        
        cdef CoverTreeNode wrapper = CoverTreeNode.__new__(CoverTreeNode)
        self._wrapper_cache[addr] = wrapper
        
        wrapper._node = ptr
        wrapper.point_index = ptr.point_index
        wrapper.level = ptr.level
        wrapper.max_dist = ptr.max_dist
        wrapper.num_descendants = ptr.num_descendants
        wrapper.parent_dist = ptr.parent_dist
        
        cdef list py_children = []
        cdef Py_ssize_t i
        for i in range(ptr.children.size()):
            py_children.append(self._wrap_node(ptr.children[i]))
        wrapper.children = py_children
        return wrapper

    cdef void _update_wrapper_tree(self):
        self._wrapper_cache.clear()
        if self._root_cpp != NULL:
            self.root = self._wrap_node(self._root_cpp)
        else:
            self.root = None

    # ==================================================================
    #  Distance helpers (inline, C speed, nogil)
    # ==================================================================
    cdef inline double _dist(self, Py_ssize_t i, Py_ssize_t j) noexcept nogil:
        """Distance between data points i and j."""
        self.distance_computations += 1
        cdef const double* pi = &self._data[i, 0]
        cdef const double* pj = &self._data[j, 0]
        cdef Py_ssize_t d = self.n_features
        if self._metric_id == 0:
            return _euclidean_c(pi, pj, d)
        elif self._metric_id == 1:
            return _manhattan_c(pi, pj, d)
        else:
            return _chebyshev_c(pi, pj, d)

    cdef inline double _qdist(self, Py_ssize_t i, const double* q) noexcept nogil:
        """Distance from data point i to an external query vector q."""
        self.distance_computations += 1
        cdef const double* pi = &self._data[i, 0]
        cdef Py_ssize_t d = self.n_features
        if self._metric_id == 0:
            return _euclidean_c(pi, q, d)
        elif self._metric_id == 1:
            return _manhattan_c(pi, q, d)
        else:
            return _chebyshev_c(pi, q, d)

    # ==================================================================
    #  Level / distance helpers (nogil)
    # ==================================================================
    cdef inline double _covdist_cpp(self, CoverTreeNodeCpp* node) noexcept nogil:
        """Covering distance = base^level."""
        return pow(self.base, <double>node.level)

    cdef inline double _sepdist_cpp(self, CoverTreeNodeCpp* node) noexcept nogil:
        """Separation distance = base^(level-1)."""
        return pow(self.base, <double>(node.level - 1))

    cdef inline int _lvl_up(self, double dist) noexcept nogil:
        """Smallest level whose covdist >= dist  → ceil(log(dist)/log(base))."""
        if dist <= 0.0:
            return -2147483647
        return <int>ceil(log(dist) * self._inv_log_base)

    cdef inline int _lvl_down(self, double dist) noexcept nogil:
        """Largest level whose covdist <= dist  → floor(log(dist)/log(base))."""
        if dist <= 0.0:
            return -2147483647
        return <int>floor(log(dist) * self._inv_log_base)

    # ==================================================================
    #  Internal C++ tree manipulation
    # ==================================================================
    cdef CoverTreeNodeCpp* _remove_leaf_cpp(self, CoverTreeNodeCpp* node) noexcept nogil:
        cdef Py_ssize_t i, n = node.n_children()
        cdef CoverTreeNodeCpp *child, *leaf
        for i in range(n):
            child = node.child(i)
            if child.is_leaf():
                node.remove_child(i)
                node.num_descendants -= 1
                return child
        if n > 0:
            child = node.child(0)
            leaf = self._remove_leaf_cpp(child)
            if leaf != NULL:
                node.num_descendants -= 1
            return leaf
        return NULL

    cdef void _raise_root_cpp(self, int target_level) noexcept nogil:
        cdef CoverTreeNodeCpp *leaf, *new_root
        cdef double d
        while self._root_cpp.level < target_level:
            if self._root_cpp.is_leaf():
                self._root_cpp.level = target_level
                break
            leaf = self._remove_leaf_cpp(self._root_cpp)
            if leaf == NULL:
                self._root_cpp.level = target_level
                break
            d = self._dist(leaf.point_index, self._root_cpp.point_index)
            new_root = new CoverTreeNodeCpp(leaf.point_index, self._root_cpp.level + 1)
            new_root.append_child(self._root_cpp)
            new_root.num_descendants = self._root_cpp.num_descendants + 1
            new_root.max_dist = d + self._root_cpp.max_dist
            self._root_cpp.parent_dist = d
            self._root_cpp = new_root

    # ==================================================================
    #  Insertion
    # ==================================================================
    cpdef void insert(self, Py_ssize_t point_idx):
        """Insert data point *point_idx* into the tree."""
        if self._root_cpp == NULL:
            self._root_cpp = new CoverTreeNodeCpp(point_idx, 0)
            if not self._is_building:
                self._update_wrapper_tree()
            return

        cdef double dist = self._dist(point_idx, self._root_cpp.point_index)
        if dist == 0.0:
            return  # duplicate point at root

        cdef double covd = self._covdist_cpp(self._root_cpp)
        cdef CoverTreeNodeCpp* new_root
        cdef int new_level
        cdef int target

        if dist > covd:
            new_level = self._lvl_up(dist)
            target = new_level - 1
            if target > self._root_cpp.level:
                self._raise_root_cpp(target)
            new_root = new CoverTreeNodeCpp(point_idx, new_level)
            new_root.append_child(self._root_cpp)
            new_root.num_descendants = self._root_cpp.num_descendants + 1
            new_root.max_dist = dist + self._root_cpp.max_dist
            self._root_cpp.parent_dist = dist
            self._root_cpp = new_root
        else:
            self._insert_under_cpp(self._root_cpp, point_idx, dist)
            
        if not self._is_building:
            self._update_wrapper_tree()

    cdef void _insert_under_cpp(self, CoverTreeNodeCpp* node,
                                Py_ssize_t pt, double d_to_node) noexcept nogil:
        cdef Py_ssize_t i, n = node.n_children()
        cdef CoverTreeNodeCpp* child
        cdef double d_to_child, child_cov

        cdef double best_d = INFINITY
        cdef Py_ssize_t best_i = -1

        for i in range(n):
            child = node.child(i)
            d_to_child = self._dist(pt, child.point_index)
            child_cov = self._covdist_cpp(child)
            if d_to_child <= child_cov:
                if self._use_nearest_ancestor:
                    if d_to_child < best_d:
                        best_d = d_to_child
                        best_i = i
                else:
                    self._insert_under_cpp(child, pt, d_to_child)
                    node.num_descendants += 1
                    if d_to_node > node.max_dist:
                        node.max_dist = d_to_node
                    return

        if self._use_nearest_ancestor and best_i >= 0:
            child = node.child(best_i)
            self._insert_under_cpp(child, pt, best_d)
            node.num_descendants += 1
            if d_to_node > node.max_dist:
                node.max_dist = d_to_node
            return

        cdef CoverTreeNodeCpp* nc = new CoverTreeNodeCpp(pt, node.level - 1)
        nc.parent_dist = d_to_node
        node.append_child(nc)
        node.num_descendants += 1
        if d_to_node > node.max_dist:
            node.max_dist = d_to_node

    # ==================================================================
    #  Nearest-neighbour (single query using BFS)
    # ==================================================================
    def find_nearest_neighbor(self, np.ndarray[double, ndim=1] query not None):
        """Return ``(index, distance)`` for the nearest neighbour of *query*."""
        if self._root_cpp == NULL:
            return -1, INFINITY
        cdef const double* qp = &query[0]
        cdef double best_d = self._qdist(self._root_cpp.point_index, qp)
        cdef Py_ssize_t best_idx = self._root_cpp.point_index
        
        self._nn_dfs(self._root_cpp, qp, -1, best_d, &best_idx, &best_d)
        return best_idx, best_d

    cdef void _nn_dfs(self, CoverTreeNodeCpp* node, const double* q,
                      Py_ssize_t ex, double d_node, Py_ssize_t* bi, double* bd) noexcept nogil:
        if node.point_index != ex:
            if d_node < bd[0]:
                bd[0] = d_node
                bi[0] = node.point_index

        cdef Py_ssize_t n = node.n_children()
        if n == 0:
            return

        cdef double buf_d[STACK_BUF]
        cdef Py_ssize_t buf_o[STACK_BUF]
        cdef double* cd = buf_d
        cdef Py_ssize_t* co = buf_o
        cdef bint ha = False
        if n > STACK_BUF:
            cd = <double*>malloc(n * sizeof(double))
            co = <Py_ssize_t*>malloc(n * sizeof(Py_ssize_t))
            ha = True

        cdef Py_ssize_t i, idx
        cdef CoverTreeNodeCpp* ch
        for i in range(n):
            ch = node.child(i)
            cd[i] = self._qdist(ch.point_index, q)
            co[i] = i
        _isort(co, cd, n)

        for i in range(n):
            idx = co[i]
            ch = node.child(idx)
            if bd[0] > cd[idx] - ch.max_dist:
                self._nn_dfs(ch, q, ex, cd[idx], bi, bd)

        if ha:
            free(cd); free(co)

    cdef void _nn_bfs(self, const double* q, Py_ssize_t* bi, double* bd) noexcept nogil:
        self._pq.clear()
        cdef double d0 = self._qdist(self._root_cpp.point_index, q)
        if d0 < bd[0]:
            bd[0] = d0
            bi[0] = self._root_cpp.point_index

        cdef double lb0 = d0 - self._root_cpp.max_dist
        if lb0 < 0.0:
            lb0 = 0.0
        self._pq.push(lb0, self._root_cpp)
        
        cdef BFSQueueItem item
        cdef CoverTreeNodeCpp* node
        cdef CoverTreeNodeCpp* ch
        cdef Py_ssize_t i, n
        cdef double dist, ch_lb
        
        while not self._pq.empty():
            item = self._pq.pop()
            
            if item.min_dist_bound >= bd[0]:
                break
                
            node = item.node
            n = node.n_children()
            for i in range(n):
                ch = node.child(i)
                dist = self._qdist(ch.point_index, q)
                if dist < bd[0]:
                    bd[0] = dist
                    bi[0] = ch.point_index
                
                ch_lb = dist - ch.max_dist
                if ch_lb < 0.0:
                    ch_lb = 0.0
                if ch_lb < bd[0] and not ch.is_leaf():
                    self._pq.push(ch_lb, ch)

    cdef void _nn_bfs_ex(self, const double* q, Py_ssize_t ex, Py_ssize_t* bi, double* bd) noexcept nogil:
        """Single nearest neighbor search excluding a specific index."""
        self._pq.clear()
        cdef double d0 = self._qdist(self._root_cpp.point_index, q)
        if self._root_cpp.point_index != ex:
            if d0 < bd[0]:
                bd[0] = d0
                bi[0] = self._root_cpp.point_index

        cdef double lb0 = d0 - self._root_cpp.max_dist
        if lb0 < 0.0:
            lb0 = 0.0
        self._pq.push(lb0, self._root_cpp)
        
        cdef BFSQueueItem item
        cdef CoverTreeNodeCpp* node
        cdef CoverTreeNodeCpp* ch
        cdef Py_ssize_t i, n
        cdef double dist, ch_lb
        
        while not self._pq.empty():
            item = self._pq.pop()
            
            if item.min_dist_bound >= bd[0]:
                break
                
            node = item.node
            n = node.n_children()
            for i in range(n):
                ch = node.child(i)
                dist = self._qdist(ch.point_index, q)
                if ch.point_index != ex and dist < bd[0]:
                    bd[0] = dist
                    bi[0] = ch.point_index
                
                ch_lb = dist - ch.max_dist
                if ch_lb < 0.0:
                    ch_lb = 0.0
                if ch_lb < bd[0] and not ch.is_leaf():
                    self._pq.push(ch_lb, ch)

    def find_all_nearest_neighbors(self):
        """Batch find nearest neighbor for all points (excluding self)."""
        cdef Py_ssize_t n = self.n_samples
        cdef np.ndarray[np.intp_t, ndim=1] oi = np.empty(n, dtype=np.intp)
        cdef np.ndarray[double, ndim=1]    od = np.full(n, INFINITY,
                                                         dtype=np.float64)
        cdef Py_ssize_t i
        cdef Py_ssize_t bi
        cdef double bd, d0
        cdef const double* qp
        for i in range(n):
            qp = &self._data[i, 0]
            bi = -1; bd = INFINITY
            d0 = self._qdist(self._root_cpp.point_index, qp)
            self._nn_dfs(self._root_cpp, qp, i, d0, &bi, &bd)
            oi[i] = bi; od[i] = bd
        return oi, od

    # ==================================================================
    #  k-NN (single query using C++ DFS / BFS)
    # ==================================================================
    def find_k_nearest_neighbors(self,
                                 np.ndarray[double, ndim=1] query not None,
                                 Py_ssize_t k=1):
        """Return ``(indices, distances)`` arrays of the *k* nearest neighbours."""
        if self._root_cpp == NULL or k <= 0:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)

        cdef const double* qp = &query[0]
        cdef double* hd = <double*>malloc(k * sizeof(double))
        cdef Py_ssize_t* hi = <Py_ssize_t*>malloc(k * sizeof(Py_ssize_t))
        cdef NeighborHeap H
        H.dists = hd; H.idxs = hi; H.size = 0; H.cap = k

        cdef double d0 = self._qdist(self._root_cpp.point_index, qp)
        self._knn_dfs(self._root_cpp, qp, -1, d0, &H)

        cdef Py_ssize_t m = H.size
        cdef np.ndarray[double, ndim=1] out_d = np.empty(m, dtype=np.float64)
        cdef np.ndarray[np.intp_t, ndim=1] out_i = np.empty(m, dtype=np.intp)
        cdef Py_ssize_t j
        for j in range(m):
            out_d[j] = hd[j]; out_i[j] = hi[j]
        free(hd); free(hi)

        cdef np.ndarray[np.intp_t, ndim=1] si = np.argsort(out_d)
        return out_i[si], out_d[si]

    cdef void _knn_dfs(self, CoverTreeNodeCpp* node, const double* q,
                       Py_ssize_t ex, double d_node, NeighborHeap* H) noexcept nogil:
        """k-NN excluding point *ex* using C++ DFS."""
        if node.point_index != ex:
            _hpush(H, d_node, node.point_index)

        cdef Py_ssize_t n = node.n_children()
        if n == 0:
            return

        cdef double buf_d[STACK_BUF]
        cdef Py_ssize_t buf_o[STACK_BUF]
        cdef double* cd = buf_d
        cdef Py_ssize_t* co = buf_o
        cdef bint ha = False
        if n > STACK_BUF:
            cd = <double*>malloc(n * sizeof(double))
            co = <Py_ssize_t*>malloc(n * sizeof(Py_ssize_t))
            ha = True

        cdef Py_ssize_t i, idx
        cdef CoverTreeNodeCpp* ch
        for i in range(n):
            ch = node.child(i)
            cd[i] = self._qdist(ch.point_index, q)
            co[i] = i
        _isort(co, cd, n)

        for i in range(n):
            idx = co[i]
            ch = node.child(idx)
            if _hmax(H) > cd[idx] - ch.max_dist:
                self._knn_dfs(ch, q, ex, cd[idx], H)

        if ha:
            free(cd); free(co)

    cdef void _knn_bfs(self, const double* q, NeighborHeap* H) noexcept nogil:
        self._pq.clear()
        cdef double d0 = self._qdist(self._root_cpp.point_index, q)
        _hpush(H, d0, self._root_cpp.point_index)
        
        cdef double lb0 = d0 - self._root_cpp.max_dist
        if lb0 < 0.0:
            lb0 = 0.0
        self._pq.push(lb0, self._root_cpp)
        
        cdef BFSQueueItem item
        cdef CoverTreeNodeCpp* node
        cdef CoverTreeNodeCpp* ch
        cdef Py_ssize_t i, n
        cdef double dist, ch_lb
        
        while not self._pq.empty():
            item = self._pq.pop()
            
            if item.min_dist_bound >= _hmax(H):
                break
                
            node = item.node
            n = node.n_children()
            for i in range(n):
                ch = node.child(i)
                dist = self._qdist(ch.point_index, q)
                _hpush(H, dist, ch.point_index)
                
                ch_lb = dist - ch.max_dist
                if ch_lb < 0.0:
                    ch_lb = 0.0
                    
                if ch_lb < _hmax(H) and not ch.is_leaf():
                    self._pq.push(ch_lb, ch)

    cdef void _knn_bfs_ex(self, const double* q, Py_ssize_t ex, NeighborHeap* H) noexcept nogil:
        self._pq.clear()
        cdef double d0 = self._qdist(self._root_cpp.point_index, q)
        if self._root_cpp.point_index != ex:
            _hpush(H, d0, self._root_cpp.point_index)
        
        cdef double lb0 = d0 - self._root_cpp.max_dist
        if lb0 < 0.0:
            lb0 = 0.0
        self._pq.push(lb0, self._root_cpp)
        
        cdef BFSQueueItem item
        cdef CoverTreeNodeCpp* node
        cdef CoverTreeNodeCpp* ch
        cdef Py_ssize_t i, n
        cdef double dist, ch_lb
        
        while not self._pq.empty():
            item = self._pq.pop()
            
            if item.min_dist_bound >= _hmax(H):
                break
                
            node = item.node
            n = node.n_children()
            for i in range(n):
                ch = node.child(i)
                dist = self._qdist(ch.point_index, q)
                
                if ch.point_index != ex:
                    _hpush(H, dist, ch.point_index)
                
                ch_lb = dist - ch.max_dist
                if ch_lb < 0.0:
                    ch_lb = 0.0
                    
                if ch_lb < _hmax(H) and not ch.is_leaf():
                    self._pq.push(ch_lb, ch)

    def find_all_k_nearest_neighbors(self, Py_ssize_t k=1):
        """Batch k-NN search excluding self for each point."""
        cdef Py_ssize_t n = self.n_samples
        cdef np.ndarray[np.intp_t, ndim=2] oi = np.full((n, k), -1,
                                                          dtype=np.intp)
        cdef np.ndarray[double, ndim=2]    od = np.full((n, k), INFINITY,
                                                         dtype=np.float64)
        cdef double* hd = <double*>malloc(k * sizeof(double))
        cdef Py_ssize_t* hi = <Py_ssize_t*>malloc(k * sizeof(Py_ssize_t))
        cdef NeighborHeap H
        cdef Py_ssize_t i, j, m
        cdef const double* qp
        cdef double d0

        cdef double* sd = <double*>malloc(k * sizeof(double))
        cdef Py_ssize_t* si = <Py_ssize_t*>malloc(k * sizeof(Py_ssize_t))
        cdef double td
        cdef Py_ssize_t ti
        cdef Py_ssize_t jj

        for i in range(n):
            qp = &self._data[i, 0]
            H.dists = hd; H.idxs = hi; H.size = 0; H.cap = k
            d0 = self._qdist(self._root_cpp.point_index, qp)
            self._knn_dfs(self._root_cpp, qp, i, d0, &H)

            m = H.size
            if m == 0:
                continue
            memcpy(sd, hd, m * sizeof(double))
            memcpy(si, hi, m * sizeof(Py_ssize_t))
            for j in range(1, m):
                td = sd[j]; ti = si[j]
                jj = j
                while jj > 0 and sd[jj - 1] > td:
                    sd[jj] = sd[jj - 1]; si[jj] = si[jj - 1]
                    jj -= 1
                sd[jj] = td; si[jj] = ti
            for j in range(min(k, m)):
                od[i, j] = sd[j]; oi[i, j] = si[j]

        free(hd); free(hi); free(sd); free(si)
        return oi, od

    # ==================================================================
    #  Range search
    # ==================================================================
    def find_within_range(self,
                          np.ndarray[double, ndim=1] query not None,
                          double radius):
        """Return ``(indices, distances)`` of all points within *radius*."""
        if self._root_cpp == NULL:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)
        cdef const double* qp = &query[0]
        cdef list ri = [], rd = []
        cdef double d0 = self._qdist(self._root_cpp.point_index, qp)
        self._range_cpp(self._root_cpp, qp, d0, radius, ri, rd)
        return np.asarray(ri, dtype=np.intp), np.asarray(rd, dtype=np.float64)

    cdef void _range_cpp(self, CoverTreeNodeCpp* node, const double* q,
                         double d_node, double r, list ri, list rd):
        if d_node <= r:
            ri.append(node.point_index)
            rd.append(d_node)

        cdef Py_ssize_t i, n = node.n_children()
        cdef CoverTreeNodeCpp* ch
        cdef double dc
        for i in range(n):
            ch = node.child(i)
            dc = self._qdist(ch.point_index, q)
            if dc - ch.max_dist <= r:
                self._range_cpp(ch, q, dc, r, ri, rd)

    # ==================================================================
    #  Removal
    # ==================================================================
    cpdef bint remove(self, Py_ssize_t point_idx):
        """Remove the point at *point_idx*.  Returns True on success."""
        if self._root_cpp == NULL:
            return False
        cdef bint success
        if self._root_cpp.point_index == point_idx:
            success = self._remove_root_cpp()
        else:
            success = self._remove_rec_cpp(self._root_cpp, point_idx)
            
        if success:
            self._wrapper_cache.clear()
            if self._root_cpp != NULL:
                self.root = self._wrap_node(self._root_cpp)
            else:
                self.root = None
        return success

    cdef bint _remove_root_cpp(self):
        cdef Py_ssize_t n = self._root_cpp.n_children()
        if n == 0:
            del self._root_cpp
            self._root_cpp = NULL
            return True
        cdef CoverTreeNodeCpp* new_root = self._root_cpp.child(0)
        cdef list orphans = []
        cdef Py_ssize_t i
        for i in range(1, n):
            self._collect_cpp(self._root_cpp.child(i), orphans)
        new_root.level = self._root_cpp.level
        
        cdef CoverTreeNodeCpp* old_root = self._root_cpp
        self._root_cpp = new_root
        old_root.children.clear()
        del old_root
        
        self._restat_cpp(self._root_cpp)
        for i in range(len(orphans)):
            self.insert(<Py_ssize_t>orphans[i])
        return True

    cdef bint _remove_rec_cpp(self, CoverTreeNodeCpp* parent, Py_ssize_t pt):
        cdef Py_ssize_t i, j, n = parent.n_children()
        cdef CoverTreeNodeCpp* child
        cdef list orphans
        for i in range(n):
            child = parent.child(i)
            if child.point_index == pt:
                parent.remove_child(i)
                orphans = []
                for j in range(child.n_children()):
                    self._collect_cpp(child.child(j), orphans)
                parent.num_descendants -= child.num_descendants
                self._recalc_max_cpp(parent)
                
                del child
                
                for j in range(len(orphans)):
                    self.insert(<Py_ssize_t>orphans[j])
                return True
            if self._dist(pt, child.point_index) <= child.max_dist + self._covdist_cpp(child):
                if self._remove_rec_cpp(child, pt):
                    parent.num_descendants -= 1
                    self._recalc_max_cpp(parent)
                    return True
        return False

    cdef void _collect_cpp(self, CoverTreeNodeCpp* node, list out):
        """Collect all point indices in a subtree."""
        out.append(node.point_index)
        cdef Py_ssize_t i
        for i in range(node.n_children()):
            self._collect_cpp(node.child(i), out)

    # ==================================================================
    #  Post-construction optimisations
    # ==================================================================
    cpdef void tighten_max_dist(self):
        """Tighten ``max_dist`` bounds bottom-up (triangle-inequality bound)."""
        if self._root_cpp != NULL:
            self._tight(self._root_cpp)

    cdef double _tight(self, CoverTreeNodeCpp* node):
        if node.is_leaf():
            node.max_dist = 0.0
            return 0.0
        cdef Py_ssize_t i, n = node.n_children()
        cdef CoverTreeNodeCpp* ch
        cdef double d, md = 0.0
        for i in range(n):
            ch = node.child(i)
            self._tight(ch)
            d = self._dist(node.point_index, ch.point_index)
            ch.parent_dist = d
            d += ch.max_dist
            if d > md:
                md = d
        node.max_dist = md
        return md

    cpdef void sort_children(self):
        """Sort every node's children by distance to parent (ascending)."""
        if self._root_cpp != NULL:
            self._sortch(self._root_cpp)

    cdef void _sortch(self, CoverTreeNodeCpp* node):
        if node.is_leaf():
            return
        cdef Py_ssize_t i, n = node.n_children()
        cdef CoverTreeNodeCpp* ch
        for i in range(n):
            ch = node.child(i)
            ch.parent_dist = self._dist(node.point_index, ch.point_index)
        sort_node_children(node)
        for i in range(n):
            self._sortch(node.child(i))

    cpdef void adopt_nodes(self):
        """Uncle-adoption: move nephews to closer uncles (optional rebalance)."""
        if self._root_cpp != NULL:
            self._adopt(self._root_cpp)

    cdef void _adopt(self, CoverTreeNodeCpp* node):
        cdef Py_ssize_t n = node.n_children()
        if n <= 1:
            if n == 1:
                self._adopt(node.child(0))
            return
        cdef Py_ssize_t i, j, k
        cdef CoverTreeNodeCpp *uncle, *sib, *gc
        cdef double du, ds
        cdef list moves
        cdef bint changed = True
        cdef Py_ssize_t idx
        while changed:
            changed = False
            n = node.n_children()
            for i in range(n):
                uncle = node.child(i)
                for j in range(n):
                    if i == j:
                        continue
                    sib = node.child(j)
                    moves = []
                    for k in range(sib.n_children()):
                        gc = sib.child(k)
                        du = self._dist(uncle.point_index, gc.point_index)
                        ds = self._dist(sib.point_index, gc.point_index)
                        if du < ds and du <= self._covdist_cpp(uncle):
                            moves.append(k)
                    if moves:
                        changed = True
                        moves.sort(reverse=True)
                        for k in range(len(moves)):
                            idx = <Py_ssize_t>moves[k]
                            gc = sib.remove_child(idx)
                            uncle.append_child(gc)
                            uncle.num_descendants += gc.num_descendants
                            sib.num_descendants -= gc.num_descendants
                        self._recalc_max_cpp(uncle)
                        self._recalc_max_cpp(sib)
        for i in range(node.n_children()):
            self._adopt(node.child(i))

    # ==================================================================
    #  Internal C++ helper functions
    # ==================================================================
    cdef void _recalc_max_cpp(self, CoverTreeNodeCpp* node):
        cdef double md = 0.0, d
        cdef Py_ssize_t i
        cdef CoverTreeNodeCpp* ch
        for i in range(node.n_children()):
            ch = node.child(i)
            d = self._dist(node.point_index, ch.point_index) + ch.max_dist
            if d > md:
                md = d
        node.max_dist = md

    cdef void _restat_cpp(self, CoverTreeNodeCpp* node):
        """Recompute num_descendants and max_dist for the whole subtree."""
        cdef Py_ssize_t i
        cdef CoverTreeNodeCpp* ch
        cdef double d
        node.num_descendants = 1
        node.max_dist = 0.0
        for i in range(node.n_children()):
            ch = node.child(i)
            self._restat_cpp(ch)
            node.num_descendants += ch.num_descendants
            d = self._dist(node.point_index, ch.point_index) + ch.max_dist
            if d > node.max_dist:
                node.max_dist = d

    # ==================================================================
    #  Traversal utilities (generators yielding wrappers)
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
        self._collect_cpp(self._root_cpp, pts)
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
    #  build (class method)
    # ==================================================================
    @classmethod
    def build(cls, np.ndarray data not None, str metric="euclidean",
              double base=1.3, bint use_nearest_ancestor=True,
              bint shuffle=True, unsigned int random_state=42):
        """Construct a cover tree from *data*."""
        cdef np.ndarray[double, ndim=2] d2
        if data.ndim == 1:
            d2 = np.ascontiguousarray(data.reshape(1, -1), dtype=np.float64)
        else:
            d2 = np.ascontiguousarray(data, dtype=np.float64)
        cdef Py_ssize_t n = d2.shape[0]
        if n == 0:
            return cls(d2, metric, base, use_nearest_ancestor)

        cdef CoverTree tree = cls(d2, metric, base, use_nearest_ancestor)
        tree._is_building = True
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
        tree._is_building = False
        tree._update_wrapper_tree()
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


def _pdist_key(CoverTreeNode nd):
    return nd.parent_dist
