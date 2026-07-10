import numpy as np
cimport numpy as np
from libcpp.vector cimport vector
from libcpp cimport bool

# Declare the C++ definitions
cdef extern from "covertree_cpp.h" nogil:
    cdef cppclass CoverTreeNodeCpp:
        long point_index
        int level
        double max_dist
        long num_descendants
        double parent_dist
        vector[CoverTreeNodeCpp*] children

        CoverTreeNodeCpp(long, int) except +

        bool is_leaf() noexcept nogil
        size_t n_children() noexcept nogil
        CoverTreeNodeCpp* child(size_t i) noexcept nogil
        void append_child(CoverTreeNodeCpp* c) noexcept nogil
        CoverTreeNodeCpp* remove_child(size_t i) noexcept nogil
        void set_children(CoverTreeNodeCpp* c) noexcept nogil

    cdef cppclass BFSQueueItem:
        double min_dist_bound
        CoverTreeNodeCpp* node
        BFSQueueItem() except +
        BFSQueueItem(double, CoverTreeNodeCpp*) except +

    cdef cppclass BFSHeap:
        vector[BFSQueueItem] buffer
        void clear() noexcept nogil
        bool empty() noexcept nogil
        void push(double, CoverTreeNodeCpp*) noexcept nogil
        BFSQueueItem pop() noexcept nogil

    void sort_node_children(CoverTreeNodeCpp* node) noexcept nogil

# Forward declaration of NeighborHeap to use in method signatures
cdef struct NeighborHeap:
    double* dists
    Py_ssize_t* idxs
    Py_ssize_t size
    Py_ssize_t cap

cdef class CoverTreeNode:
    cdef CoverTreeNodeCpp* _node
    cdef public list children
    cdef public Py_ssize_t point_index
    cdef public int level
    cdef public double max_dist
    cdef public Py_ssize_t num_descendants
    cdef public double parent_dist

    cdef inline bint _is_leaf(self)
    cdef inline Py_ssize_t _n_children(self)
    cdef inline CoverTreeNode _child(self, Py_ssize_t i)

cdef class CoverTree:
    cdef readonly object data_arr
    cdef double[:, ::1] _data
    cdef readonly Py_ssize_t n_samples
    cdef readonly Py_ssize_t n_features
    cdef public CoverTreeNode root
    cdef CoverTreeNodeCpp* _root_cpp
    cdef readonly double base
    cdef double _log_base
    cdef double _inv_log_base
    cdef readonly str metric
    cdef int _metric_id
    cdef bint _use_nearest_ancestor
    cdef public Py_ssize_t distance_computations

    cdef dict _wrapper_cache
    cdef bint _is_building
    cdef BFSHeap _pq

    cdef CoverTreeNode _wrap_node(self, CoverTreeNodeCpp* ptr)
    cdef void _update_wrapper_tree(self)
    cdef double _dist(self, Py_ssize_t i, Py_ssize_t j) noexcept nogil
    cdef double _qdist(self, Py_ssize_t i, const double* q) noexcept nogil
    cdef double _covdist_cpp(self, CoverTreeNodeCpp* node) noexcept nogil
    cdef double _sepdist_cpp(self, CoverTreeNodeCpp* node) noexcept nogil
    cdef int _lvl_up(self, double dist) noexcept nogil
    cdef int _lvl_down(self, double dist) noexcept nogil
    cdef CoverTreeNodeCpp* _remove_leaf_cpp(self, CoverTreeNodeCpp* node) noexcept nogil
    cdef void _raise_root_cpp(self, int target_level) noexcept nogil
    cdef void _insert_under_cpp(self, CoverTreeNodeCpp* node, Py_ssize_t pt, double d_to_node) noexcept nogil
    cdef void _nn_bfs(self, const double* q, Py_ssize_t* bi, double* bd) noexcept nogil
    cdef void _nn_bfs_ex(self, const double* q, Py_ssize_t ex, Py_ssize_t* bi, double* bd) noexcept nogil
    cdef void _knn_bfs(self, const double* q, NeighborHeap* H) noexcept nogil
    cdef void _knn_bfs_ex(self, const double* q, Py_ssize_t ex, NeighborHeap* H) noexcept nogil
    cdef void _nn_dfs(self, CoverTreeNodeCpp* node, const double* q, Py_ssize_t ex, double d_node, Py_ssize_t* bi, double* bd) noexcept nogil
    cdef void _knn_dfs(self, CoverTreeNodeCpp* node, const double* q, Py_ssize_t ex, double d_node, NeighborHeap* H) noexcept nogil
    cdef void _range_cpp(self, CoverTreeNodeCpp* node, const double* q, double d_node, double r, list ri, list rd)
    cdef bint _remove_root_cpp(self)
    cdef bint _remove_rec_cpp(self, CoverTreeNodeCpp* parent, Py_ssize_t pt)
    cdef void _collect_cpp(self, CoverTreeNodeCpp* node, list out)
    cdef double _tight(self, CoverTreeNodeCpp* node)
    cdef void _sortch(self, CoverTreeNodeCpp* node)
    cdef void _adopt(self, CoverTreeNodeCpp* node)
    cdef void _recalc_max_cpp(self, CoverTreeNodeCpp* node)
    cdef void _restat_cpp(self, CoverTreeNodeCpp* node)
    cdef int _depth(self, CoverTreeNode node)
    cdef void _pt(self, CoverTreeNode nd, int dep, int mx)

    cpdef void insert(self, Py_ssize_t point_idx)
    cpdef bint remove(self, Py_ssize_t point_idx)
    cpdef void tighten_max_dist(self)
    cpdef void sort_children(self)
    cpdef void adopt_nodes(self)
