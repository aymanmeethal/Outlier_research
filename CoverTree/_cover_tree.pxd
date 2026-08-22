import numpy as np
cimport numpy as np


cdef extern from "avx_dist.h" nogil:
    cdef cppclass ChildData:
        double d
        double dpiv
        Py_ssize_t idx
        ChildData()

    double euclidean_avx2(const double* a, const double* b, Py_ssize_t dim) nogil
    double manhattan_avx2(const double* a, const double* b, Py_ssize_t dim) nogil
    double chebyshev_avx2(const double* a, const double* b, Py_ssize_t dim) nogil
    double euclidean_scalar(const double* a, const double* b, Py_ssize_t dim) nogil
    double manhattan_scalar(const double* a, const double* b, Py_ssize_t dim) nogil
    double chebyshev_scalar(const double* a, const double* b, Py_ssize_t dim) nogil


cdef extern from "<algorithm>" namespace "std":
    void std_sort "std::sort"[Iter](Iter first, Iter last) nogil

cdef class CoverTreeNode:
    cdef public Py_ssize_t point_index
    cdef public int level
    cdef public list children
    cdef public double max_dist
    cdef public Py_ssize_t num_descendants
    cdef public double parent_dist
    cdef inline bint _is_leaf(self)
    cdef inline Py_ssize_t _n_children(self)
    cdef inline CoverTreeNode _child(self, Py_ssize_t i)

cdef struct NeighborHeap:
    double* dists
    Py_ssize_t* idxs
    Py_ssize_t size
    Py_ssize_t cap

cdef struct Ctx:
    const double* data
    Py_ssize_t nfeat
    Py_ssize_t* C
    double* R
    Py_ssize_t* cstart
    Py_ssize_t* cnum
    Py_ssize_t* cval
    Py_ssize_t* dstart
    Py_ssize_t* dend
    Py_ssize_t* ndc
    Py_ssize_t* subpts
    Py_ssize_t* lvl

    double* hd
    Py_ssize_t* hi
    Py_ssize_t* hs
    Py_ssize_t k

cdef class CoverTree:
    cdef readonly object data_arr
    cdef double[:, ::1] _data
    cdef const double* _data_ptr
    cdef readonly Py_ssize_t n_samples
    cdef readonly Py_ssize_t n_features
    cdef public CoverTreeNode root
    cdef readonly double base
    cdef double _log_base
    cdef double _inv_log_base
    cdef readonly str metric
    cdef int _metric_id
    cdef bint _use_nearest_ancestor
    cdef public Py_ssize_t distance_computations
    cdef object _flat_cache
    cdef bint _is_dirty

    cdef inline double _dist(self, Py_ssize_t i, Py_ssize_t j)
    cdef inline double _qdist(self, Py_ssize_t i, const double* q)
    cdef inline double _covdist(self, CoverTreeNode node)
    cdef inline double _sepdist(self, CoverTreeNode node)
    cdef inline int _lvl_up(self, double dist)
    cdef inline int _lvl_down(self, double dist)
    cdef CoverTreeNode _remove_leaf(self, CoverTreeNode node)
    cdef void _raise_root(self, int target_level)
    cpdef void insert(self, Py_ssize_t point_idx)
    cdef void _insert_under(self, CoverTreeNode node, Py_ssize_t pt, double d_to_node)
    cdef void _nn(self, CoverTreeNode node, const double* q, double d_node, Py_ssize_t* bi, double* bd) noexcept
    cdef void _knn(self, CoverTreeNode node, const double* q, double d_node, NeighborHeap* H) noexcept
    cdef void _range(self, CoverTreeNode node, const double* q, double d_node, double r, list ri, list rd) noexcept
    cpdef bint remove(self, Py_ssize_t point_idx)
    cdef bint _remove_root(self)
    cdef bint _remove_rec(self, CoverTreeNode parent, Py_ssize_t pt)
    cdef void _collect(self, CoverTreeNode node, list out)
    cdef object _flatten(self)
    
    # dual tree stuff
    cdef void _nn_ex(self, CoverTreeNode node, const double* q, Py_ssize_t ex, double d_node, Py_ssize_t* bi, double* bd) noexcept
    cdef void _knn_ex(self, CoverTreeNode node, const double* q, Py_ssize_t ex, double d_node, NeighborHeap* H) noexcept
    
    # rest
    cpdef void tighten_max_dist(self)
    cdef double _tight(self, CoverTreeNode node)
    cpdef void sort_children(self)
    cdef void _sortch(self, CoverTreeNode node)
    cpdef void adopt_nodes(self)
    cdef void _adopt(self, CoverTreeNode node)
    cdef void _recalc_max(self, CoverTreeNode node)
    cdef void _restat(self, CoverTreeNode node)
    cdef int _depth(self, CoverTreeNode node)
    cdef void _pt(self, CoverTreeNode nd, int dep, int mx)

