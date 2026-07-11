import numpy as np
cimport numpy as np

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

cdef class CoverTree:
    cdef readonly object data_arr
    cdef double[:, ::1] _data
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
