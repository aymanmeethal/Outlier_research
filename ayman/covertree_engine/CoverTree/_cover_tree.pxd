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
