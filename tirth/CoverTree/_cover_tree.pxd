import numpy as np
cimport numpy as np

from libcpp.vector cimport vector

cdef extern from *:
    """
    #include <algorithm>
    #include <cmath>
    #include <immintrin.h>

    struct ChildData {
        double d;
        double dpiv;
        Py_ssize_t idx;
        bool operator<(const ChildData& o) const {
            return d < o.d;
        }
    };

    inline double euclidean_avx2(const double* a, const double* b, Py_ssize_t dim) noexcept {
        Py_ssize_t i = 0;
        __m256d sum_vec = _mm256_setzero_pd();
        
        for (; i + 3 < dim; i += 4) {
            __m256d va = _mm256_loadu_pd(a + i);
            __m256d vb = _mm256_loadu_pd(b + i);
            __m256d diff = _mm256_sub_pd(va, vb);
            __m256d sq = _mm256_mul_pd(diff, diff);
            sum_vec = _mm256_add_pd(sum_vec, sq);
        }
        
        double temp[4];
        _mm256_storeu_pd(temp, sum_vec);
        double sum = temp[0] + temp[1] + temp[2] + temp[3];
        
        for (; i < dim; ++i) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return std::sqrt(sum);
    }

    inline double manhattan_avx2(const double* a, const double* b, Py_ssize_t dim) noexcept {
        Py_ssize_t i = 0;
        __m256d sum_vec = _mm256_setzero_pd();
        
        const __m256d sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFll));
        
        for (; i + 3 < dim; i += 4) {
            __m256d va = _mm256_loadu_pd(a + i);
            __m256d vb = _mm256_loadu_pd(b + i);
            __m256d diff = _mm256_sub_pd(va, vb);
            __m256d abs_diff = _mm256_and_pd(diff, sign_mask);
            sum_vec = _mm256_add_pd(sum_vec, abs_diff);
        }
        
        double temp[4];
        _mm256_storeu_pd(temp, sum_vec);
        double sum = temp[0] + temp[1] + temp[2] + temp[3];
        
        for (; i < dim; ++i) {
            sum += std::abs(a[i] - b[i]);
        }
        return sum;
    }

    inline double chebyshev_avx2(const double* a, const double* b, Py_ssize_t dim) noexcept {
        Py_ssize_t i = 0;
        __m256d max_vec = _mm256_setzero_pd();
        
        const __m256d sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFll));
        
        for (; i + 3 < dim; i += 4) {
            __m256d va = _mm256_loadu_pd(a + i);
            __m256d vb = _mm256_loadu_pd(b + i);
            __m256d diff = _mm256_sub_pd(va, vb);
            __m256d abs_diff = _mm256_and_pd(diff, sign_mask);
            max_vec = _mm256_max_pd(max_vec, abs_diff);
        }
        
        double temp[4];
        _mm256_storeu_pd(temp, max_vec);
        double m = temp[0];
        if (temp[1] > m) m = temp[1];
        if (temp[2] > m) m = temp[2];
        if (temp[3] > m) m = temp[3];
        
        for (; i < dim; ++i) {
            double abs_diff = std::abs(a[i] - b[i]);
            if (abs_diff > m) {
                m = abs_diff;
            }
        }
        return m;
    }
    """
    cdef cppclass ChildData:
        double d
        double dpiv
        Py_ssize_t idx
        ChildData()

    double euclidean_avx2(const double* a, const double* b, Py_ssize_t dim) nogil
    double manhattan_avx2(const double* a, const double* b, Py_ssize_t dim) nogil
    double chebyshev_avx2(const double* a, const double* b, Py_ssize_t dim) nogil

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
    cdef void _nn(self, CoverTreeNode node, const double* q, double d_node, Py_ssize_t* bi, double* bd)
    cdef void _knn(self, CoverTreeNode node, const double* q, double d_node, NeighborHeap* H)
    cdef void _range(self, CoverTreeNode node, const double* q, double d_node, double r, list ri, list rd)
    cpdef bint remove(self, Py_ssize_t point_idx)
    cdef bint _remove_root(self)
    cdef bint _remove_rec(self, CoverTreeNode parent, Py_ssize_t pt)
    cdef void _collect(self, CoverTreeNode node, list out)
    
    # dual tree stuff
    cdef double _get_max_d_k(self, CoverTreeNode node, NeighborHeap* heaps) noexcept
    cdef void _nn_ex(self, CoverTreeNode node, const double* q, Py_ssize_t ex, double d_node, Py_ssize_t* bi, double* bd)
    cdef void _knn_ex(self, CoverTreeNode node, const double* q, Py_ssize_t ex, double d_node, NeighborHeap* H)
    cdef void _dt_knn_ex(self, CoverTreeNode nq, CoverTreeNode nr, bint q_only, bint r_only, double dpiv, NeighborHeap* heaps, ChildData* workspace, Py_ssize_t* ws_offset)
    cdef void _dt_range(self, CoverTreeNode nq, CoverTreeNode nr, bint q_only, bint r_only, double dpiv, double radius, list all_ri, list all_rd, ChildData* workspace, Py_ssize_t* ws_offset)
    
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
