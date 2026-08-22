#ifndef AVX_DIST_H
#define AVX_DIST_H

#include <algorithm>
#include <cmath>
#include <immintrin.h>

#ifndef Py_ssize_t
#include <Python.h>
#endif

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
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    
    for (; i + 15 < dim; i += 16) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i),      _mm256_loadu_pd(b + i));
        __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 4),  _mm256_loadu_pd(b + i + 4));
        __m256d d2 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 8),  _mm256_loadu_pd(b + i + 8));
        __m256d d3 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12));
        
        s0 = _mm256_add_pd(s0, _mm256_mul_pd(d0, d0));
        s1 = _mm256_add_pd(s1, _mm256_mul_pd(d1, d1));
        s2 = _mm256_add_pd(s2, _mm256_mul_pd(d2, d2));
        s3 = _mm256_add_pd(s3, _mm256_mul_pd(d3, d3));
    }
    
    s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    
    for (; i + 3 < dim; i += 4) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        s0 = _mm256_add_pd(s0, _mm256_mul_pd(d0, d0));
    }
    
    double temp[4];
    _mm256_storeu_pd(temp, s0);
    double sum = temp[0] + temp[1] + temp[2] + temp[3];
    
    for (; i < dim; ++i) {
        double diff = a[i] - b[i];
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

inline double manhattan_avx2(const double* a, const double* b, Py_ssize_t dim) noexcept {
    Py_ssize_t i = 0;
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    
    const __m256d sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFll));
    
    for (; i + 15 < dim; i += 16) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i),      _mm256_loadu_pd(b + i));
        __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 4),  _mm256_loadu_pd(b + i + 4));
        __m256d d2 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 8),  _mm256_loadu_pd(b + i + 8));
        __m256d d3 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12));
        
        s0 = _mm256_add_pd(s0, _mm256_and_pd(d0, sign_mask));
        s1 = _mm256_add_pd(s1, _mm256_and_pd(d1, sign_mask));
        s2 = _mm256_add_pd(s2, _mm256_and_pd(d2, sign_mask));
        s3 = _mm256_add_pd(s3, _mm256_and_pd(d3, sign_mask));
    }
    
    s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    
    for (; i + 3 < dim; i += 4) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        s0 = _mm256_add_pd(s0, _mm256_and_pd(d0, sign_mask));
    }
    
    double temp[4];
    _mm256_storeu_pd(temp, s0);
    double sum = temp[0] + temp[1] + temp[2] + temp[3];
    
    for (; i < dim; ++i) {
        sum += std::abs(a[i] - b[i]);
    }
    return sum;
}

inline double chebyshev_avx2(const double* a, const double* b, Py_ssize_t dim) noexcept {
    Py_ssize_t i = 0;
    __m256d m0 = _mm256_setzero_pd();
    __m256d m1 = _mm256_setzero_pd();
    __m256d m2 = _mm256_setzero_pd();
    __m256d m3 = _mm256_setzero_pd();
    
    const __m256d sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFll));
    
    for (; i + 15 < dim; i += 16) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i),      _mm256_loadu_pd(b + i));
        __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 4),  _mm256_loadu_pd(b + i + 4));
        __m256d d2 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 8),  _mm256_loadu_pd(b + i + 8));
        __m256d d3 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12));
        
        m0 = _mm256_max_pd(m0, _mm256_and_pd(d0, sign_mask));
        m1 = _mm256_max_pd(m1, _mm256_and_pd(d1, sign_mask));
        m2 = _mm256_max_pd(m2, _mm256_and_pd(d2, sign_mask));
        m3 = _mm256_max_pd(m3, _mm256_and_pd(d3, sign_mask));
    }
    
    m0 = _mm256_max_pd(_mm256_max_pd(m0, m1), _mm256_max_pd(m2, m3));
    
    for (; i + 3 < dim; i += 4) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        m0 = _mm256_max_pd(m0, _mm256_and_pd(d0, sign_mask));
    }
    
    double temp[4];
    _mm256_storeu_pd(temp, m0);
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

// ---------------------------------------------------------------------------
// Plain scalar (non-AVX2) distance functions
// ---------------------------------------------------------------------------

inline double euclidean_scalar(const double* a, const double* b, Py_ssize_t dim) noexcept {
    double sum = 0.0;
    for (Py_ssize_t i = 0; i < dim; ++i) {
        double diff = a[i] - b[i];
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

inline double manhattan_scalar(const double* a, const double* b, Py_ssize_t dim) noexcept {
    double sum = 0.0;
    for (Py_ssize_t i = 0; i < dim; ++i) {
        sum += std::abs(a[i] - b[i]);
    }
    return sum;
}

inline double chebyshev_scalar(const double* a, const double* b, Py_ssize_t dim) noexcept {
    double m = 0.0;
    for (Py_ssize_t i = 0; i < dim; ++i) {
        double abs_diff = std::abs(a[i] - b[i]);
        if (abs_diff > m) m = abs_diff;
    }
    return m;
}

#endif // AVX_DIST_H
