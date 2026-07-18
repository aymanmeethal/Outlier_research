#ifndef HDBSCAN_AVX_DIST_H
#define HDBSCAN_AVX_DIST_H

#include <cmath>
#include <immintrin.h>

#ifndef Py_ssize_t
#include <Python.h>
#endif

inline double eucl_sq_avx2(const double* a, const double* b, Py_ssize_t dim) noexcept {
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
    return sum;
}

inline double eucl_avx2(const double* a, const double* b, Py_ssize_t dim) noexcept {
    return std::sqrt(eucl_sq_avx2(a, b, dim));
}

#endif // HDBSCAN_AVX_DIST_H
