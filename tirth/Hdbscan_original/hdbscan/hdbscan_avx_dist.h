#ifndef HDBSCAN_AVX_DIST_H
#define HDBSCAN_AVX_DIST_H

#include <cmath>
#include <immintrin.h>

#ifndef Py_ssize_t
#include <Python.h>
#endif

inline double eucl_sq_avx2(const double* a, const double* b, Py_ssize_t dim) noexcept {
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
    return sum;
}

inline double eucl_avx2(const double* a, const double* b, Py_ssize_t dim) noexcept {
    return std::sqrt(eucl_sq_avx2(a, b, dim));
}

#endif // HDBSCAN_AVX_DIST_H
