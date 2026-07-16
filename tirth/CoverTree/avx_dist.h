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

#endif // AVX_DIST_H
