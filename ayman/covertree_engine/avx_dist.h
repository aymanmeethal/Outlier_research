#ifndef AVX_DIST_H
#define AVX_DIST_H
#include <stddef.h>
#include <math.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
static inline double eucl_avx2(const double* a, const double* b, ptrdiff_t n) {
    ptrdiff_t i = 0;
    double sum = 0.0;
#if defined(__AVX2__)
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    for (; i + 16 <= n; i += 16) {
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
    for (; i + 4 <= n; i += 4) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        s0 = _mm256_add_pd(s0, _mm256_mul_pd(d0, d0));
    }
    double t[4];
    _mm256_storeu_pd(t, s0);
    sum = t[0] + t[1] + t[2] + t[3];
#endif
    for (; i < n; ++i) {
        double d = a[i] - b[i];
        sum += d * d;
    }
    return sqrt(sum);
}

static inline double eucl_sq_avx2(const double* a, const double* b, ptrdiff_t n) {
    ptrdiff_t i = 0;
    double sum = 0.0;
#if defined(__AVX2__)
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    for (; i + 16 <= n; i += 16) {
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
    for (; i + 4 <= n; i += 4) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        s0 = _mm256_add_pd(s0, _mm256_mul_pd(d0, d0));
    }
    double t[4];
    _mm256_storeu_pd(t, s0);
    sum = t[0] + t[1] + t[2] + t[3];
#endif
    for (; i < n; ++i) {
        double d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}
#endif
