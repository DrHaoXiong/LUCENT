/* C11, binary64. Reference calls come from the same SciPy build as the CAD sampler. */
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(LUCENT_SCALAR_ONLY)
#define LUCENT_VECTOR_BINS 1
#include <immintrin.h>
#endif

typedef double (*special_fn)(double, int);
static special_fn normal_cdf, normal_quantile;

void bind_normal(special_fn cdf, special_fn quantile) {
    normal_cdf = cdf;
    normal_quantile = quantile;
}

/* Use the original rounded CDF inside the guard interval, including its ends.
   This covers the plateau of ndtr near 0.5 as well as ordinary rounded ties. */
void prepare_guards(int n, const double *cum, double *lo, double *hi) {
    const double margin = 64.0 * DBL_EPSILON;
    for (int j=0; j<n; ++j) {
        double p = cum[j];
        lo[j] = -INFINITY;
        hi[j] = INFINITY;
        if (p > margin && p < 1.0-margin) {
            double a = normal_quantile(p-margin,1);
            double b = normal_quantile(p+margin,1);
            if (normal_cdf(a,1) < p && normal_cdf(b,1) > p) {
                lo[j] = a;
                hi[j] = b;
            }
        }
    }
}

static inline int below(double z, int j, const double *cum, const double *lo, const double *hi) {
    if (z < lo[j]) return 1;
    if (z > hi[j]) return 0;
    return normal_cdf(z,1) <= cum[j];
}

static inline int bin(double z, int ncut, const double *cum, const double *lo, const double *hi) {
    if (ncut == 0 || below(z,0,cum,lo,hi)) return 0;
    int l=1, r=ncut;
    while (l<r) {
        int mid=l+(r-l)/2;
        if (below(z,mid,cum,lo,hi)) r=mid;
        else l=mid+1;
    }
    return l;
}

void labels(int n, const double *z, int ncut, const double *cum, const double *lo,
            const double *hi, int64_t *out) {
    for (int i=0; i<n; ++i) out[i]=bin(z[i],ncut,cum,lo,hi);
}

static void category_ranks(int k, const int64_t *counts, double *ranks) {
    int64_t total=0, prefix=0;
    for (int j=1; j<k; ++j) total+=counts[j];
    ranks[0]=0.0;
    for (int j=1; j<k; ++j) {
        prefix+=counts[j];
        ranks[j]=(prefix-0.5*counts[j]+0.5)/(total>0 ? total : 1);
    }
}

#ifdef LUCENT_VECTOR_BINS
/* Bound the stack scratch independently of the caller's pool and support. */
enum { MAX_RECEIVERS = 1024, MAX_LEVELS = 64, MAX_CUTS = 16 };

__attribute__((target("avx2")))
static int transform_four_fields(int n, int batches, int k, int ncut, int64_t si,
        const double *z, const double *cum, const double *lo, const double *hi,
        const int64_t *mapping, const int64_t *outside, const double *contrast, double *out) {
    uint8_t bins[MAX_RECEIVERS][4];
    int64_t counts[4][MAX_LEVELS];
    double ranks[4][MAX_LEVELS];
    int b = 0;
    for (; b <= batches-4; b+=4) {
        for (int lane=0; lane<4; ++lane)
            memcpy(counts[lane], outside, (size_t)k*sizeof(*outside));
        for (int i=0; i<n; ++i) {
            const double *row = z+i*si+b;
            __m256d value = _mm256_loadu_pd(row);
            __m256i index = _mm256_setzero_si256();
            __m256d guarded = _mm256_setzero_pd();
            for (int j=0; j<ncut; ++j) {
                __m256d above = _mm256_cmp_pd(value, _mm256_set1_pd(hi[j]), _CMP_GT_OQ);
                __m256d below_lo = _mm256_cmp_pd(value, _mm256_set1_pd(lo[j]), _CMP_LT_OQ);
                index = _mm256_sub_epi64(index, _mm256_castpd_si256(above));
                /* Both comparisons are false on a guard boundary or NaN. */
                guarded = _mm256_or_pd(guarded, _mm256_andnot_pd(_mm256_or_pd(above, below_lo),
                                          _mm256_castsi256_pd(_mm256_set1_epi64x(-1))));
            }
            int64_t local[4];
            _mm256_storeu_si256((__m256i *)local, index);
            int mask = _mm256_movemask_pd(guarded);
            for (int lane=0; lane<4; ++lane) {
                if (mask & (1<<lane)) local[lane] = bin(row[lane], ncut, cum, lo, hi);
                uint8_t level = (uint8_t)mapping[local[lane]];
                bins[i][lane] = level;
                ++counts[lane][level];
            }
        }
        for (int lane=0; lane<4; ++lane) category_ranks(k, counts[lane], ranks[lane]);
        double sums[4] = {0};
        for (int i=0; i<n; ++i) {
            for (int lane=0; lane<4; ++lane) {
                double rank = ranks[lane][bins[i][lane]];
                if (contrast) sums[lane] += contrast[i]*rank;
                else out[(size_t)i*batches+b+lane] = rank;
            }
        }
        if (contrast) memcpy(out+b, sums, sizeof(sums));
    }
    return b;
}
#endif

/* Read one projected field, count its section-wide categories, then produce either
   a scalar contrast or the receiver-by-field matrix consumed by all contrasts. */
void transform(int n, int batches, int k, int ncut, int64_t si, int64_t sb,
               const double *z, const double *cum, const double *lo, const double *hi,
               const int64_t *mapping, const int64_t *outside, const double *contrast,
               int64_t *bins, int64_t *counts, double *ranks, double *out) {
    int b = 0;
#ifdef LUCENT_VECTOR_BINS
    if (sb == 1 && batches >= 4 && n <= MAX_RECEIVERS && k <= MAX_LEVELS &&
            ncut >= 2 && ncut <= MAX_CUTS && __builtin_cpu_supports("avx2"))
        b = transform_four_fields(n, batches, k, ncut, si, z, cum, lo, hi,
                                  mapping, outside, contrast, out);
#endif
    for (; b<batches; ++b) {
        for (int j=0; j<k; ++j) counts[j]=outside[j];
        for (int i=0; i<n; ++i) {
            bins[i]=mapping[bin(z[i*si+b*sb],ncut,cum,lo,hi)];
            ++counts[bins[i]];
        }
        category_ranks(k, counts, ranks);
        if (contrast) {
            double s=0.0;
            for (int i=0; i<n; ++i) s+=contrast[i]*ranks[bins[i]];
            out[b]=s;
        } else {
            for (int i=0; i<n; ++i) out[(size_t)i*batches+b]=ranks[bins[i]];
        }
    }
}
