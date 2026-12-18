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

/* Quantize only to locate a safe interval. Mark every bucket touching a
   guard for the exact search, including ties, rounded cutoffs and NaNs.
   The same monotone map is used for both the guards and the samples. */
enum { TABLE_SIZE = 16384, LANES = 8, SEARCH = 255 };
/* The large-pool lookup stores one byte per level. Leave the small AVX2
   buffers unchanged and reserve SEARCH for the exact guard fallback. */
enum { LARGE_LEVELS = 128 };
_Static_assert(LARGE_LEVELS <= SEARCH, "lookup level collides with guard code");
static inline int bucket(double x) {
    if (x < -8.) return 0;
    if (!(x < 8.)) return TABLE_SIZE-1;
    int j = (int)((x+8.)*(TABLE_SIZE/16));
    return j < TABLE_SIZE ? j : TABLE_SIZE-1;
}

typedef struct {
    int rows;
    const int64_t *offset;
    const int32_t *index;
    const double *weight;
} Sparse;

static int make_table(uint8_t *table, int ncut, const double *lo, const double *hi,
                      const int64_t *mapping) {
    int start = 0;
    for (int j=0; j<ncut; ++j) {
        if (!isfinite(lo[j]) || !isfinite(hi[j])) return 0;
        int a = bucket(lo[j]), end = bucket(hi[j])+1;
        if (end < start || a >= end) return 0;
        if (a > start) memset(table+start, (int)mapping[j], a-start);
        memset(table+a, SEARCH, end-a);
        start = end;
    }
    memset(table+start, (int)mapping[ncut], TABLE_SIZE-start);
    table[TABLE_SIZE-1] = SEARCH;
    return 1;
}

static void score_sparse(const Sparse *sparse, const uint8_t *codes,
                         const double ranks[LANES][LARGE_LEVELS],
                         int batches, int b, double *out) {
    // Accumulate each output in original receiver order, vectorizing
    // over independent fields only. Zero coefficients add nothing.
    for (int r=0; r<sparse->rows; ++r) {
        double acc[LANES] = {0};
        for (int64_t j=sparse->offset[r]; j<sparse->offset[r+1]; ++j) {
            const uint8_t *code = codes+(size_t)sparse->index[j]*LANES;
            double a=sparse->weight[j];
            for (int t=0; t<LANES; ++t) acc[t] += a*ranks[t][code[t]];
        }
        memcpy(out+(size_t)r*batches+b, acc, sizeof(acc));
    }
}

static int transform_large(int n, int batches, int k, int ncut, int64_t si, int64_t sb,
        const double *z, const double *cum, const double *lo, const double *hi,
        const int64_t *mapping, const int64_t *outside, const double *contrast,
        int64_t *bins, double *out, const Sparse *sparse) {
    uint8_t table[TABLE_SIZE];
    if (!make_table(table, ncut, lo, hi, mapping)) return 0;

    /* Reuse the caller's int64 scratch as eight byte-sized codes per
       receiver. Keep each field's category counts and sum independent. */
    uint8_t *codes = (uint8_t *)bins;
    int64_t counts[LANES][LARGE_LEVELS];
    double ranks[LANES][LARGE_LEVELS];
    int b = 0;
    for (; b<=batches-LANES; b+=LANES) {
        for (int t=0; t<LANES; ++t)
            memcpy(counts[t], outside, (size_t)k*sizeof(*outside));
        for (int i=0; i<n; ++i) {
            const double *row = z+i*si+b*sb;
            if (sb == 1 && i < n-12) __builtin_prefetch(row+12*si, 0, 1);
            for (int t=0; t<LANES; ++t) {
                double x = row[t*sb];
                int level = table[bucket(x)];
                if (level == SEARCH) level = (int)mapping[bin(x,ncut,cum,lo,hi)];
                codes[(size_t)i*LANES+t] = (uint8_t)level;
                ++counts[t][level];
            }
        }
        for (int t=0; t<LANES; ++t) category_ranks(k, counts[t], ranks[t]);
        if (sparse) {
            score_sparse(sparse, codes, ranks, batches, b, out);
            continue;
        }
        double sums[LANES] = {0};
        for (int i=0; i<n; ++i) {
            for (int t=0; t<LANES; ++t) {
                double rank = ranks[t][codes[(size_t)i*LANES+t]];
                if (contrast) sums[t] += contrast[i]*rank;
                else out[(size_t)i*batches+b+t] = rank;
            }
        }
        if (contrast) memcpy(out+b, sums, sizeof(sums));
    }
    return b;
}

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
    if (n > MAX_RECEIVERS && batches >= LANES && k <= LARGE_LEVELS && ncut >= 2)
        b = transform_large(n,batches,k,ncut,si,sb,z,cum,lo,hi,mapping,outside,contrast,bins,out,NULL);
    else if (sb == 1 && batches >= 4 && n <= MAX_RECEIVERS && k <= MAX_LEVELS &&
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

/* Restore each unique-site spatial row once, then immediately classify a
   cache-sized slab. Only byte codes survive until all ranks are known. */
int spatial_score_rows(int n, int w, const int64_t *restore, const double *work,
        const double *eps, double root, double noise, int k, int ncut, const double *cum,
        const double *lo, const double *hi, const int64_t *mapping, const int64_t *outside,
        const double *contrast, int rows, const int64_t *offset, const int32_t *index,
        const double *weight, uint8_t *codes, double *out) {
#ifdef LUCENT_VECTOR_BINS
    enum { TILE = 128, WIDTH = 64 };
    uint8_t table[TABLE_SIZE];
    if (w < LANES || w > WIDTH || w % LANES || k > LARGE_LEVELS || ncut < 2 ||
        !make_table(table, ncut, lo, hi, mapping)) return 0;
    int64_t counts[WIDTH][LARGE_LEVELS];
    double ranks[LANES][LARGE_LEVELS], slab[TILE*WIDTH];
    for (int t=0; t<w; ++t)
        memcpy(counts[t], outside, (size_t)k*sizeof(*outside));
    for (int from=0; from<n; from+=TILE) {
        const int to = from+TILE < n ? from+TILE : n;
        for (int i=from; i<to; ++i) {
            const double *row = work+(size_t)restore[i]*w;
            const double *ind = eps+n+i;
            double *dst = slab+(i-from)*w;
            for (int t=0; t<w; ++t)
                dst[t] = row[t]*root + noise*ind[(size_t)t*2*n];
        }
        for (int b=0; b<w; b+=LANES) {
            uint8_t *dst = codes+(size_t)b*n;
            for (int i=from; i<to; ++i) {
                const double *row = slab+(i-from)*w+b;
                for (int t=0; t<LANES; ++t) {
                    double x = row[t];
                    int level = table[bucket(x)];
                    if (level == SEARCH) level = (int)mapping[bin(x,ncut,cum,lo,hi)];
                    dst[(size_t)i*LANES+t] = (uint8_t)level;
                    ++counts[b+t][level];
                }
            }
        }
    }
    for (int b=0; b<w; b+=LANES) {
        for (int t=0; t<LANES; ++t) category_ranks(k, counts[b+t], ranks[t]);
        double sums[LANES] = {0};
        const uint8_t *src = codes+(size_t)b*n;
        if (offset) {
            Sparse sparse = {rows, offset, index, weight};
            score_sparse(&sparse, src, ranks, w, b, out);
            continue;
        }
        for (int i=0; i<n; ++i)
            for (int t=0; t<LANES; ++t)
                sums[t] += contrast[i]*ranks[t][src[(size_t)i*LANES+t]];
        memcpy(out+b, sums, sizeof(sums));
    }
    return 1;
#else
    return 0;
#endif
}

int sparse_scores(int n, int batches, int k, int ncut, int rows, int64_t si, int64_t sb,
                  const double *z, const double *cum, const double *lo, const double *hi,
                  const int64_t *mapping, const int64_t *outside, int64_t *bins,
                  const int64_t *offset, const int32_t *index, const double *weight,
                  double *out) {
#ifdef LUCENT_VECTOR_BINS
    if (k <= LARGE_LEVELS && ncut >= 2 && batches >= LANES && batches % LANES == 0) {
        Sparse sparse = {rows, offset, index, weight};
        return transform_large(n,batches,k,ncut,si,sb,z,cum,lo,hi,mapping,outside,
                               NULL,bins,out,&sparse) == batches;
    }
#endif
    return 0;
}
