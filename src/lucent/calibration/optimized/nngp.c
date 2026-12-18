// Exact Gaussian conditionals on the supplied ordered subsets, no jitter or variance clipping.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
static inline double kernel(const double *xy,int i,int j,double h) {
    double u=xy[2*i]-xy[2*j], v=xy[2*i+1]-xy[2*j+1];
    return exp(-sqrt(u*u+v*v)/h);
}
// Each row stores m earlier sites. Solve K_NN b=K_Ni with Cholesky, store sqrt(F_i).
int factor(int begin,int end,int m,double h,const double *xy,const int32_t *parents,double *weights,double *sd){
    double *L=malloc((size_t)m*m*sizeof(double)),*t=malloc(m*sizeof(double));
    if(!L || !t){free(L);free(t);return -1;}
    int error=0;
    for(int i=begin;i<end;++i) {
        int s=i<m?i:m;
        const int32_t *p=parents+(size_t)i*m;
        double *b=weights+(size_t)i*m;
        double v=1.;
        for(int j=0;j<s;++j)
            if(p[j]<0 || p[j]>=i){ error=i+1;goto end; }
        // Store each Cholesky column contiguously. Independent entries can
        // be vectorized; each entry still subtracts terms in ascending order.
        for(int j=0;j<s;++j){
            double *col=L+j*m, r=kernel(xy,i,p[j],h);
            col[j]=1.;
            for(int a=j+1;a<s;++a)col[a]=kernel(xy,p[a],p[j],h);
            for(int k=0;k<j;++k){
                const double *prev=L+k*m;
                double z=prev[j];
                for(int a=j;a<s;++a)col[a]-=prev[a]*z;
                r-=z*t[k];
            }
            if(!(col[j]>0.)){error=i+1;goto end;}
            col[j]=sqrt(col[j]);
            for(int a=j+1;a<s;++a)col[a]/=col[j];
            t[j]=r/col[j];v-=t[j]*t[j];
        }
        if(!(v>0.)||!isfinite(v)){error=i+1;goto end;}
        sd[i]=sqrt(v);
        for(int j=s-1;j>=0;--j){
            double r=t[j];
            for(int k=j+1;k<s;++k)r-=L[j*m+k]*b[k];
            b[j]=r/L[j*m+j];
        }
    }
    end: free(L);free(t);return error;
}
// Visit spatially close roots together. Iterative postorder puts every
// predecessor before its children, without reordering the terms of a sum.
// Keep the first m sites fixed: only these rows have fewer than m parents.
int execution_order(int n, int m, const int32_t *parents, const int32_t *roots,
                    int32_t *order) {
    if (m < 1 || m >= n || m > 64) return -1;
    int32_t *stack = malloc((size_t)n * sizeof(*stack));
    uint8_t *cursor = calloc((size_t)n, sizeof(*cursor));
    int result = -1;
    if (!stack || !cursor) goto finish;
    const int done = m + 1;
    for (int i = 0; i < m; ++i) {
        order[i] = i;
        cursor[i] = done;
    }
    int next = m;
    for (int i = 0; i < n; ++i) {
        int root = roots[i];
        if (root < 0 || root >= n) goto finish;
        if (cursor[root] == done) continue;
        int depth = 1;
        stack[0] = root;
        while (depth) {
            int v = stack[depth - 1];
            if (cursor[v] == m) {
                cursor[v] = done;
                order[next++] = v;
                --depth;
            } else {
                int p = parents[(size_t)v*m + cursor[v]++];
                if (p < 0 || p >= v) goto finish;
                if (cursor[p] != done) stack[depth++] = p;
            }
        }
    }
    if (next == n) result = 0;
finish:
    free(cursor);
    free(stack);
    return result;
}

// Fixed-width inner batches let the compiler retain each output in registers.
// Preserve the original order of the conditional sum, including rounding.
#define DEFINE_BATCH(W) \
static inline void batch##W(int n, int m, const int32_t *parents, \
                            const double *weights, const double *sd, double *z){ \
    for (int i=0; i<n; ++i){ \
        double acc[W]; \
        for (int k=0; k<W; ++k) acc[k] = sd[i] * z[(size_t)i*W+k]; \
        int count = i < m ? i : m; \
        for (int j=0; j<count; ++j){ \
            size_t id = (size_t)i*m+j; \
            const double *row = z+(size_t)parents[id]*W; \
            const double a=weights[id]; \
            for (int k=0; k<W; ++k) acc[k] += a * row[k]; \
        } \
        for (int k=0; k<W; ++k) z[(size_t)i*W+k] = acc[k]; \
    } \
}
DEFINE_BATCH(1)
DEFINE_BATCH(8)
DEFINE_BATCH(16)
DEFINE_BATCH(32)
#ifndef __AVX2__
DEFINE_BATCH(64)
#else
// A full block needs 16 AVX2 registers just for the accumulators. Tile
// independent columns so the compiler has room for the weights and products.
// As in batch1, visit parents in order and keep multiply and add separate.
static void batch64(int n, int m, const int32_t *parents, const double *weights,
                    const double *sd, double *z) {
    for (int i=0; i<n; ++i) {
        const int count = i<m ? i : m;
        for (int h=0; h<64; h+=32) {
            double *dst = z+(size_t)i*64+h;
            __m256d acc[8];
            for (int t=0; t<8; ++t)
                acc[t] = _mm256_mul_pd(_mm256_set1_pd(sd[i]), _mm256_loadu_pd(dst+4*t));
            for (int j=0; j<count; ++j) {
                size_t id = (size_t)i*m+j;
                const double *src = z+(size_t)parents[id]*64+h;
                __m256d a = _mm256_set1_pd(weights[id]);
                for (int t=0; t<8; ++t)
                    acc[t] = _mm256_add_pd(acc[t], _mm256_mul_pd(a, _mm256_loadu_pd(src+4*t)));
            }
            for (int t=0; t<8; ++t) _mm256_storeu_pd(dst+4*t, acc[t]);
        }
    }
}

// On hosts with wider registers the same eight accumulators cover all 64
// fields. Only this function requires AVX-512; dispatch once per block.
__attribute__((target("avx512f")))
static void wide64(int n, int m, const int32_t *parents, const double *weights,
                   const double *sd, double *z) {
    for (int i=0; i<n; ++i) {
        const int count = i<m ? i : m;
        double *dst = z+(size_t)i*64;
        __m512d acc[8];
        for (int t=0; t<8; ++t)
            acc[t] = _mm512_mul_pd(_mm512_set1_pd(sd[i]), _mm512_loadu_pd(dst+8*t));
        for (int j=0; j<count; ++j) {
            size_t id = (size_t)i*m+j;
            const double *src = z+(size_t)parents[id]*64;
            __m512d a = _mm512_set1_pd(weights[id]);
            for (int t=0; t<8; ++t)
                acc[t] = _mm512_add_pd(acc[t], _mm512_mul_pd(a, _mm512_loadu_pd(src+8*t)));
        }
        for (int t=0; t<8; ++t) _mm512_storeu_pd(dst+8*t, acc[t]);
    }
}
#endif

// Forward substitution. Rows depend on earlier rows, fields are independent.
void apply(int n,int m,int w,const int32_t *pp,const double *bb,const double *sd,double *z){
    switch(w) {
        case 1:  batch1(n,m,pp,bb,sd,z); return;
        case 8:  batch8(n,m,pp,bb,sd,z); return;
        case 16: batch16(n,m,pp,bb,sd,z); return;
        case 32: batch32(n,m,pp,bb,sd,z); return;
        case 64:
#ifdef __AVX2__
            if (__builtin_cpu_supports("avx512f")) {
                wide64(n,m,pp,bb,sd,z);
                return;
            }
#endif
            batch64(n,m,pp,bb,sd,z);
            return;
    }
    for(int i=0;i<n;++i) {
        double *v=z+(size_t)i*w;
        const int32_t *p=pp+(size_t)i*m;
        const double *b=bb+(size_t)i*m;
        for(int k=0;k<w;++k)v[k]*=sd[i];
        const int s=i<m?i:m;
        for(int j=0;j<s;++j) {
            double *q=z+(size_t)p[j]*w, r=b[j];
            for(int k=0;k<w;++k)v[k]+=r*q[k];
        }
    }
}

// Standard innovations are F-contiguous: each column holds the spatial
// innovations followed by independent noise in the original receiver order.
// Only work and out are written. A repeated site has one spatial row but
// retains the distinct noise of each receiver in the final pass.
void project_fields(int n, int sites, int m, int w,
                    const int32_t *parents, const double *weights, const double *sd,
                    const int64_t *restore, const int64_t *first, const int64_t *inverse,
                    const double *eps, double root, double noise,
                    double *restrict work, double *restrict out) {
    const size_t stride = (size_t)n*2;
    for (int i=0; i<sites; ++i) {
        const double *src = eps + (first ? first[i] : i);
        double *dst = work + (size_t)restore[i]*w;
        for (int t=0; t<w; ++t) dst[t] = src[t*stride];
    }
    apply(sites, m, w, parents, weights, sd, work);
    if (!out) return;  // The tiled scorer restores rows and adds noise itself.
    for (int i=0; i<n; ++i) {
        const double *row = work + (size_t)restore[inverse ? inverse[i] : i]*w;
        double *dst = out + (size_t)i*w;
        const double *independent = eps + n + i;
        for (int t=0; t<w; ++t)
            dst[t] = row[t]*root + noise*independent[t*stride];
    }
}

// Two passes over disjoint row intervals of the condensed distance vector.
// A private histogram per worker keeps the first pass free of atomic updates.
// The second pass writes original distances and global indices, in stable order.
int64_t scan(int n, int begin, int end, int bins, double scale, const double *xy,
             int64_t *hist, const uint8_t *keep, int64_t capacity,
             int64_t *indices, double *distances) {
    int64_t written = 0;
    for (int i = begin; i < end; ++i) {
        int64_t start = (int64_t)i * (2LL*n-i-1) / 2;
        for (int j = i+1; j < n; ++j) {
            double dx = xy[2*i] - xy[2*j], dy = xy[2*i+1] - xy[2*j+1];
            double d = sqrt(dx*dx + dy*dy);
            if (!isfinite(d)) return -1;
            int bin = (int)(d * scale);
            if (bin < 0 || bin >= bins) return -1;
            if (hist) {
                ++hist[bin];
            } else if (keep[bin]) {
                if (written >= capacity) return -1;
                indices[written] = start + j-i-1;
                distances[written++] = d;
            }
        }
    }
    return written;
}
