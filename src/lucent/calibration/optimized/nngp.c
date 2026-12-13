// Exact Gaussian conditionals on the supplied ordered subsets, no jitter or variance clipping.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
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
        for(int j=0;j<s;++j){
            if(p[j]<0 || p[j]>=i){ error=i+1;goto end; }
            double *l=L+j*m, r=kernel(xy,i,p[j],h);
            for(int k=0;k<j;++k) {
                double z=kernel(xy,p[j],p[k],h);
                double *lk=L+k*m;
                for(int d=0;d<k;++d)z-=l[d]*lk[d];
                l[k]=z/lk[k];r-=l[k]*t[k];
            }
            double diag=1.;
            for(int d=0;d<j;++d)diag-=l[d]*l[d];
            if(!(diag>0.)){error=i+1;goto end;}
            l[j]=sqrt(diag);t[j]=r/l[j];v-=t[j]*t[j];
        }
        if(!(v>0.)||!isfinite(v)){error=i+1;goto end;}
        sd[i]=sqrt(v);
        for(int j=s-1;j>=0;--j){
            double r=t[j];
            for(int k=j+1;k<s;++k)r-=L[k*m+j]*b[k];
            b[j]=r/L[j*m+j];
        }
    }
    end: free(L);free(t);return error;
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
DEFINE_BATCH(64)

// Forward substitution. Rows depend on earlier rows, fields are independent.
void apply(int n,int m,int w,const int32_t *pp,const double *bb,const double *sd,double *z){
    switch(w) {
        case 1:  batch1(n,m,pp,bb,sd,z); return;
        case 8:  batch8(n,m,pp,bb,sd,z); return;
        case 16: batch16(n,m,pp,bb,sd,z); return;
        case 32: batch32(n,m,pp,bb,sd,z); return;
        case 64: batch64(n,m,pp,bb,sd,z); return;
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
