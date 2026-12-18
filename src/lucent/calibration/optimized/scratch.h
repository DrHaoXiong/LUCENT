#ifndef LUCENT_SCRATCH_H
#define LUCENT_SCRATCH_H
#include <stdlib.h>

/* Bounds, rectangles and quadrature run consecutively on each worker.
   None keeps pointers into this area beyond the call. */
typedef struct { void *data; size_t capacity; } FitScratch;

static inline void *fit_reserve(FitScratch *s, size_t bytes) {
    if (!s) return malloc(bytes);
    if (bytes > s->capacity) {
        void *p = realloc(s->data, bytes);
        if (!p) return NULL;
        s->data = p;
        s->capacity = bytes;
    }
    return s->data;
}
#endif
