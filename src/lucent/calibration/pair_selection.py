"""Exact order statistics of positive float64 distances, including stable ties."""
import numpy as np
from scipy.spatial.distance import cdist


def _blocks(xy):
    """Contiguous pieces of the SciPy condensed upper triangle, in row order."""
    n = len(xy)
    start = 0
    while start < n - 1:
        end = min(n - 1, start + max(1, 262144 // (n - start)))
        rect = cdist(xy[start:end], xy[start+1:])
        yield np.concatenate([row[i:] for i, row in enumerate(rect)])
        start = end


_MAX_CANDIDATES = 1 << 19


def _select_candidates(xy, keep, ranks):
    """Sort the original float64 distances, retaining condensed order for ties."""
    parts = []
    offset = 0
    for distances in _blocks(xy):
        ids = np.flatnonzero(keep(distances))
        parts.append((distances[ids], offset + ids))
        offset += len(distances)
    distances = np.concatenate([part[0] for part in parts])
    indices = np.concatenate([part[1] for part in parts])
    take = np.argsort(distances, kind="stable")[ranks]
    return indices[take], distances[take]


def _uniform_bins(xy, ranks):
    # A bounding-box diagonal bounds every distance. The bins only locate
    # ranges of ranks: no rounded distance enters either the sort or the fit.
    upper = cdist(np.min(xy, axis=0, keepdims=True), np.max(xy, axis=0, keepdims=True))[0, 0]
    if not 0 < upper < np.inf:
        return None
    size = len(xy) * (len(xy)-1) // 2
    # Aim for 256 pairs per bin, with at most 8 MiB of histogram storage.
    bins = min(1 << 20, max(1 << 14, size // 256))
    scale = (bins-1) / upper

    def bucket(distances):
        return (distances * scale).astype(np.intp)

    counts = np.zeros(bins, dtype=np.int64)
    for distances in _blocks(xy):
        counts += np.bincount(bucket(distances), minlength=bins)
    ends = counts.cumsum()
    targets = np.searchsorted(ends, ranks, side="right")
    wanted = np.zeros(bins, dtype=bool)
    wanted[targets] = True
    if counts[wanted].sum() > _MAX_CANDIDATES:
        return None
    # Remove precisely the number of earlier pairs in discarded bins.
    counts[wanted] = 0
    local = ranks - counts.cumsum()[targets]
    return _select_candidates(xy, lambda d: wanted[bucket(d)], local)


def ranked_pairs(xy, ranks):
    """Return condensed indices and distances at requested stable-sort ranks."""
    ranks = np.asarray(ranks, dtype=np.int64)
    result = _uniform_bins(xy, ranks)
    if result is not None:
        return result
    # Large, highly clustered or tied candidate sets require finer prefixes.
    # Identify occupied prefixes containing requested ranks. A compact histogram
    # refines only those prefixes; even a grid containing millions of ties fits.
    local = ranks.copy()
    prefix = np.zeros(len(local), dtype=np.uint64)
    tables = []

    def bucket(bits, shift, width):
        digit = ((bits >> shift) & (width-1)).astype(np.intp)
        if not tables:
            return digit
        parent = 0
        for level, radix, lookup in tables:
            part = ((bits >> level) & (radix-1)).astype(np.intp)
            parent = lookup[parent * radix + part]
        return parent * width + digit

    for shift in (44, 36, 28, 20, 12, 4, 0):
        previous, inverse = np.unique(prefix, return_inverse=True)
        previous_shift = 64 if shift == 44 else (4 if shift == 0 else shift + 8)
        width = 1 << (previous_shift - shift)
        # Bucket zero in each lookup stands for every unrequested parent.
        hist = np.zeros((len(previous) + bool(tables)) * width, dtype=np.int64)
        for distances in _blocks(xy):
            bins = bucket(distances.view(np.uint64), shift, width)
            if len(bins):
                # Update touched bins only; the first histogram spans 2^20 bins.
                low, high = int(bins.min()), int(bins.max())
                hist[low:high+1] += np.bincount(bins-low, minlength=high-low+1)
        sums = hist.reshape(-1,width).cumsum(axis=1)
        for group in range(len(previous)):
            rows = np.flatnonzero(inverse == group)
            cumulative = sums[group + bool(tables)]
            child = np.searchsorted(cumulative, local[rows], side='right')
            local[rows] -= np.where(child, cumulative[child-1], 0)
            prefix[rows] = previous[group]*np.uint64(width) + child.astype(np.uint64)
        # Once the candidate bins fit comfortably in memory, collect them in
        # original order and sort just this subset. Otherwise refine further.
        selected, first, groups = np.unique(prefix, return_index=True, return_inverse=True)
        slots = (inverse[first]+bool(tables))*width + (selected % width).astype(np.intp)
        sizes = hist[slots]
        lookup = np.zeros(len(hist), dtype=np.int32)
        lookup[slots] = np.arange(1,len(selected)+1)
        if sizes.sum() <= _MAX_CANDIDATES or shift == 0:
            break
        tables.append((shift,width,lookup))
    if shift:
        def keep(distances):
            return lookup[bucket(distances.view(np.uint64), shift, width)] != 0
        return _select_candidates(xy, keep, (sizes.cumsum()-sizes)[groups] + local)

    # All bits are known. Resolve within-value ranks in bounded chunks.
    indices = np.empty(len(ranks), dtype=np.int64)
    seen = np.zeros(len(selected),dtype=np.int64)
    offset = 0
    for dist in _blocks(xy):
        key = dist.view(np.uint64)
        mask = lookup[bucket(dist.view(np.uint64), shift, width)] != 0
        ids = np.flatnonzero(mask)
        if len(ids):
            order = np.argsort(key[ids], kind='stable')
            ids = ids[order]
            sorted_keys = key[ids]
            begin = np.searchsorted(sorted_keys, selected)
            counts = np.searchsorted(sorted_keys, selected, side='right') - begin
            idx = local - seen[groups]
            take = (idx >= 0) & (idx < counts[groups])
            indices[take] = offset + ids[begin[groups[take]] + idx[take]]
            seen += counts
        offset += len(dist)
    return indices, prefix.view(np.float64)
