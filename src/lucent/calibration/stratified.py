"""Shared spatial copula with a discrete marginal for each receiver stratum."""
import numpy as np
from scipy.special import ndtri

from .copula import rectangle
from .rectangles import fast_rectangle


class StratifiedBackend:
    def __init__(self, base, strata):
        self.base = base
        self.split_innovations = getattr(base, "split_innovations", False)
        _, self.strata = np.unique(strata, return_inverse=True)
        if self.strata.shape != (base.geom.n,):
            raise ValueError('receiver strata must cover the full receiver pool')
        self.rows = [np.flatnonzero(self.strata == s) for s in range(self.strata.max() + 1)]

    def fit(self, raw):
        values = np.union1d(0, raw)
        labels = np.searchsorted(values, raw)
        cdf = np.zeros((len(self.rows), len(values) + 1))
        for s, rows in enumerate(self.rows):
            frequencies = np.bincount(labels[rows], minlength=len(values))
            cdf[s, 1:] = frequencies.cumsum() / len(rows)
        i, j = self.base.geom.pairs.T
        lo, hi = cdf[self.strata, labels], cdf[self.strata, labels + 1]
        bounds = np.stack((lo[i], hi[i], lo[j], hi[j]))
        keys = np.vstack((self.base.distance_ids, bounds.view(np.int64)))
        # Stable lexicographic ordering preserves each directed rectangle's
        # first representative and the order of the weighted likelihood sum.
        order = np.lexsort(keys[::-1])
        ordered = keys[:, order]
        starts = np.r_[0, 1 + np.flatnonzero(np.any(ordered[:, 1:] != ordered[:, :-1], axis=0))]
        first = order[starts]
        weight = np.diff(np.r_[starts, len(order)])
        limits = bounds[:, None, first]
        rho = self.base.geom.rho[:, first]

        def likelihood(indices, high_order=False):
            kernel = rectangle if high_order else fast_rectangle
            probabilities = self.base.probability(kernel, *limits, rho[indices],
                                                  256 if high_order else None)
            return np.log(probabilities) @ weight

        scores = likelihood(slice(None))
        best = np.argsort(-scores, kind='stable')[:2]
        check = likelihood(best, True)
        if (np.max(np.abs(check - scores[best])) > .02 or np.argmax(check) != 0
                or scores[best[0]] - scores[best[1]] < 1e-7):
            winner = np.argmax(likelihood(slice(None), True))
        else:
            winner = best[0]
        return dict(shape=int(winner), values=values, cuts=ndtri(cdf[:, 1:-1]))

    def bootstrap(self, fit, innovations):
        field = self.base.project(fit, innovations)
        counts = np.empty(field.shape, dtype=fit['values'].dtype)
        for s, rows in enumerate(self.rows):
            levels = np.searchsorted(fit['cuts'][s], field[rows], side='left')
            counts[rows] = fit['values'][levels]
        return counts


class SharedStratifiedFits(StratifiedBackend):
    """Reuse exact count-field fits between two contrasts with identical strata."""

    def __init__(self, base, strata):
        super().__init__(base, strata)
        self.saved = {}
        self.remaining_bytes = 16 * 1024**2
        self.replaying = False

    def fit(self, raw):
        if not self.replaying and self.remaining_bytes < raw.nbytes:
            return super().fit(raw)
        key = (raw.dtype.str, raw.tobytes())
        if key in self.saved:
            return self.saved[key]
        fitted = super().fit(raw)
        if not self.replaying:
            size = raw.nbytes + fitted['values'].nbytes + fitted['cuts'].nbytes + 1024
            if size <= self.remaining_bytes:
                self.saved[key] = fitted
                self.remaining_bytes -= size
        return fitted
