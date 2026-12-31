"""Prepare ordered tissue hypotheses from full-section counts and geometry."""
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from .calibration import CountCalibrationConfig, calibrate_count_reference
from .calibration.copula import CountGeometry, GRID_FRACTIONS, GRID_RANGES
from .calibration.geometry import LazyGeometryModel
from .calibration.backend import CPUBackend
from .provenance import parse_subunits


def aggregate_complex_counts(counts, method='min'):
    """Aggregate multi-subunit integer counts into a zero-preserving integer count vector.

    Supported methods:
      - 'min': limiting-subunit minimum min_m X_{i,m}
      - 'geom': zero-preserving rounded geometric mean,
        max(1, round((prod_m X_{i,m})**(1/M))) when all subunits are positive, else 0.
    """
    if method not in ('min', 'geom'):
        raise ValueError("complex aggregation method must be 'min' or 'geom'")
    arr = np.asarray(counts)
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError('complex counts must be a 2D array with at least one subunit column')
    if arr.dtype.kind in 'iu':
        invalid = arr.dtype.kind == 'i' and arr.size > 0 and arr.min() < 0
    else:
        invalid = (not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all()
                   or np.any(arr < 0) or np.any(arr != np.rint(arr)))
    if invalid:
        raise ValueError('complex counts must be finite nonnegative integer-valued measurements')
    if not len(arr):
        return np.zeros(0, dtype=np.int64)
    if arr.shape[1] == 1:
        return arr[:, 0].copy() if arr.dtype.kind in 'iu' else np.rint(arr[:, 0]).astype(np.int64)
    if method == 'min':
        out = arr.min(axis=1)
        return out if out.dtype.kind in 'iu' else np.rint(out).astype(np.int64)
    out = np.zeros(len(arr), dtype=np.int64)
    positive = np.all(arr > 0, axis=1)
    if np.any(positive):
        geom = np.exp(np.mean(np.log(arr[positive].astype(np.float64)), axis=1))
        out[positive] = np.maximum(1, np.rint(geom).astype(np.int64))
    return out


@dataclass
class SpatialData:
    """Whole-section raw counts and directed edges; rows are spots or cells."""
    counts: np.ndarray
    genes: np.ndarray
    coordinates: np.ndarray
    labels: np.ndarray
    sender: np.ndarray
    receiver: np.ndarray
    anatomy: np.ndarray | None = None
    composition: np.ndarray | None = None
    total_depth: np.ndarray | None = None
    coordinates_um: np.ndarray | None = None
    derived_genes: np.ndarray | None = None

    def __post_init__(self):
        self.counts = np.asarray(self.counts)
        self.genes = np.asarray(self.genes, dtype=str)
        self.coordinates = np.asarray(self.coordinates, dtype=float)
        self.labels = np.asarray(self.labels, dtype=str)
        self.sender = np.asarray(self.sender)
        self.receiver = np.asarray(self.receiver)
        n = len(self.coordinates)
        if self.coordinates.shape != (n, 2) or not np.isfinite(self.coordinates).all():
            raise ValueError('coordinates must be a finite n-by-2 array')
        if self.counts.shape != (n, len(self.genes)) or self.labels.shape != (n,):
            raise ValueError('counts, genes, coordinates and labels must align')
        if self.genes.ndim != 1 or len(set(self.genes)) != len(self.genes):
            raise ValueError('genes must be a unique one-dimensional array')
        if any(not x.strip() for x in self.genes) or any(not x.strip() for x in np.unique(self.labels)):
            raise ValueError('genes and labels must be nonempty')
        if self.counts.dtype.kind in 'iu':
            invalid_counts = (self.counts.dtype.kind == 'i' and self.counts.size > 0
                              and self.counts.min() < 0)
        else:
            invalid_counts = (not np.issubdtype(self.counts.dtype, np.number) or
                              not np.isfinite(self.counts).all() or np.any(self.counts < 0) or
                              np.any(self.counts != np.rint(self.counts)))
        if invalid_counts:
            raise ValueError('counts must be finite nonnegative integer-valued measurements')
        if self.sender.ndim != 1 or self.receiver.shape != self.sender.shape:
            raise ValueError('sender and receiver must be aligned edge-index vectors')
        for index in (self.sender, self.receiver):
            if not np.issubdtype(index.dtype, np.integer) or np.any(index < 0) or np.any(index >= n):
                raise ValueError('edges must contain valid integer row indices')
        if np.any(self.sender == self.receiver) or _has_duplicate_edges(self.sender, self.receiver, n):
            raise ValueError('edges must be distinct directed non-self edges')
        if self.anatomy is not None:
            self.anatomy = np.asarray(self.anatomy)
            if self.anatomy.shape != (n,) or self.anatomy.dtype.kind not in 'US':
                raise ValueError('anatomy must contain a named stratum for each observation')
            self.anatomy = self.anatomy.astype(str, copy=False)
            if any(not name.strip() for name in np.unique(self.anatomy)):
                raise ValueError('anatomy must contain a named stratum for each observation')
        if self.derived_genes is not None:
            self.derived_genes = np.asarray(self.derived_genes, dtype=str)
            if (self.derived_genes.ndim != 1 or len(set(self.derived_genes)) != len(self.derived_genes)
                    or not set(self.derived_genes).issubset(set(self.genes))):
                raise ValueError('derived_genes must be unique identifiers present in genes')
        if self.total_depth is not None:
            self.total_depth = np.asarray(self.total_depth, dtype=float)
            derived = set(self.derived_genes.tolist()) if self.derived_genes is not None else set()
            base_mask = np.array([g not in derived for g in self.genes], dtype=bool)
            base_sum = (self.counts[:, base_mask].sum(axis=1, dtype=float)
                        if base_mask.any() else np.zeros(n, dtype=float))
            row_max = (self.counts.max(axis=1).astype(float)
                       if self.counts.shape[1] else np.zeros(n, dtype=float))
            if (self.total_depth.shape != (n,) or not np.isfinite(self.total_depth).all()
                    or np.any(self.total_depth < base_sum) or np.any(self.total_depth < row_max)):
                raise ValueError('total_depth must cover all measured counts for each observation')
        if self.composition is not None:
            self.composition = np.asarray(self.composition, dtype=float)
            if (self.composition.ndim != 2 or len(self.composition) != n
                    or not np.isfinite(self.composition).all() or np.any(self.composition < 0)
                    or np.any(self.composition.sum(axis=1) <= 0)):
                raise ValueError('composition requires nonnegative abundances and a positive row total')
        if self.coordinates_um is not None:
            self.coordinates_um = np.asarray(self.coordinates_um, dtype=float)
            if self.coordinates_um.shape != (n, 2) or not np.isfinite(self.coordinates_um).all():
                raise ValueError('coordinates_um must be a finite n-by-2 array in micrometres')
        # Keep np.savez(..., **vars(section)) pickle-free for older callers.
        for name in ('anatomy', 'composition', 'total_depth', 'coordinates_um', 'derived_genes'):
            if getattr(self, name) is None:
                delattr(self, name)

    def with_complexes(self, complexes, *, method='min', delimiter=':', allow_missing=False):
        """Return a new SpatialData appending zero-preserving integer complex columns."""
        if isinstance(complexes, dict):
            specs = [(str(name).strip(), tuple(str(s).strip() for s in subs))
                     for name, subs in complexes.items()]
        else:
            specs = [(str(name).strip(), parse_subunits(str(name), delimiter)) for name in complexes]
        indices = {gene: i for i, gene in enumerate(self.genes)}
        new_cols, new_names, seen = [], [], set()
        for name, subunits in specs:
            if not name or not subunits or any(not s for s in subunits):
                raise ValueError(f'invalid complex specification: {name!r}')
            if name in indices or name in seen:
                continue
            missing = [s for s in subunits if s not in indices]
            if missing:
                if allow_missing:
                    continue
                raise ValueError(f'missing subunits for complex {name!r}: ' + ', '.join(missing))
            col_idx = [indices[s] for s in subunits]
            new_cols.append(aggregate_complex_counts(self.counts[:, col_idx], method=method))
            new_names.append(name)
            seen.add(name)
        optional = {key: getattr(self, key) for key in
                    ('anatomy', 'composition', 'total_depth', 'coordinates_um')
                    if getattr(self, key, None) is not None}
        existing_derived = (list(self.derived_genes)
                            if getattr(self, 'derived_genes', None) is not None else [])
        if not new_cols:
            if existing_derived:
                optional['derived_genes'] = np.asarray(existing_derived, dtype=str)
            return SpatialData(self.counts.copy(), self.genes.copy(), self.coordinates.copy(),
                               self.labels.copy(), self.sender.copy(), self.receiver.copy(), **optional)
        stacked = np.column_stack([self.counts, *new_cols])
        genes = np.concatenate([self.genes, np.asarray(new_names, dtype=str)])
        optional['derived_genes'] = np.asarray(existing_derived + new_names, dtype=str)
        return SpatialData(stacked, genes, self.coordinates.copy(), self.labels.copy(),
                           self.sender.copy(), self.receiver.copy(), **optional)

    @classmethod
    def load(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as z:
            required = ('counts', 'genes', 'coordinates', 'labels', 'sender', 'receiver')
            optional = ('anatomy', 'composition', 'total_depth', 'coordinates_um', 'derived_genes')
            fields = {key: z[key] for key in required}
            fields.update({key: z[key] for key in optional if key in z.files})
            return cls(**fields)


def _has_duplicate_edges(sender, receiver, n):
    if n <= 2**32:
        # Each directed pair has a unique uint64 key up through n = 2**32.
        keys = sender.astype(np.uint64) * np.uint64(n)
        keys += receiver.astype(np.uint64, copy=False)
        keys.sort()
        return np.any(keys[1:] == keys[:-1])
    order = np.lexsort((receiver, sender))
    left, right = order[:-1], order[1:]
    return np.any((sender[left] == sender[right]) & (receiver[left] == receiver[right]))


def directed_knn(coordinates, k=8):
    """Build directed k-nearest-neighbour edges over a complete section."""
    xy = np.asarray(coordinates, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError('coordinates must be finite n-by-2 values')
    if not isinstance(k, int) or not 1 <= k < len(xy):
        raise ValueError('k must be an integer in [1, n-1]')
    _, neighbours = cKDTree(xy).query(xy, k=k+1)
    rows = np.arange(len(xy))
    keep = neighbours != rows[:, None]
    # With tied coordinates the query can omit self. Take the last neighbour
    # only when removing self from the first k leaves a vacancy.
    keep[:, -1] = ~keep[:, :-1].all(axis=1)
    return np.repeat(rows, k), neighbours[keep]


def positive_ranks(counts):
    """Average positive ranks divided by the positive count; zeros stay zero."""
    counts = np.asarray(counts)
    result = np.zeros(len(counts), dtype=float)
    positive = counts > 0
    result[positive] = rankdata(counts[positive], method='average') / positive.sum()
    return result


def prepare_hypothesis(data, ligand, receptor, sender_label, receiver_label):
    """Construct edge contrasts while retaining the entire receiver label pool."""
    return next(prepare_group_inputs(data, receptor, receiver_label, [(ligand, sender_label)]))


def prepare_group_inputs(data, receptor, receiver_label, hypotheses):
    """Prepare an ordered group using a common receiver rank field and edge index."""
    from collections import Counter
    hypotheses = list(hypotheses)
    remaining = Counter(ligand for ligand, _ in hypotheses)
    indices = {gene: i for i, gene in enumerate(data.genes)}
    if receptor not in indices:
        raise ValueError('both endpoint genes must occur in the expression matrix')
    pool = np.flatnonzero(data.labels == receiver_label)
    if not len(pool):
        raise ValueError('both labels must occur in the section')
    raw_r = data.counts[:, indices[receptor]]
    receptor_field = positive_ranks(raw_r)
    values = np.union1d([0], np.unique(raw_r))
    raw = raw_r[pool]
    outside = (np.bincount(np.searchsorted(values, raw_r), minlength=len(values))
               - np.bincount(np.searchsorted(values, raw), minlength=len(values)))
    coordinates = data.coordinates[pool]
    incoming = data.labels[data.receiver] == receiver_label
    senders, receivers = data.sender[incoming], data.receiver[incoming]
    sender_labels = data.labels[senders]
    edges = {}
    ranks = {}
    for ligand, sender_label in hypotheses:
        if ligand not in indices:
            raise ValueError('both endpoint genes must occur in the expression matrix')
        if sender_label not in edges:
            if sender_label not in data.labels:
                raise ValueError('both labels must occur in the section')
            mask = sender_labels == sender_label
            s, r = senders[mask], receivers[mask]
            edges[sender_label] = (s, r, np.searchsorted(pool, r))
        s, r, local = edges[sender_label]
        raw_l = data.counts[:, indices[ligand]]
        ligand_field = ranks.get(ligand)
        if ligand_field is None:
            ligand_field = positive_ranks(raw_l)
        remaining[ligand] -= 1
        if remaining[ligand]:
            ranks[ligand] = ligand_field
        else:
            ranks.pop(ligand, None)
        contrast = np.zeros(len(pool))
        if len(s):
            u, v = ligand_field[s], receptor_field[r]
            contrast = np.bincount(local, weights=(u-u.mean())/len(s), minlength=len(pool))
            product = float(np.mean(u*v))
            marginal_product = float(u.mean()*v.mean())
            score = float(np.einsum('i,i->', contrast, receptor_field[pool], optimize=False))
        else:
            product = marginal_product = score = None
        yield dict(raw=raw, contrast=contrast, values=values, outside=outside,
                    coordinates=coordinates, pool_indices=pool,
                    sender_indices=s, receiver_indices=r,
                    summary=dict(ligand=ligand, receptor=receptor, sender=sender_label,
                                 receiver=receiver_label, n_section=len(data.labels),
                                 n_receiver=len(pool), n_edges=len(s),
                                 n_joint_positive_edges=int(np.count_nonzero((raw_l[s]>0)&(raw_r[r]>0))),
                                 product_score=product, marginal_product=marginal_product,
                                 centered_score=score))


def test_hypothesis(data, ligand, receptor, sender_label, receiver_label, *, seed,
                    config=None, threads=4, tier2=None, sampler="eigen"):
    """Evaluate one ordered hypothesis using bootstrap-refitted count calibration."""
    if not isinstance(seed, int) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    if not isinstance(threads, int) or threads < 1:
        raise ValueError('threads must be a positive integer')
    prepared = prepare_hypothesis(data, ligand, receptor, sender_label, receiver_label)
    summary = prepared['summary']
    if tier2 is not None:
        from .tier2 import evaluate, validate_options
        settings = validate_options(data, tier2)
        if config is not None and config.method != 'raw-count-refit':
            raise ValueError('Tier 2 uses the raw-count-refit calibration')
    if not summary['n_edges'] or summary['n_receiver'] <= 8:
        output = {'hypothesis': summary, 'seed': str(seed),
                'calibration': {'evaluable': False, 'score': summary['centered_score'], 'p': None,
                                'reason': 'NO_EDGES' if not summary['n_edges'] else 'RECEIVER_POOL_TOO_SMALL'}}
        if tier2 is not None:
            output['tier2'] = evaluate(data, prepared, settings, None, config, seed)
        return output
    xy = prepared['coordinates']
    if sampler not in ("eigen", "cpu-cholesky", "cuda-cholesky"):
        raise ValueError("Unknown Gaussian field sampler")
    with ExitStack() as resources:
        @cache
        def backend():
            model = LazyGeometryModel(xy, GRID_FRACTIONS, GRID_RANGES)
            value = CPUBackend(CountGeometry(xy, model), threads, sampler=sampler)
            resources.callback(value.close)
            return value

        result = calibrate_count_reference(prepared['raw'], prepared['contrast'], prepared['values'],
                                           prepared['outside'], None, seed=seed, config=config,
                                           backend_factory=backend)
        output = {'hypothesis': summary, 'seed': str(seed), 'calibration': result}
        if tier2 is not None:
            output['tier2'] = evaluate(data, prepared, settings, backend(), config, seed)
    return output
