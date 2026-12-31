"""Stratum-conditioned evidence on the original whole-section graph."""
import numpy as np
from scipy.spatial import cKDTree

from .calibration import calibrate_count_reference
from .calibration.stratified import StratifiedBackend
from .calibration.refit import calibrate_count_reference_multi
from .provenance import parse_subunits
from .spatial import positive_ranks


def composition_strata(profiles, depth):
    """Cluster composition PC1–3 and endpoint-excluded log depth within one region."""
    try:
        from sklearn.cluster import KMeans
    except ImportError as exc:
        raise ValueError('Visium Tier 2 requires scikit-learn') from exc
    n = len(depth)
    if n < 20:
        return np.zeros(n, dtype=int)
    profiles = profiles / profiles.sum(axis=1, keepdims=True)
    u, s, _ = np.linalg.svd(profiles - profiles.mean(axis=0), full_matrices=False)
    pcs = u[:, :3] * s[:3]
    pcs /= max(np.sqrt(np.var(pcs, axis=0).sum()), 1e-9)
    log_depth = np.log1p(depth)
    x = np.column_stack((pcs, (log_depth - log_depth.mean()) / max(log_depth.std(), 1e-9)))
    k = min(4, n // 10, len(np.unique(x, axis=0)))
    labels = KMeans(n_clusters=k, random_state=718, n_init=10).fit_predict(x)
    while True:
        ids, sizes = np.unique(labels, return_counts=True)
        if len(ids) == 1 or min(sizes) >= 10:
            return labels
        tiny = ids[sizes.argmin()]
        centre = x[labels == tiny].mean(axis=0)
        nearest = min((i for i in ids if i != tiny),
                      key=lambda i: np.linalg.norm(x[labels == i].mean(axis=0) - centre))
        labels[labels == tiny] = nearest


def own_ligand_levels(raw):
    """Split positive counts at the pool median when both positive groups have support."""
    positive = raw[raw > 0]
    median = float(np.median(positive)) if positive.size else None
    if positive.size >= 4 and min(np.sum(positive <= median), np.sum(positive > median)) >= 2:
        return np.where(raw == 0, 'zero', np.where(raw <= median, 'low', 'high')), median
    return np.where(raw > 0, 'detected', 'zero'), None


def within_contrast(ligand_edges, receiver_indices, sender_strata, receiver_strata):
    if not len(receiver_indices):
        return np.zeros(len(receiver_strata))
    pairs = np.column_stack((sender_strata, receiver_strata[receiver_indices]))
    _, group = np.unique(pairs, axis=0, return_inverse=True)
    mean = np.bincount(group, weights=ligand_edges) / np.bincount(group)
    return np.bincount(receiver_indices, weights=(ligand_edges - mean[group]) / len(group),
                       minlength=len(receiver_strata))


def scale_diagnostic(data, prepared, ligand, receptor, radii, zones):
    """Equalise incoming weight for each common receiver and sender anatomy."""
    lo, hi = radii
    info = dict(annulus_um=[lo, hi], evaluable=False, delta=None)
    if data.coordinates_um is None:
        return dict(info, reason='NO_MICROMETRE_COORDINATES')
    xy = data.coordinates_um
    sources = np.flatnonzero(data.labels == prepared['summary']['sender'])
    near = {}
    for i, j in zip(prepared['sender_indices'], prepared['receiver_indices']):
        near.setdefault(int(j), []).append(i)
    tree = cKDTree(xy[sources])
    # Accumulate contrast vectors on the same receiver support for both distances.
    near_sum, far_sum, weight = [], [], []
    targets = []
    n_far = 0
    for j, edges in near.items():
        local = np.asarray(edges)
        ring = sources[tree.query_ball_point(xy[j], hi)]
        ring = ring[(np.linalg.norm(xy[ring] - xy[j], axis=1) >= lo)
                    & (ring != j) & ~np.isin(ring, local)]
        for zone in np.unique(zones[local]):
            a, b = local[zones[local] == zone], ring[zones[ring] == zone]
            if len(b):
                targets.append(j)
                near_sum.append(ligand[a].mean())
                far_sum.append(ligand[b].mean())
                weight.append(len(a))
                n_far += len(b)
    info.update(common_receivers=len(set(targets)), near_edges=sum(weight), far_edges=n_far)
    if not weight:
        return dict(info, reason='NO_COMMON_DISTANCE_SUPPORT')
    w = np.asarray(weight) / sum(weight)
    def coefficient(exposure):
        return np.bincount(targets, weights=w * (exposure - np.dot(w, exposure)),
                           minlength=len(receptor))
    cn, cf = coefficient(np.asarray(near_sum)), coefficient(np.asarray(far_sum))
    if (np.linalg.norm(cn - cf) <= 1e-12
            or np.ptp(receptor[prepared['pool_indices']]) <= 1e-15):
        return dict(info, reason='DEGENERATE_DISTANCE_CONTRAST_OR_RESPONSE')
    return dict(info, evaluable=True, near_score=float(cn @ receptor),
                annular_score=float(cf @ receptor), delta=float((cn - cf) @ receptor))


def validate_options(data, options):
    if not isinstance(options, dict) or set(options) - {'platform', 'annulus_um'}:
        raise ValueError('tier2 accepts platform and optional annulus_um')
    platform = options.get('platform')
    if platform not in ('visium', 'xenium'):
        raise ValueError('tier2 platform must be visium or xenium')
    if platform == 'visium' and (data.composition is None or data.total_depth is None):
        raise ValueError('Visium Tier 2 requires composition and full-assay total_depth')
    if platform == 'xenium' and data.anatomy is None:
        raise ValueError('Xenium Tier 2 requires anatomy for every cell')
    radii = options.get('annulus_um', [300., 500.] if platform == 'visium' else [80., 150.])
    if (not isinstance(radii, (list, tuple)) or len(radii) != 2
            or not all(type(x) in (int, float) for x in radii)
            or not np.isfinite(radii).all() or not 0 < radii[0] < radii[1]):
        raise ValueError('annulus_um requires two increasing positive distances')
    return platform, radii


def evaluate(data, prepared, settings, backend, config, seed):
    platform, radii = settings
    h = prepared['summary']
    pool = prepared['pool_indices']
    source = np.flatnonzero(data.labels == h['sender'])
    s, r = prepared['sender_indices'], prepared['receiver_indices']
    ri = np.searchsorted(pool, r)
    genes = list(data.genes)
    li, gi = genes.index(h['ligand']), genes.index(h['receptor'])
    raw_l = data.counts[:, li]
    ligand = positive_ranks(raw_l)
    receptor = positive_ranks(data.counts[:, gi])
    same = h['sender'] == h['receiver']
    if platform == 'visium':
        raw_derived = getattr(data, 'derived_genes', None)
        derived = set(raw_derived.tolist()) if raw_derived is not None else set()
        exclude = set()
        for endpoint, idx in ((h['ligand'], li), (h['receptor'], gi)):
            if endpoint in derived and ':' in endpoint:
                subs = parse_subunits(endpoint, ':')
                if all(s in genes and s not in derived for s in subs):
                    exclude.update(genes.index(s) for s in subs)
                    continue
            exclude.add(idx)
        depth = data.total_depth.astype(float) - data.counts[:, sorted(exclude)].sum(axis=1, dtype=float)
        if np.any(depth < 0):
            raise ValueError('total depth is below the tested endpoint counts')
        receiver_labels = composition_strata(data.composition[pool], depth[pool])
        sender_labels = receiver_labels if same else composition_strata(data.composition[source], depth[source])
        zones = np.zeros(len(receptor), dtype=int)
        primary = 'full'
    else:
        zones = data.anatomy
        receiver_labels, sender_labels = zones[pool], zones[source]
        primary = 'within'
    edge_labels = sender_labels[np.searchsorted(source, s)]
    output = dict(platform=platform, primary=primary, readouts={})
    within = within_contrast(ligand[s], ri, edge_labels, receiver_labels)
    if backend is not None:
        shared = dict(zip(('full', 'within'), calibrate_count_reference_multi(
            prepared['raw'], [prepared['contrast'], within], prepared['values'], prepared['outside'],
            StratifiedBackend(backend, receiver_labels), seed=seed, config=config), strict=True))
    for name in (['full', 'within', 'within_own_ligand'] if same
                 else ['full', 'within']):
        labels = receiver_labels
        c = prepared['contrast'] if name == 'full' else within
        if name == 'within_own_ligand':
            levels, cutoff = own_ligand_levels(raw_l[pool])
            labels = np.char.add(np.char.add(labels.astype(str), '|own='), levels)
            c = within_contrast(ligand[s], ri, edge_labels, labels)
        strata = {str(label): dict(receivers=int(np.sum(labels == label)),
                                   incoming_edges=int(np.sum(labels[ri] == label)))
                  for label in np.unique(labels)}
        if backend is None:
            result = dict(evaluable=False, p=None, reason='NO_EDGES' if not len(ri) else 'RECEIVER_POOL_TOO_SMALL')
        else:
            if name == 'within_own_ligand':
                reference = StratifiedBackend(backend, labels)
                result = calibrate_count_reference(prepared['raw'], c, prepared['values'],
                                                   prepared['outside'], reference, seed=seed, config=config)
            else:
                result = shared[name]
            result.update(reference='stratified')
        if 'score' not in result:
            result['score'] = float(c @ receptor[pool]) if len(ri) else None
        output['readouts'][name] = dict(score=result['score'], strata=strata, calibration=result)
        if name == 'within_own_ligand':
            output['readouts'][name].update(positive_median_cutoff=cutoff,
                                            grouping='graded' if cutoff is not None else 'detection')
    output['distance'] = scale_diagnostic(data, prepared, ligand, receptor, radii, zones)
    return output
