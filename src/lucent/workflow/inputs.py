"""Spatial input preparation and endpoint coverage audit for project runs."""
from collections import Counter
import re

import numpy as np

from ..prepare import read_directed_graph
from ..spatial import SpatialData, directed_knn
from .files import digest, require
from . import h5ad


FIELDS = ('label_key', 'layer', 'gene_key', 'coordinates_key', 'anatomy_key', 'depth_key',
          'composition_key', 'coordinates_um_key', 'section_key', 'k')
BASE = ('counts', 'genes', 'coordinates', 'labels')
OPTIONAL = ('anatomy', 'total_depth', 'composition', 'coordinates_um', 'unit_ids')


def _parameters(row, defaults):
    opts = dict(defaults)
    for name in (*FIELDS, 'section_value'):
        if row.get(name):
            opts[name] = row[name]
    if 'k' in opts:
        require(str(opts['k']).isdigit() and int(opts['k']) > 0, 'k must be a positive integer')
        opts['k'] = int(opts['k'])
    return opts


def _graph(args, graph, k):
    if graph:
        require('unit_ids' in args, 'An external graph requires unit_ids in both files')
        ids = np.asarray(args['unit_ids'], dtype=str)
        require(ids.shape == (len(args['labels']),) and len(set(ids)) == len(ids)
                and all(v.strip() for v in ids), 'Graph alignment requires unique unit IDs')
        return read_directed_graph(graph, ids)
    require(k is not None, 'Provide a graph or set k explicitly to build within-section kNN')
    return directed_knn(args['coordinates'], k)


def _npz(path):
    with np.load(path, allow_pickle=False) as z:
        fields = set(z.files)
        require(fields.issuperset(BASE), 'NPZ requires '+', '.join(BASE))
        require(('sender' in fields) == ('receiver' in fields), 'Incomplete NPZ directed graph')
        if 'sender' in fields:
            return None  # already prepared, do not overwrite its graph or change its identity
        return {k: z[k] for k in BASE + OPTIONAL if k in fields}


def _coverage(data, endpoints, channels):
    genes = set(data.genes)
    found = endpoints & genes
    missing = sorted(endpoints - genes)
    matched = sum(c['ligand'] in genes and c['receptor'] in genes for c in channels)
    warnings = []
    if missing:
        warnings.append(f'{len(missing)}/{len(endpoints)} endpoint IDs absent. '
                        f'{matched}/{len(channels)} channels have both features.')
    if not found:
        warnings.append('No endpoint IDs match. Check the gene ID namespace and count layer.')
    elif not matched:
        warnings.append('No complete channel. Check both endpoint namespaces.')
    if any(re.fullmatch(r'ENS[A-Z]*G\d+\.\d+', str(g)) for g in genes | endpoints) and missing:
        warnings.append('Versioned Ensembl IDs detected. IDs are matched exactly, including suffixes.')
    measured_zero = sorted(g for j, g in enumerate(data.genes) if g in found and not data.counts[:, j].any())
    sizes = Counter(map(str, data.labels))
    return dict(locations=len(data.labels), edges=len(data.sender), label_sizes=dict(sizes),
                endpoints=len(endpoints), measured_endpoints=len(found), complete_channels=matched,
                missing_endpoints=missing, all_zero_endpoints=measured_zero, warnings=warnings)


def spatial(folder, row, defaults, channels, destination, hashes):
    """Materialize only inputs that need conversion. Keep original files read-only."""
    path = (folder / row['spatial']).resolve()
    graph = (folder / row['graph']).resolve() if row.get('graph') else None
    for file in (path, graph):
        if file is not None and file not in hashes:
            hashes[file] = digest(file)
    opts = _parameters(row, defaults)
    endpoints = {c[k] for c in channels for k in ('ligand', 'receptor')}
    info = dict(input=row['spatial'], input_sha256=hashes[path])
    if path.suffix.lower() == '.h5ad':
        args, fields = h5ad.extract(path, opts, endpoints)
        info.update(fields)
    else:
        require(path.suffix.lower() == '.npz', 'Expected .npz or .h5ad spatial input')
        require(not row.get('section_value') and not row.get('section_key'),
                'NPZ inputs must already contain a single section')
        args = _npz(path)
    if args is None:
        require(not graph and not row.get('k'), 'Cannot replace a graph embedded in an NPZ')
        data = SpatialData.load(path)
        result, sha = path, hashes[path]
        info.update(graph='embedded', input_features=len(data.genes))
    else:
        require(not (graph and row.get('k')), 'Set either graph or k per row')
        sender, receiver = _graph(args, graph, opts.get('k'))
        args.update(sender=sender, receiver=receiver)
        data = SpatialData(**{k: v for k, v in args.items() if k != 'unit_ids'})
        with destination.open('xb') as f:
            np.savez_compressed(f, **args)
        result, sha = destination, digest(destination)
        info.update(prepared='prepared/'+destination.name, prepared_sha256=sha)
        info.setdefault('input_features', len(data.genes))
        if graph:
            info.update(graph='saved', graph_path=row['graph'], graph_sha256=hashes[graph])
        else:
            info.update(graph='directed_knn', k=opts['k'])
    info.update(_coverage(data, endpoints, channels))
    return result, sha, info
