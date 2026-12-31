"""Convert one whole section to LUCENT's portable NPZ input."""
from pathlib import Path

import numpy as np
from scipy.sparse import issparse

from .spatial import SpatialData, aggregate_complex_counts, directed_knn
from .provenance import parse_subunits


def _dense(x):
    return x.toarray() if issparse(x) else np.asarray(x)


def _read_counts(matrix, rows, columns, compute_depth):
    """Stream rows, summing before endpoint selection. Never densify the full sparse assay."""
    counts = np.empty((len(rows), len(columns)), dtype=matrix.dtype)
    depth = np.empty(len(rows), dtype=float) if compute_depth else None
    size = max(1, min(4096, 4_000_000 // max(1, matrix.shape[1])))
    for start in range(0, len(rows), size):
        sl = slice(start, start + size)
        idx = rows[sl]
        block = matrix[idx[0]:idx[-1]+1] if idx[-1]-idx[0]+1 == len(idx) else matrix[idx, :]
        if compute_depth:
            values = block.data if issparse(block) else block
            if (values.dtype.kind not in 'iuf' or not np.isfinite(values).all()
                    or np.any(values < 0) or (values.dtype.kind == 'f' and np.any(values != np.rint(values)))):
                raise ValueError('automatic depth requires finite nonnegative integer raw counts')
            depth[sl] = np.asarray(block.sum(axis=1, dtype=float)).ravel()
        counts[sl] = _dense(block[:, columns])
    return counts, depth


def _read_graph(path, unit_ids):
    with np.load(path, allow_pickle=False) as graph:
        if 'unit_ids' not in graph:
            raise ValueError('graph must include unit_ids in H5AD order')
        if not np.array_equal(unit_ids, np.asarray(graph['unit_ids'], dtype=str)):
            raise ValueError('graph unit_ids do not match H5AD observation order for the selected section')
        for left, right in [('sender', 'receiver'), ('sender_index', 'receiver_index')]:
            if left in graph and right in graph:
                return graph[left], graph[right]
    raise ValueError('graph requires sender/receiver indices')


def prepare_h5ad_section(h5ad_path, genes, graph_path, output, *,
                         label_key, coordinates_key='spatial', layer=None, anatomy_key=None,
                         depth_key=None, composition_key=None, coordinates_um_key=None,
                         k=None, allow_missing_genes=False, raw=False, section_key=None, section_id=None,
                         complex_agg=None, complex_delimiter=':'):
    """Use one QC-passed section and either its saved graph or an explicit k."""
    try:
        import anndata
    except ImportError as exc:
        raise ValueError('H5AD conversion requires anndata; install ".[h5ad]"') from exc
    if (graph_path is None) == (k is None):
        raise ValueError('supply exactly one of a saved graph or k')
    if raw and layer is not None:
        raise ValueError('choose raw.X or a layer')
    if (section_key is None) != (section_id is None):
        raise ValueError('supply --section-key and --section-id together')
    if complex_agg is not None and complex_agg not in ('min', 'geom'):
        raise ValueError("complex_agg must be 'min' or 'geom'")
    if complex_agg is not None and (not isinstance(complex_delimiter, str) or not complex_delimiter):
        raise ValueError('complex_delimiter must be a nonempty string when complex_agg is set')
    genes = [str(g).strip() for g in genes]
    if not genes or any(not g for g in genes) or len(set(genes)) != len(genes):
        raise ValueError('gene list must contain unique, nonempty identifiers')
    output = Path(output)
    if output.suffix.lower() != '.npz':
        raise ValueError('spatial output must have the .npz extension')
    if output.exists():
        raise ValueError('output already exists; select a new path')
    a = anndata.read_h5ad(h5ad_path, backed='r')
    try:
        rows = np.arange(a.n_obs)
        if section_key is not None:
            column = a.obs[section_key]
            if column.isna().any():
                raise ValueError('section column has missing IDs')
            rows = np.flatnonzero(column.to_numpy(dtype=str) == str(section_id))
        if not len(rows):
            raise ValueError('selected section has no observations')
        obs = a.obs.iloc[rows]
        unit_ids = obs.index.to_numpy(dtype=str)
        if len(set(unit_ids)) != len(rows) or any(not x.strip() for x in unit_ids):
            raise ValueError('section observation IDs must be unique and nonempty')
        if raw and a.raw is None:
            raise ValueError('raw.X is absent from H5AD')
        assay = a.raw if raw else a
        if not assay.var_names.is_unique:
            raise ValueError('gene identifiers must be unique')
        if layer is not None and layer not in a.layers:
            raise ValueError('requested raw-count layer is absent from H5AD')
        matrix = assay.X if layer is None else a.layers[layer]
        if matrix is None:
            raise ValueError('requested assay has no count matrix')
        var_set = set(assay.var_names)
        missing, measured, complex_specs = [], [], {}
        for g in genes:
            if g in var_set:
                measured.append(g)
            elif complex_agg is not None and complex_delimiter in g:
                subunits = parse_subunits(g, complex_delimiter)
                if all(s in var_set for s in subunits):
                    measured.append(g)
                    complex_specs[g] = subunits
                else:
                    missing.append(g)
            else:
                missing.append(g)
        if missing and not allow_missing_genes:
            raise ValueError('requested genes absent from H5AD: ' + ', '.join(missing[:10]))
        if label_key not in obs or obs[label_key].isna().any():
            raise ValueError('label column must exist and contain no missing values')

        def aligned(key):
            arr = a.obsm[key]
            return _dense(arr.iloc[rows] if hasattr(arr, 'iloc') else arr[rows])

        xy = aligned(coordinates_key)
        sender, receiver = (directed_knn(xy, k) if k is not None else _read_graph(graph_path, unit_ids))
        raw_needed = []
        raw_seen = set()
        for g in measured:
            for s in (complex_specs[g] if g in complex_specs else (g,)):
                if s not in raw_seen:
                    raw_seen.add(s)
                    raw_needed.append(s)
        raw_counts, depth = _read_counts(matrix, rows, assay.var_names.get_indexer(raw_needed), depth_key is None)
        if not complex_specs:
            counts = raw_counts
        else:
            raw_index = {g: i for i, g in enumerate(raw_needed)}
            cols = []
            for g in measured:
                if g in complex_specs:
                    idx = [raw_index[s] for s in complex_specs[g]]
                    cols.append(aggregate_complex_counts(raw_counts[:, idx], method=complex_agg))
                else:
                    cols.append(raw_counts[:, raw_index[g]])
            counts = np.column_stack(cols) if cols else np.empty((len(rows), 0), dtype=raw_counts.dtype)
        source = 'raw.X' if raw else 'X' if layer is None else 'layers/' + layer
        if depth_key is not None:
            depth = obs[depth_key].to_numpy(dtype=float)
        optional = {'total_depth': depth}
        if complex_specs:
            optional['derived_genes'] = np.asarray(list(complex_specs), dtype=str)
        if anatomy_key is not None:
            if anatomy_key not in obs or obs[anatomy_key].isna().any():
                raise ValueError('anatomy key must identify a complete obs column')
            optional['anatomy'] = obs[anatomy_key].to_numpy(dtype=str)
        for name, key in [('composition', composition_key), ('coordinates_um', coordinates_um_key)]:
            if key is not None:
                optional[name] = aligned(key)
        data = SpatialData(counts, np.asarray(measured, dtype=str), xy, obs[label_key].to_numpy(dtype=str),
                           sender, receiver, **optional)
        output.parent.mkdir(parents=True, exist_ok=True)
        extra_meta = {'complex_agg': complex_agg} if complex_agg is not None else {}
        with output.open('xb') as handle:
            np.savez_compressed(handle, counts=data.counts, genes=data.genes,
                                coordinates=data.coordinates, labels=data.labels,
                                sender=data.sender, receiver=data.receiver, unit_ids=unit_ids,
                                missing_genes=np.asarray(missing, dtype=str), count_source=source,
                                depth_source=source if depth_key is None else 'obs/' + depth_key,
                                graph_source='saved' if k is None else f'knn:{k}',
                                section_id='' if section_id is None else str(section_id),
                                **extra_meta, **optional)
    finally:
        a.file.close()
    return output
