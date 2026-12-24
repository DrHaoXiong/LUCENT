"""Read one spatial section without materializing the full transcriptome or every layer."""
from contextlib import contextmanager

import numpy as np

from .files import require


SECTION_COLUMNS = ('section_id', 'sample_id', 'slide_id', 'library_id', 'donor_id', 'sample', 'section')


@contextmanager
def _open(path):
    try:
        import h5py
        import pandas as pd
        try:
            from anndata.io import read_elem, sparse_dataset
        except ImportError:  # anndata 0.10
            from anndata.experimental import read_elem, sparse_dataset
    except ImportError as exc:
        raise ValueError('H5AD requires the optional dependencies: pip install ".[h5ad]"') from exc
    with h5py.File(path, 'r') as f:
        yield f, pd, read_elem, sparse_dataset


def _index(group):
    return group.attrs.get('_index', '_index')


def _strings(group, key, pd, read, rows=None):
    require(key in group, f'Missing {group.name} column {key!r}')
    values = np.asarray(read(group[key]))
    if rows is not None:
        values = values[rows]
    require(values.ndim == 1 and not pd.isna(values).any(), f'Incomplete {group.name}/{key}')
    result = values.astype(str)
    require(all(v.strip() for v in result), f'Empty value in {group.name}/{key}')
    return result


def inspect(path, section_key=None):
    """Read field names and possible section labels, never expression values."""
    with _open(path) as (f, pd, read, _):
        obs = f['obs']
        info = dict(obs=list(obs), obsm=list(f.get('obsm', {})), var=list(f['var']),
                    layers=(['X'] if 'X' in f else []) + list(f.get('layers', {})))
        if 'raw/X' in f:
            info['layers'].append('raw.X')
            info['raw_var'] = list(f['raw/var'])
        if section_key:
            values = _strings(obs, section_key, pd, read)
            info['sections'] = sorted(set(values.tolist()))
        else:
            fields = {}
            for candidate in SECTION_COLUMNS:
                if candidate in obs:
                    values = np.asarray(read(obs[candidate]))
                    n = len(pd.unique(values[~pd.isna(values)]))
                    if n > 1:
                        fields[candidate] = n
            if fields:
                info['multiple_values'] = fields
        return info


def _select_rows(obs, options, pd, read):
    key, value = options.get('section_key'), options.get('section_value')
    require(bool(key) == bool(value), 'Supply section_key and section_value together')
    if key:
        rows = np.flatnonzero(_strings(obs, key, pd, read) == value)
        require(len(rows), f'No observations for {key}={value!r}')
    else:
        rows = np.arange(len(obs[_index(obs)]))
    # Never turn a known multi-section file into one neighbourhood graph.
    for candidate in SECTION_COLUMNS:
        if candidate in obs and candidate != key:
            labels = np.asarray(read(obs[candidate]))[rows]
            if len(pd.unique(labels[~pd.isna(labels)])) > 1:
                raise ValueError(f'Multiple obs.{candidate} values in this selection. '
                                 'Select a single section with section_key and section_value.')
    return rows


def _features(var, endpoints, gene_key, pd, read):
    """Choose a single exact-ID namespace. Never mix columns or sum ambiguous features."""
    names = ['var_names'] + [k for k in ('gene_id', 'gene_ids', 'gene_symbol', 'gene_symbols',
                                          'symbol', 'ensembl_id') if k in var and k != _index(var)]
    if gene_key != 'auto':
        names = [gene_key]
    found = {}
    for name in names:
        key = _index(var) if name == 'var_names' else name
        require(key in var, f'{var.name} has no gene_key {name!r}')
        values = np.asarray(read(var[key]))
        mapping = {}
        for i in np.flatnonzero(~pd.isna(values)):
            gene = str(values[i])
            if gene in endpoints:
                mapping.setdefault(gene, []).append(int(i))
        found[name] = mapping
    best = max(found, key=lambda k: len(found[k]))
    mapping = found[best]
    for name, other in found.items():
        require(all(mapping.get(g) == positions for g, positions in other.items()),
                f'Conflicting endpoint matches in {best} and {name}. Set gene_key explicitly.')
    ambiguous = [g for g, positions in mapping.items() if len(positions) != 1]
    require(not ambiguous, f'Duplicate endpoint IDs in {best}: {ambiguous[:5]}')
    genes = sorted(mapping, key=lambda g: mapping[g][0])
    return best, genes, np.asarray([mapping[g][0] for g in genes], dtype=int)


def _counts(node, rows, cols, sparse_dataset):
    # Bound the largest intermediate for CSR and dense arrays by a block of rows.
    # CSC uses column blocks, so a selection never expands the whole sparse matrix.
    matrix = node if hasattr(node, 'shape') else sparse_dataset(node)
    require(len(matrix.shape) == 2, 'Expression matrix must be two dimensional')
    out = np.empty((len(rows), len(cols)), dtype=matrix.dtype)
    if not len(cols):
        return out
    if getattr(matrix, 'format', '') == 'csc':
        for start in range(0, len(cols), 64):
            selected = cols[start:start+64]
            out[:, start:start+len(selected)] = matrix[:, selected][rows, :].toarray()
    else:
        step = max(1, min(512, (32 << 20) // max(1, matrix.shape[1] * matrix.dtype.itemsize)))
        for start in range(0, len(rows), step):
            selected = rows[start:start+step]
            # Backed CSR can fetch a contiguous row range in one operation.
            index = slice(selected[0], selected[-1]+1) if selected[-1]-selected[0]+1 == len(selected) else selected
            block = matrix[index, :][:, cols]
            out[start:start+len(selected)] = block.toarray() if hasattr(block, 'toarray') else block
    return out


def extract(path, options, endpoints):
    """Extract measured endpoints only, retaining every location in its original order."""
    with _open(path) as (f, pd, read, sparse_dataset):
        obs = f['obs']
        rows = _select_rows(obs, options, pd, read)
        ids = _strings(obs, _index(obs), pd, read, rows)
        require(len(set(ids)) == len(ids), 'Duplicate observation IDs in section')
        require(options.get('label_key'), 'H5AD requires label_key in the sample sheet or [spatial]')
        labels = _strings(obs, options['label_key'], pd, read, rows)
        layer = options.get('layer')
        require(layer, 'Select the H5AD raw count source with layer = X, raw.X or a named layer')
        key = {'X': 'X', 'raw.X': 'raw/X'}.get(layer, 'layers/'+layer)
        require(key in f, f'Count layer {layer!r} is absent')
        var = f['raw/var'] if layer == 'raw.X' else f['var']
        gene_key, genes, cols = _features(var, endpoints, options.get('gene_key', 'auto'), pd, read)
        count_node = f[key]
        shape = count_node.shape if hasattr(count_node, 'shape') else count_node.attrs['shape']
        require(tuple(shape) == (len(obs[_index(obs)]), len(var[_index(var)])),
                'Expression dimensions disagree with obs/var')
        counts = _counts(count_node, rows, cols, sparse_dataset)
        optional = {}
        if options.get('anatomy_key'):
            optional['anatomy'] = _strings(obs, options['anatomy_key'], pd, read, rows)
        if options.get('depth_key'):
            optional['total_depth'] = np.asarray(read(obs[options['depth_key']]), dtype=float)[rows]

        def matrix(name):
            require('obsm' in f and name in f['obsm'], f'Missing obsm.{name}')
            a = read(f['obsm'][name])
            if isinstance(a, pd.DataFrame):
                require(np.array_equal(a.index.to_numpy(dtype=str)[rows], ids),
                        f'obsm.{name} observation order mismatch')
            if hasattr(a, 'toarray'):
                return a[rows].toarray()
            return np.asarray(a)[rows]

        for field in ('composition', 'coordinates_um'):
            if options.get(field+'_key'):
                optional[field] = matrix(options[field+'_key'])
        coordinates = matrix(options.get('coordinates_key', 'spatial'))
        return (dict(counts=counts, genes=np.asarray(genes, dtype=str), unit_ids=ids,
                     labels=labels, coordinates=coordinates, **optional),
                dict(layer=layer, gene_key=gene_key, input_features=int(shape[1]),
                     section_key=options.get('section_key'), section_value=options.get('section_value')))
