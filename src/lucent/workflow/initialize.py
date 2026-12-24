"""Create reviewable project files without changing the input directory."""
import json
import os
from pathlib import Path

import numpy as np

from . import h5ad
from .files import read_table, require, table, write


def register(commands):
    parser = commands.add_parser('init', help='Discover prepared inputs and write a project template')
    parser.add_argument('--input', required=True, type=Path, help='Study directory')
    parser.add_argument('--out', required=True, type=Path, help='New project directory')
    parser.add_argument('--trait', default='')
    parser.add_argument('--build', default='', help='Genome build of genetic inputs')
    parser.add_argument('--source', help='Source section ID when discovering spatial files')
    parser.add_argument('--one-section-per-donor', action='store_true',
                        help='Confirm independent sections and use their IDs as donor aliases')
    parser.add_argument('--section-key', help='Split a combined H5AD by this obs column')
    parser.add_argument('--label-key', help='H5AD obs tissue or cell label')
    parser.add_argument('--layer', help='Confirmed count matrix: X, raw.X or layer name')
    parser.add_argument('--coordinates-key', help='H5AD obsm key (default spatial)')
    parser.add_argument('--gene-key', help='H5AD var_names or var column (default auto)')
    parser.add_argument('--k', type=int, help='Build directed kNN only for sections without a graph')
    parser.add_argument('--genetics', choices=['provenance', 'tables'],
                        help='Select input type if both are present')


def _relative(path, out):
    try:
        return Path(os.path.relpath(path, out)).as_posix()
    except ValueError:  # inputs on a different Windows drive
        return path.resolve().as_posix()


def _genetics(root, out, kind, todo):
    ledger = root/'provenance.json'
    names = dict(variants=('qualified_variants.tsv', 'variants.tsv'), genes=('genes.tsv',),
                 catalogue=('channels.tsv', 'catalogue.tsv'))
    candidates = {k: [root/name for name in files if (root/name).is_file()] for k, files in names.items()}
    if not kind and ledger.is_file() and all(candidates.values()):
        raise ValueError('Both provenance and genetic tables found. Select --genetics provenance or tables.')
    if kind == 'provenance' or (not kind and ledger.is_file()):
        require(ledger.is_file(), 'Expected provenance.json')
        return dict(provenance=_relative(ledger, out))
    result = {}
    for key, choices in candidates.items():
        if len(choices) == 1:
            result[key] = _relative(choices[0], out)
        else:
            result[key] = ''
            todo.append(f'Set genetics.{key} to one input file. Found {[p.name for p in choices]}')
    return result


def _discover(root, args, inventory):
    if (root/'samples.tsv').is_file():
        require(not (args.source or args.section_key or args.one_section_per_donor),
                'Existing samples.tsv defines sections, roles and donors. Edit the sheet directly.')
        return read_table(root/'samples.tsv', 'section_id spatial')
    rows = []
    files = sorted(p for d in (root, root/'spatial') if d.is_dir()
                   for p in d.iterdir() if p.is_file() and p.suffix.lower() in ('.npz', '.h5ad'))
    for path in files:
        rel = path.relative_to(root).as_posix()
        key = None
        if path.suffix.lower() == '.npz':
            with np.load(path, allow_pickle=False) as z:
                if not {'counts','genes','coordinates','labels'} <= set(z.files):
                    continue
                inventory[rel] = dict(arrays=z.files)
        else:
            key = args.section_key
            inventory[rel] = h5ad.inspect(path, key)
        for sid in inventory[rel].get('sections', [path.stem]):
            row = dict(section_id=sid, spatial=rel, role='', donor_id='')
            if key:
                row.update(section_key=key, section_value=sid)
            rows.append(row)
    require(rows, 'No spatial inputs found. Add H5AD or NPZ files or a samples.tsv.')
    if args.source:
        require(args.source in {s['section_id'] for s in rows}, 'Unknown --source section ID')
    for row in rows:
        if args.source or len(rows) == 1:
            row['role'] = 'source' if len(rows) == 1 or row['section_id'] == args.source else 'target'
        if args.one_section_per_donor:
            row['donor_id'] = row['section_id']
    return rows


def initialize(args):
    root, out = args.input.resolve(), args.out.resolve()
    require(root.is_dir(), 'Expected an input directory')
    require(not out.exists(), f'Output directory already exists: {out}')
    require(args.k is None or args.k > 0, 'k must be positive')
    todo = [f'Set {key} in project.toml' for key in ('trait','build') if not getattr(args,key).strip()]
    genetics = _genetics(root, out, args.genetics, todo)
    inventory = {}
    rows = _discover(root, args, inventory)
    require(rows and len({r['section_id'] for r in rows}) == len(rows),
            'Empty or duplicated section IDs. Supply a unique samples.tsv.')
    if sum(r.get('role') == 'source' for r in rows) != 1 or any(
            r.get('role') not in ('target', 'source') for r in rows):
        todo.append('Assign exactly one source and mark the other rows target in samples.tsv')
    if any(not r.get('donor_id') for r in rows) or len({r.get('donor_id') for r in rows}) != len(rows):
        todo.append('Supply distinct verified donor_id values in samples.tsv')
    spatial = {k:getattr(args,k) for k in ('label_key','layer','gene_key','coordinates_key','k')
               if getattr(args,k) is not None}
    for row in rows:
        rel = row['spatial']
        path = root / rel
        is_h5ad = path.suffix.lower() == '.h5ad'
        if rel not in inventory:
            if is_h5ad:
                inventory[rel] = h5ad.inspect(path, row.get('section_key'))
            else:
                with np.load(path, allow_pickle=False) as z:
                    inventory[rel] = dict(arrays=z.files)
        if is_h5ad:
            multiple = inventory[rel].get('multiple_values')
            if multiple and not row.get('section_key'):
                todo.append(f'{rel} may contain several sections {multiple}. '
                            'Specify --section-key or edit section_key and section_value in samples.tsv.')
            for field in ('label_key','layer'):
                if not row.get(field) and not spatial.get(field):
                    todo.append(f'Set spatial.{field} in project.toml or fill the sample column')
                    spatial[field] = ''
        sid = row['section_id']
        if not row.get('graph') and not row.get('k') and 'sender' not in inventory[rel].get('arrays', []):
            graph = path.with_name(sid+'.graph.npz') if Path(sid).name == sid else None
            if graph and graph.is_file():
                row['graph'] = str(graph.resolve())
        if row.get('graph'):
            row['graph'] = _relative(root / row['graph'], out)
        elif 'sender' not in inventory[rel].get('arrays', []) and not (row.get('k') or args.k):
            todo.append('Provide graph paths or set spatial.k for inputs without edges')
        row['spatial'] = _relative(path, out)
    config = dict(trait=args.trait, build=args.build, samples='samples.tsv')
    if (root/'aliases.tsv').is_file():
        config['aliases'] = _relative(root/'aliases.tsv', out)
    lines = ['# Relative paths are resolved from this file. Review init.json before running.']
    for name, options in [('', config), ('genetics', genetics), ('spatial', spatial)]:
        if name and options:
            lines.extend(['', f'[{name}]'])
        for k,v in options.items():
            lines.append(f'{k} = {json.dumps(v, ensure_ascii=False)}')
    lines.extend(['', '# [scan]', '# workers = 1', '', '# [tracking]',
                  '# selection = "screen_nominal"', '# mode = "calibrated"', ''])
    fields = ['section_id', 'donor_id', 'role', 'spatial']
    if any(meta.get('multiple_values') for meta in inventory.values()):
        fields.extend(['section_key', 'section_value'])
    fields.extend(sorted(set().union(*(r.keys() for r in rows)) - set(fields)))
    out.mkdir(parents=True, exist_ok=False)
    table(out/'samples.tsv', rows, ' '.join(fields))
    todo = list(dict.fromkeys(todo))
    write(out/'init.json', dict(input=str(root), inventory=inventory, review=todo))
    (out/'project.toml').write_text('\n'.join(lines), encoding='utf-8')
    print(f'{len(rows)} sections. Review {out / "samples.tsv"}')
    for item in todo:
        print('Required:', item)
    if not todo:
        print('Check labels, feature coverage and resources with lucent run --plan.')
    return out/'project.toml'
