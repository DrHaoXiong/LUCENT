"""Validate one source and independent targets before any calibration."""
from dataclasses import dataclass
import json
from pathlib import Path
import tomllib

from ..provenance import core_mapping, nominate_channels
from . import inputs
from .files import read_table, require


@dataclass
class Section:
    section_id: str
    donor_id: str
    role: str
    file: Path
    sha256: str
    local: dict[str, str]  # source vocabulary -> original label
    missing_labels: list[str]
    coordinates_unit: str = 'native'
    y_direction: str = 'up'
    preparation: dict | None = None


def _keys(options, allowed, required=''):
    require(isinstance(options, dict), 'Expected a configuration table')
    unknown = set(options) - set(allowed.split())
    missing = set(required.split()) - set(options)
    require(not unknown, f'Unknown settings: {sorted(unknown)}')
    require(not missing, f'Missing settings: {sorted(missing)}')


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def settings(path, workers=None):
    cfg = tomllib.loads(path.read_text(encoding='utf-8-sig'))
    _keys(cfg, 'trait build samples aliases genetics scan tracking synthetic spatial',
          'trait build samples genetics')
    spatial = cfg.get('spatial', {})
    _keys(spatial, ' '.join(inputs.FIELDS))
    for k, v in spatial.items():
        if k == 'k':
            require(type(v) is int and v > 0, 'k must be a positive integer')
        else:
            require(_text(v), f'Invalid spatial.{k}')
    for key in ('trait', 'build', 'samples', 'aliases'):
        require(key not in cfg or _text(cfg[key]), f'Invalid {key}')
    require(isinstance(cfg.get('synthetic', False), bool), 'synthetic must be a boolean')
    g = cfg['genetics']
    if isinstance(g, dict) and 'provenance' in g:
        _keys(g, 'provenance')
    else:
        _keys(g, 'variants genes catalogue window_bp', 'variants genes catalogue')
    for k, v in g.items():
        if k == 'window_bp':
            require(type(v) is int and v >= 0, 'Invalid window_bp')
        else:
            require(_text(v), f'Invalid genetics.{k}')
    scan = dict(sampler='eigen', workers=1, shallow=[999, 1999], deep=[39999, 19999],
                target=20, cutoff=.02, block_size=128, large_pool_blas_threads=1)
    track = dict(selection='screen_nominal', mode='calibrated', budget=[999, 1999], sampler='eigen')
    for name, defaults in [('scan', scan), ('tracking', track)]:
        supplied = cfg.get(name, {})
        _keys(supplied, ' '.join(defaults))
        defaults.update(supplied)
        cfg[name] = defaults
    if workers is not None:
        scan['workers'] = workers
    for pair in (scan['shallow'], scan['deep'], track['budget']):
        require(isinstance(pair, list) and len(pair) == 2 and
                all(type(x) is int and x > 0 for x in pair), 'Budgets must be two positive integers')
    for k in ('workers', 'target', 'block_size', 'large_pool_blas_threads'):
        require(type(scan[k]) is int and scan[k] > 0, f'{k} must be a positive integer')
    require(scan['sampler'] in ('eigen', 'cpu-cholesky', 'cuda-cholesky', 'nngp64'),
            'Invalid scan sampler')
    require(scan['sampler'] != 'nngp64' or scan['large_pool_blas_threads'] == 1,
            'nngp64 requires large_pool_blas_threads=1')
    require(type(scan['cutoff']) in (float, int) and 0 <= scan['cutoff'] <= 1 and
            scan['target'] <= min(scan['shallow'][1], scan['deep'][1]), 'Invalid promotion settings')
    require(track['selection'] in ('screen_nominal', 'deep_bh', 'all_evaluable')
            and track['mode'] in ('calibrated', 'scores'), 'Invalid tracking settings')
    require(track['sampler'] in ('eigen', 'cpu-cholesky', 'cuda-cholesky'),
            'Fixed-budget target calibration requires an exact sampler')
    return cfg


def _check_build(record, build):
    for key in ('build', 'genome_build'):
        require(record.get(key) in (None, '', build), f'Genome build mismatch, expected {build}')


def provenance(folder, cfg):
    g, build = cfg['genetics'], cfg['build']
    if 'provenance' in g:
        p = json.loads((folder / g['provenance']).read_text(encoding='utf-8-sig'))
        require(isinstance(p, dict), 'Expected map JSON')
        _check_build(p, build)
        if 'rule' in p:
            _check_build(p['rule']['selection'], build)
    else:
        variants = read_table(folder / g['variants'], 'variant_id locus_id chrom position p_value')
        genes = read_table(folder / g['genes'], 'gene_id chrom start end')
        catalogue = read_table(folder / g['catalogue'], 'channel_id ligand receptor')
        for rows in (genes, variants):
            for row in rows:
                _check_build(row, build)
        mapped = core_mapping(variants, genes, window_bp=g.get('window_bp', 50000))
        channels, links = nominate_channels(mapped, catalogue)
        p = dict(channels=channels, genetic_links=links, mapping_records=mapped)
    for key in ('channels', 'genetic_links', 'mapping_records'):
        require(isinstance(p.get(key), list) and all(isinstance(x, dict) for x in p[key]),
                f'Expected map array: {key}')
    by_id, pairs = {}, set()
    for c in p['channels']:
        cid, ligand, receptor = c['channel_id'], c['ligand'], c['receptor']
        require(all(map(_text, (cid, ligand, receptor))) and c.get('evidence', 'Direct') == 'Direct',
                'Expected direct single-gene channels')
        require(cid not in by_id and (ligand, receptor) not in pairs, 'Duplicate channel ID or pair')
        by_id[cid] = c
        pairs.add((ligand, receptor))
    require(by_id and set(by_id) == {r['channel_id'] for r in p['genetic_links']},
            'Empty channel set or incomplete provenance')
    for link in p['genetic_links']:
        role = link['endpoint_role']
        require(role in ('ligand', 'receptor') and _text(link.get('locus_id')) and
                by_id[link['channel_id']][role] == link['gene_id'], 'Incorrect endpoint provenance')
        _check_build(link, build)
        if 'external_evidence' in link:
            _check_build(link['external_evidence'], build)
    return p


def sections(folder, cfg, channels, staging, spatial_hashes):
    samples = read_table(folder / cfg['samples'], 'section_id donor_id role spatial')
    sources = [s for s in samples if s['role'] == 'source']
    targets = [s for s in samples if s['role'] == 'target']
    require(len(sources) == 1 and len(targets) + 1 == len(samples),
            'Expected exactly one source and zero or more targets')
    for key in ('section_id', 'donor_id'):
        require(len({s[key] for s in samples}) == len(samples),
                f'Duplicate {key}. Use independent donors, one section per donor.')
    aliases = {s['section_id']: {} for s in targets}
    if 'aliases' in cfg:
        for a in read_table(folder / cfg['aliases'], 'section_id target_label source_label'):
            require(a['section_id'] in aliases, 'Aliases must refer to a target section')
            mapping = aliases[a['section_id']]
            require(a['target_label'] not in mapping, 'Duplicate alias')
            mapping[a['target_label']] = a['source_label']
    result, fingerprints, selections = [], set(), {}
    for i, s in enumerate(sources + targets):
        sid = s['section_id']
        try:
            path, sha, info = inputs.spatial(folder, s, cfg.get('spatial', {}), channels,
                                             staging / f'section_{i:04d}.npz', spatial_hashes)
        except (ValueError, OSError, KeyError) as exc:
            raise ValueError(f'{sid}: {exc}') from exc
        previous = selections.setdefault(info['input_sha256'], [])
        key, value = info.get('section_key'), info.get('section_value')
        require(not previous or (key and all(k == key and v != value for k, v in previous)),
                'Repeated spatial input requires disjoint selections on one section key')
        previous.append((key, value))
        require(sha not in fingerprints, 'Identical section files cannot count as replication')
        fingerprints.add(sha)
        labels = sorted(info['label_sizes'])
        require(labels, f'{sid}: empty section')
        if s['role'] == 'source':
            source_labels = set(labels)
        rename = aliases.get(sid, {})
        require(set(rename) <= set(labels) and set(rename.values()) <= source_labels,
                f'{sid}: unknown label in alias table')
        local = {rename.get(k, k): k for k in labels}
        require(len(local) == len(labels), f'{sid}: renaming cannot merge labels')
        direction = s.get('y_direction') or 'up'
        require(direction in ('up', 'down'), f'{sid}: invalid y_direction')
        result.append(Section(sid, s['donor_id'], s['role'], path, sha, local,
                              sorted(source_labels - set(local)), s.get('coordinates_unit') or 'native',
                              direction, info))
    return result
