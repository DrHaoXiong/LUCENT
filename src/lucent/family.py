"""Explicit section families for the existing grouped sampler and BH/BY adjustment."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .calibration.refit import CountCalibrationConfig, _initial_result
from .spatial import SpatialData, prepare_group_inputs


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _id(*fields):
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def score_rows(data, rows):
    """Annotate a fixed set of directed pairs without running the Monte Carlo sampler."""
    genes, labels = set(data.genes), set(data.labels)
    groups = defaultdict(list)
    for x in rows:
        x.update(n_edges=None, n_receiver=None, score=None, reason=None)
        if x['sender_label'] not in labels or x['receiver_label'] not in labels:
            x['reason'] = 'MISSING_LABEL'
        elif x['ligand'] == x['receptor']:
            x['reason'] = 'SAME_GENE'
        elif x['ligand'] not in genes or x['receptor'] not in genes:
            x['reason'] = 'UNMEASURED_ENDPOINT'
        else:
            groups[x['receptor'], x['receiver_label']].append(x)
    config = CountCalibrationConfig()
    for (receptor, receiver), group in groups.items():
        pairs = [(x['ligand'], x['sender_label']) for x in group]
        fields = prepare_group_inputs(data, receptor, receiver, pairs)
        for x, h in zip(group, fields, strict=True):
            s = h['summary']
            x.update(n_edges=s['n_edges'], n_receiver=s['n_receiver'])
            if not s['n_edges']:
                x['reason'] = 'NO_EDGES'
            elif s['n_receiver'] < 9:
                x['reason'] = 'RECEIVER_POOL_TOO_SMALL'
            else:
                initial = _initial_result(h['raw'], h['contrast'], h['values'], h['outside'], config)
                if not initial['evaluable']:
                    x['reason'] = initial['reason']
                    continue
                positive = initial['p'] is None
                if positive != (s['centered_score'] > 1e-12):
                    raise ValueError('Reference and grouped eligibility differ for ' + x['id'])
                x.update(score=initial['score'], reason='POSITIVE' if positive else 'NONPOSITIVE')


def hypotheses(rows):
    return [{k: x[k] for k in ('id', 'ligand', 'receptor', 'sender_label', 'receiver_label')}
            for x in rows if x['reason'] == 'POSITIVE']


def prepare_batch(path, provenance, section, output, settings=None):
    channels = json.loads(provenance.read_text(encoding='utf-8-sig'))['channels']
    if not section.strip() or not isinstance(channels, list) or not channels:
        raise ValueError('Supply a section name and a nonempty mapped channel list')
    if any(not isinstance(c, dict) or any(not isinstance(c.get(k), str) or not c[k].strip()
           for k in ('channel_id', 'ligand', 'receptor')) for c in channels):
        raise ValueError('Expected single-gene channels with nonempty IDs')
    if len({c['channel_id'] for c in channels}) != len(channels):
        raise ValueError('Duplicate channel IDs')
    cfg = dict(shallow=[999, 1999], deep=[39999, 19999], target=20, cutoff=.005)
    if settings is not None:
        options = json.loads(settings.read_text(encoding='utf-8-sig'))
        if not isinstance(options, dict) or set(options) - set(cfg) - {'ultra', 'ultra_cutoff'}:
            raise ValueError('Unknown calibration settings')
        cfg.update(options)
    if 'ultra_cutoff' in cfg and 'ultra' not in cfg:
        raise ValueError('Supply ultra budgets for ultra_cutoff')
    if 'ultra' in cfg:
        cfg.setdefault('ultra_cutoff', .0001)
    budgets = [cfg['shallow'], cfg['deep']] + ([cfg['ultra']] if 'ultra' in cfg else [])
    if (type(cfg['target']) is not int or cfg['target'] < 1 or
            any(not isinstance(b, list) or len(b) != 2 or any(type(n) is not int or n < 1 for n in b)
                or b[1] < cfg['target'] for b in budgets) or
            any(type(c) not in (int, float) or not 0 <= c <= 1
                for c in (cfg['cutoff'], cfg.get('ultra_cutoff', 0)))):
        raise ValueError('Invalid calibration budgets, target or cutoffs')
    data = SpatialData.load(path)
    with np.load(path, allow_pickle=False) as z:
        if 'section_id' in z and str(z['section_id']) not in ('', section):
            raise ValueError('Section does not match selected H5AD section')
        if 'missing_genes' in z:
            expected = {c[k] for c in channels for k in ('ligand', 'receptor')}
            omitted = expected - set(data.genes) - set(z['missing_genes'])
            if omitted:
                raise ValueError('Endpoints omitted from --genes-file: ' + ', '.join(sorted(omitted)[:10]))
    names = sorted(set(data.labels.tolist()))
    if not names:
        raise ValueError('No observed section labels')
    rows = []
    for c in sorted(channels, key=lambda c: c['channel_id']):
        cid, ligand, receptor = c['channel_id'], c['ligand'], c['receptor']
        for a in names:
            for b in names:
                uid = _id(section, cid, ligand, receptor, a, b)
                rows.append(dict(id=uid, section=section, channel_id=cid, ligand=ligand,
                                 receptor=receptor, sender_label=a, receiver_label=b))
    score_rows(data, rows)
    family, batch = output/'family.tsv', output/'batch.json'
    if family.exists() or batch.exists():
        raise ValueError('Choose a new output directory for the frozen family')
    write_table(family, rows)
    planned = hypotheses(rows)
    prepared = dict(input_sha256=digest(path), family_sha256=digest(family),
                    provenance_sha256=digest(provenance), plan_sha256=_id(section, planned))
    with batch.open('x', encoding='utf-8') as f:
        json.dump(dict(section=section, hypotheses=planned, prepared=prepared, **cfg),
                  f, ensure_ascii=False, indent=2, allow_nan=False)
    print(f'{len(channels)} channels × {len(names)}² label pairs = {len(rows)} rows; '
          f'{len(planned)} positive contrasts')


def check_plan(prepared, section, planned, input_sha):
    if (prepared['input_sha256'] != input_sha or
            prepared['plan_sha256'] != _id(section, planned)):
        raise ValueError('Section or hypotheses changed since prepare-batch')


def adjust(family, results, output, stage):
    from .calibration.optimized import adjust_family
    from .calibration.optimized.sequential import Stopped, stopped_p
    run = json.loads(results.read_text(encoding='utf-8-sig'))
    meta = run.get('prepared')
    if not meta or digest(family) != meta['family_sha256']:
        raise ValueError('Expected the unchanged family.tsv paired with this prepared batch')
    with family.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    planned = hypotheses(rows)
    check_plan(meta, run['section'], planned, run['input_sha256'])
    cfg = run['settings']
    if stage != 'deep' and 'ultra' not in cfg:
        raise ValueError('This adjustment requires a completed three-stage run')
    if stage == 'cad-combined' and (cfg['cutoff'] < .005 or cfg['ultra_cutoff'] != .0001):
        raise ValueError('CAD combined requires screening cutoff >= 0.005 and ultra_cutoff 0.0001')

    def read_stage(row, name, due):
        item = row[name]
        if due != (item is not None):
            raise ValueError(f'Inconsistent {name} promotion for {row["id"]}')
        if not due:
            return None
        v = Stopped(**item)
        if (type(v.draws) is not int or type(v.hits) is not int or
                v.p != stopped_p(v.hits, v.draws, cfg[name][1], cfg['target'])):
            raise ValueError(f'Invalid {name} stage estimate')
        return v

    inputs, indexed = [], {}
    for row in run['rows']:
        screen = read_stage(row, 'shallow', True)
        deep = read_stage(row, 'deep', screen.p <= cfg['cutoff'])
        if row['family_input'] != (deep.p if deep else 1.):
            raise ValueError('Inconsistent deep adjustment input')
        ultra = None
        if 'ultra' in cfg:
            ultra = read_stage(row, 'ultra', deep is not None and deep.p <= cfg['ultra_cutoff'])
            if row['ultra_family_input'] != (ultra.p if ultra else 1.):
                raise ValueError('Inconsistent ultra adjustment input')
        chosen = deep if stage == 'deep' else ultra
        if stage == 'cad-combined':
            chosen = (ultra or deep) if screen.p <= .005 else None
        # Adapt the selected stage to the existing full-family adjustment interface.
        inputs.append(dict(id=row['id'], deep=chosen, family_input=chosen.p if chosen else 1.))
        indexed[row['id']] = (screen.p, deep and deep.p, ultra and ultra.p)
    adj = adjust_family([r['id'] for r in rows], [h['id'] for h in planned], inputs)
    for i, x in enumerate(rows):
        first = 1. if x['reason'] == 'NONPOSITIVE' else None
        screen, deep, ultra = indexed.get(x['id'], (first, None, None))
        x.update(screen_p=screen, deep_p=deep, ultra_p=ultra, stage=stage,
                 family_size=len(rows), input_sha256=run['input_sha256'],
                 provenance_sha256=meta['provenance_sha256'], correction_p=adj['p'][i], BH=adj['BH'][i], BY=adj['BY'][i])
    write_table(output, rows)
