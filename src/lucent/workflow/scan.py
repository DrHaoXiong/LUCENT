"""W1. Freeze the complete section family before scheduling any positive contrasts."""
from collections import Counter, defaultdict

from ..calibration.optimized import adjust_family, calibrate_batch
from ..calibration.refit import CountCalibrationConfig, _initial_result
from ..spatial import SpatialData, prepare_group_inputs
from .files import identity, require


FAMILY = ('id channel_id ligand receptor sender receiver n_edges n_receiver '
          'n_joint_positive_edges product_score marginal_product score evaluable eligible reason')


def _missing(reason, **details):
    return dict(evaluable=False, eligible=False, reason=reason, score=None, **details)


def _evaluate(prepared):
    summary = prepared['summary']
    info = {k: summary[k] for k in ('n_edges', 'n_receiver', 'n_joint_positive_edges',
                                    'product_score', 'marginal_product')}
    if not summary['n_edges']:
        return _missing('NO_EDGES', **info)
    if summary['n_receiver'] < 9:
        return _missing('RECEIVER_POOL_TOO_SMALL', **info)
    # Share the original bootstrap entry checks, including degeneracy and the p=1 rule.
    initial = _initial_result(prepared['raw'], prepared['contrast'], prepared['values'],
                              prepared['outside'], CountCalibrationConfig())
    if not initial['evaluable']:
        return _missing(initial['reason'], **info)
    eligible = initial['p'] is None
    require(eligible == (summary['centered_score'] > 1e-12),
            'Borderline score differs between reference and grouped calibration')
    return dict(evaluable=True, eligible=eligible, score=initial['score'],
                reason='POSITIVE' if eligible else 'NONPOSITIVE', **info)


def score_rows(data, local, rows):
    """In-place scoring of an already fixed list. Never drop a missing target."""
    genes = set(data.genes)
    grouped = defaultdict(list)
    for x in rows:
        a, b = local.get(x['sender']), local.get(x['receiver'])
        ligand, receptor = x['ligand'], x['receptor']
        if ligand == receptor:
            x.update(_missing('SAME_GENE'))
        elif a is None or b is None:
            x.update(_missing('MISSING_LABEL'))
        elif ligand not in genes or receptor not in genes:
            x.update(_missing('UNMEASURED_ENDPOINT'))
        else:
            grouped[receptor, b].append(x)
    for (receptor, receiver), group in grouped.items():
        pairs = [(x['ligand'], local[x['sender']]) for x in group]
        fields = prepare_group_inputs(data, receptor, receiver, pairs)
        for row, prepared in zip(group, fields, strict=True):
            row.update(_evaluate(prepared))


def family(source, channels):
    names = sorted(source.local)
    rows = []
    for c in sorted(channels, key=lambda x: x['channel_id']):
        cid, ligand, receptor = c['channel_id'], c['ligand'], c['receptor']
        for a in names:
            for b in names:
                uid = identity('workflow-v1', source.section_id, cid, ligand, receptor, a, b)
                rows.append(dict(id=uid, channel_id=cid, ligand=ligand, receptor=receptor,
                                 sender=a, receiver=b))
    require(len(rows) == len({x['id'] for x in rows}) == len(channels) * len(names)**2,
            'Family mismatch')
    data = SpatialData.load(source.file)
    score_rows(data, source.local, rows)
    return rows


def batch_config(source, rows, settings):
    hypotheses = [dict(id=x['id'], ligand=x['ligand'], receptor=x['receptor'],
                       sender_label=x['sender'], receiver_label=x['receiver'])
                  for x in rows if x['eligible']]
    return dict(section=source.section_id, hypotheses=hypotheses,
                **{k: settings[k] for k in ('shallow', 'deep', 'target', 'cutoff')})


def plan(samples, rows, cfg):
    source = samples[0]
    eligible = [x for x in rows if x['eligible']]
    maximum = max((x['n_receiver'] for x in eligible), default=0)
    warnings = []
    if len(samples) > 1 and cfg['tracking']['mode'] == 'calibrated' and cfg['scan']['sampler'] == 'nngp64':
        warnings.append('NNGP64 is used for the source only. Target calibration uses '
                        + cfg['tracking']['sampler'] + ' with dense matrices. For large target pools '
                        'consider tracking.mode="scores" to skip target p values.')
    return dict(source=source.section_id, channels=len({x['channel_id'] for x in rows}),
                labels=len(source.local), family=len(rows), evaluable=sum(x['evaluable'] for x in rows),
                eligible=len(eligible), reasons=dict(Counter(r['reason'] for r in rows)),
                receiver_groups=len({(x['receptor'], x['receiver']) for x in eligible}),
                largest_active_pool=maximum, one_dense_matrix_bytes=8 * maximum**2,
                missing_labels={s.section_id: s.missing_labels for s in samples[1:]},
                scan=cfg['scan'], tracking=cfg['tracking'], warnings=warnings,
                min_deep_p=1 / (cfg['scan']['deep'][1] + 1), first_BH_05_cutoff=.05 / len(rows))


def calibrate(source, rows, settings):
    groups = {}
    for x in rows:
        if x['eligible']:
            group = groups.setdefault((x['receptor'], x['receiver']), {})
            group[x['id']] = (x['ligand'], x['sender'])
    return calibrate_batch(source.file, source.section_id, groups, **settings) if groups else []


def adjust(rows, settings, results):
    eligible = [x['id'] for x in rows if x['eligible']]
    for item in results:
        shallow = item['shallow']
        require(0 < shallow.p <= 1 and (item['deep'] is not None) == (shallow.p <= settings['cutoff']),
                f"Inconsistent screening or promotion for {item['id']}")
    # The original API validates exact eligible-ID coverage and adjustment inputs.
    family_ids = [x['id'] for x in rows]
    adjusted = adjust_family(family_ids, eligible, results)
    indexed = {x['id']: x for x in results}
    for j, row in enumerate(rows):
        result = indexed.get(row['id'])
        screen = result['shallow'].p if result else (1.0 if row['evaluable'] else None)
        deep = result['deep'].p if result and result['deep'] is not None else None
        row.update(screen_p=screen, deep_p=deep, correction_p=float(adjusted['p'][j]),
                   BH=float(adjusted['BH'][j]), BY=float(adjusted['BY'][j]))
        row['status'] = ('DEEP' if deep is not None else 'SCREEN_ONLY') if result else row['reason']
