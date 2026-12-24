"""Convert computed G, A and C records to the existing offline report contract."""
from collections import defaultdict

import numpy as np

from ..report import export_report
from ..report.verify import verify_report
from ..spatial import SpatialData, positive_ranks
from .files import require


def _section(s, genes, context):
    data = SpatialData.load(s.file)
    names = {v: k for k, v in s.local.items()}
    spots = [dict(id=str(i), state=names[label], x=float(x), y=float(y))
             for i, (label, (x, y)) in enumerate(zip(data.labels, data.coordinates, strict=True))]
    fields = {str(g): positive_ranks(data.counts[:, j]).tolist()
              for j, g in enumerate(data.genes) if g in genes}
    return dict(id=s.section_id, donor_id=s.donor_id, context=context,
                label=f'{s.section_id} ({s.role})', original_labels=s.local,
                coordinate_system=dict(unit=s.coordinates_unit, y_direction=s.y_direction),
                spots=spots, edges=np.column_stack((data.sender, data.receiver)).tolist(),
                expression=fields, expression_label='Full-section positive ranks')


def report_links(provenance, build):
    # The renderer expects one link per mapping identity. A signal can have several
    # independent external records. Keep them as children as well as in provenance.json.
    fields = ('channel_id', 'locus_id', 'variant_id', 'rsid', 'gene_id', 'gene_symbol',
              'endpoint_role', 'mapping_basis', 'credible_set', 'build')
    buckets = defaultdict(list)
    for record in provenance['genetic_links']:
        link = dict(record, build=build, gwas_p=record.get('p_value', record.get('gwas_p')))
        if not link.get('pip_status'):
            link['pip_status'] = 'Supplied' if link.get('pip') is not None else 'Not supplied'
        if link.get('credible_set') is not None:
            link['credible_set'] = str(link['credible_set']) or None
        for key in fields:
            if link.get(key) == '':
                link[key] = None
        buckets[tuple(link.get(k) for k in fields)].append(link)
    links = []
    for group in buckets.values():
        link = group[0].copy()
        if len(group) > 1:
            require(all((x.get('pip'), x['gwas_p']) == (link.get('pip'), link['gwas_p'])
                        for x in group), 'Conflicting probabilities for one mapping')
            link.pop('external_evidence', None)
            link['supporting_records'] = group
            link['mapping_note'] = f'{len(group)} records support this mapping. See provenance.json.'
        links.append(link)
    return links


def _unit(x, context, summary):
    common = dict(score=x['score'], evaluable=x['evaluable'], reason=x['reason'])
    deep_status = x['status'] if x['deep_p'] is not None or not x['evaluable'] else 'NOT_RUN'
    return dict(unit_id=x['id'], channel_id=x['channel_id'], context=context,
                lr_pair=x['ligand']+' → '+x['receptor'], sender_state=x['sender'],
                receiver_state=x['receiver'], ligand_genes=[x['ligand']], receptor_genes=[x['receptor']],
                target_summary=summary, versions={
                    'screen': dict(**common, p=x['screen_p'], q=None, status=x['reason']),
                    'deep': dict(**common, p=x['deep_p'], status=deep_status,
                                 q=x['BH'] if x['deep_p'] is not None else None,
                                 correction_p=x['correction_p'], family_BH=x['BH'], family_BY=x['BY'])})


def deliver(directory, cfg, samples, links, rows, evidence, summaries, candidates):
    context = samples[0].section_id
    tracking = cfg['tracking']
    display = 'deep' if tracking['selection'] == 'deep_bh' else 'screen'
    versions = [
        dict(id='screen', label='Source screening', status='complete', p_label='Screening p',
             q_label='Not adjusted', adjustment_method=None, family_size=len(rows)),
        dict(id='deep', label='Source deep calibration', status='complete', p_label='Deep p',
             q_label='Deep BH q', adjustment_method='BH', family_size=len(rows))]
    notes = ['Screening and deep results refer to the source section.',
             'Deep BH uses the entire family. Rows without deep tests contribute 1 to adjustment.',
             'Target maps use the source label vocabulary.']
    if len(samples) == 1:
        notes.append('No target sections requested.')
    else:
        notes.append(f"Target selection: {tracking['selection']}. Target mode: {tracking['mode']}.")
        if tracking['mode'] == 'calibrated':
            notes.append('Target p values use fixed budgets without multiple-testing adjustment.')
    meta = dict(schema_version='1.0', title=f"LUCENT · {cfg['trait']}", trait=cfg['trait'],
                dataset=context, claim='Explore source associations and matched target evidence.',
                source_status='Synthetic example' if cfg.get('synthetic') else 'User-supplied data',
                default_version=display, default_section_id=context, versions=versions, sources=[],
                default_unit_id=next((x['id'] for x in rows if x['selected']), rows[0]['id']),
                notes=notes, tracking_version=display, tracking_requested=len(samples) > 1)
    by_unit = {s['id']: s for s in candidates}
    units = [_unit(x, context, by_unit.get(x['id'])) for x in rows]
    donors = [dict(unit_id=y['id'], version=display, donor_id=y['donor_id'],
                   sections=[y['section_id']], edges=y.get('n_edges', 0), loo=None, score=y['score'],
                   p=y['p'], evaluable=y['evaluable'], status=y['reason'], direction=y['direction'],
                   evidence_scope=f"{y['section_id']} / {tracking['mode']} / {y['reason']}")
              for y in evidence]
    genes = {x[k] for x in rows for k in ('ligand', 'receptor')}
    bundle = dict(metadata=meta, units=units, genetic_links=links, donor_evidence=donors,
                  sections=[_section(s, genes, context) for s in samples], tracking_summary=summaries)
    export_report(bundle, directory)
    del bundle
    check = verify_report(directory)
    require(check['counts'] == dict(units=len(rows), donor_evidence=len(evidence),
                                    sections=len(samples), genetic_links=len(links)),
            'Incomplete report delivery')
    return check
