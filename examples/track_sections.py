"""Score user-selected positive source contrasts in explicitly matched target sections."""
import argparse
import json
from pathlib import Path

import numpy as np

from lucent import SpatialData
from lucent.cli import read_table, write_json
from lucent.family import digest, score_rows, write_table
from lucent.report import validate_bundle
from lucent.spatial import positive_ranks


def build(adjusted, provenance, samples, ids, output):
    family = read_table(adjusted)
    wanted = set(ids.read_text(encoding='utf-8-sig').splitlines())
    rows = [x for x in family if x['id'] in wanted]
    if not rows or len(rows) != len(wanted) or any(x['reason'] != 'POSITIVE' for x in rows):
        raise ValueError('Supply IDs of positive source contrasts, one per line')
    first = rows[0]
    source, stage = first['section'], first['stage']
    if len(family) != int(first['family_size']) or digest(provenance) != first['provenance_sha256']:
        raise ValueError('Use the complete adjusted table and matching provenance')
    entries = json.loads(samples.read_text(encoding='utf-8-sig'))
    if len(entries) < 2 or entries[0]['section'] != source:
        raise ValueError('List the source first, followed by at least one target')
    channels = {x['channel_id'] for x in rows}
    genes = {x[k] for x in rows for k in ('ligand', 'receptor')}
    links = []
    for link in json.loads(provenance.read_text(encoding='utf-8-sig'))['genetic_links']:
        if link['channel_id'] in channels:
            link.setdefault('pip_status', 'Supplied' if link.get('pip') is not None else 'Not supplied')
            if 'gwas_p' not in link and link.get('p_value') and float(link['p_value']) > 0:
                link['gwas_p'] = float(link['p_value'])
            links.append(link)
    units, evidence, sections, sources = [], [], [], []
    for x in rows:
        measured = x['deep_p'] if stage == 'deep' else x['ultra_p']
        if stage == 'cad-combined' and float(x['screen_p']) <= .005:
            measured = x['ultra_p'] or x['deep_p']
        result = dict(score=float(x['score']), p=float(measured) if measured else None,
                      q=float(x['BH']) if measured else None, evaluable=True,
                      status='complete' if measured else 'NOT_RUN')
        units.append(dict(unit_id=x['id'], channel_id=x['channel_id'], context=source,
                          lr_pair=x['ligand']+' → '+x['receptor'], sender_state=x['sender_label'],
                          receiver_state=x['receiver_label'], ligand_genes=[x['ligand']],
                          receptor_genes=[x['receptor']], versions={stage: result}))

    for spec in entries:
        sid, donor = spec['section'], spec['donor']
        path = samples.parent/spec['npz']
        sha = digest(path)
        if sid == source and (sha != first['input_sha256'] or spec.get('aliases')):
            raise ValueError('Supply the unmodified source NPZ with its original labels')
        if any(r['sha256'] == sha or r['label'] == sid for r in sources):
            raise ValueError('Each section needs distinct data and a unique section ID')
        sources.append(dict(label=sid, path=path.name, sha256=sha))
        data = SpatialData.load(path)
        with np.load(path, allow_pickle=False) as z:
            if 'section_id' in z and str(z['section_id']) not in ('', sid):
                raise ValueError('Section ID mismatch: ' + sid)
            if 'missing_genes' in z and genes - set(data.genes) - set(z['missing_genes']):
                raise ValueError('Requested endpoints omitted from target gene list: ' + sid)
            names = z['unit_ids'].astype(str) if 'unit_ids' in z else np.arange(len(data.labels)).astype(str)
        aliases = spec.get('aliases', {})
        local = set(data.labels)
        if set(aliases) - local or len({aliases.get(k, k) for k in local}) != len(local):
            raise ValueError('Aliases must map observed local labels one-to-one')
        data.labels = np.array([aliases.get(k, k) for k in data.labels])
        sections.append(dict(id=sid, label=sid, donor_id=donor, context=source,
            coordinate_system=dict(unit=spec.get('unit', 'source units'), y_direction=spec.get('y', 'up')),
            spots=[dict(id=str(i), state=str(k), x=float(x), y=float(y))
                   for i, k, (x, y) in zip(names, data.labels, data.coordinates, strict=True)],
            edges=np.column_stack((data.sender, data.receiver)).tolist(),
            expression={str(g): positive_ranks(data.counts[:, j]).tolist()
                        for j, g in enumerate(data.genes) if g in genes},
            expression_label='Positive expression ranks', label_aliases=aliases))
        if sid != source:
            matched = [x.copy() for x in rows]
            score_rows(data, matched)
            for x in matched:
                evidence.append(dict(unit_id=x['id'], version=stage, donor_id=donor, sections=[sid],
                    edges=x['n_edges'] or 0, loo=None, p=None, score=x['score'],
                    evaluable=x['score'] is not None, status=x['reason'],
                    evidence_scope=sid+' / score only'))

    summary = []
    for x in rows:
        matched = [e for e in evidence if e['unit_id'] == x['id']]
        n = sum(e['evaluable'] for e in matched)
        same = sum(e['status'] == 'POSITIVE' for e in matched)
        summary.append(dict(id=x['id'], targets=len(matched), evaluable=n, positive=same,
                            coverage=n/len(matched), positive_per_target=same/len(matched),
                            positive_among_evaluable=same/n if n else None))
    meta = dict(schema_version='1.0', title='Matched sections', trait='User-supplied trait',
        dataset=source, claim='Positive source contrasts tracked by section', source_status='User-supplied',
        default_section_id=source, default_version=stage, sources=sources,
        notes=['Targets have scores only. Sections can share a donor.'],
        versions=[dict(id=stage, label='Source '+stage, status='complete', p_label='Source p',
                       q_label='BH q', adjustment_method='BH', family_size=len(family))])
    bundle = dict(metadata=meta, units=units, sections=sections, genetic_links=links, donor_evidence=evidence)
    validate_bundle(bundle)
    output.mkdir(parents=True, exist_ok=False)
    write_table(output/'coverage.tsv', summary)
    write_json(output/'report_bundle.json', bundle)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('adjusted', 'provenance', 'samples', 'ids', 'output'):
        parser.add_argument('--'+arg, type=Path, required=True)
    build(**vars(parser.parse_args()))
