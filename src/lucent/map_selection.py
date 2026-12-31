"""Reproducible genetic selection for lucent map. No spatial outcomes are inputs."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path

from .provenance import core_mapping, nominate_channels, _qualified_p_value


def add_options(parser):
    parser.add_argument('--locus', action='append', help='Qualified locus ID (repeatable)')
    parser.add_argument('--loci-file', type=Path, help='One qualified locus ID per line')
    parser.add_argument('--variant', action='append', help='Exact allele-aware ID or unique rsID')
    parser.add_argument('--region', action='append', help='Select whole loci with a qualified variant in chrom:start-end')
    parser.add_argument('--build', help='Genome assembly, e.g. GRCh37')
    parser.add_argument('--mapping-mode', choices=['positional', 'functional', 'union', 'intersection'])
    parser.add_argument('--evidence', type=Path, help='Aligned external evidence TSV')
    parser.add_argument('--source', action='append', help='Allowed evidence source (repeatable)')
    parser.add_argument('--tissue', action='append', help='Allowed evidence tissue (repeatable)')
    parser.add_argument('--min-score', action='append', metavar='SOURCE:METRIC=VALUE',
                        help='Minimum score in its native scale; selects matching source/metric rows')
    parser.add_argument('--max-score', action='append', metavar='SOURCE:METRIC=VALUE',
                        help='Inclusive upper bound on a native score, e.g. FUSION:TWAS.P=1e-6')
    parser.add_argument('--min-pip', type=float, help='Minimum PIP on the exact mapped variant')
    parser.add_argument('--rule', type=Path, help='Replay an exported rule with the same input content')
    parser.add_argument('--export-rule', type=Path, help='Save resolved selection and input hashes')
    parser.add_argument('--complex-delimiter', help='Subunit delimiter for complex endpoints (default ":"; "" disables splitting)')


def finite(value, name):
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{name} must be numeric') from exc
    if not math.isfinite(number):
        raise ValueError(f'{name} must be finite')
    return number


def read_evidence(path):
    required = {'locus_id', 'gene_id', 'build', 'source', 'version', 'metric'}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        fields = reader.fieldnames or []
        if required - set(fields) or len(fields) != len(set(fields)):
            raise ValueError('evidence TSV needs unique headers including ' + ', '.join(sorted(required)))
        records = []
        for row in reader:
            if None in row or any(row[k] in (None, '') for k in required):
                raise ValueError(f'incomplete external evidence at line {reader.line_num}')
            records.append(row)
        return records


def score_bounds(items):
    scores = {}
    for item in items or []:
        key, sep, value = item.rpartition('=')
        if not sep or len(key.split(':')) != 2 or not all(key.split(':')) or key in scores:
            raise ValueError('expected unique SOURCE:METRIC=VALUE')
        scores[key] = finite(value, 'score bound')
    return scores


def selection(args):
    loci = list(args.locus or [])
    if args.loci_file:
        lines = args.loci_file.read_text(encoding='utf-8-sig').splitlines()
        ids = [s.strip() for s in lines if s.strip() and not s.lstrip().startswith('#')]
        if not ids:
            raise ValueError('empty loci file')
        loci.extend(ids)
    resolved = dict(loci=sorted(set(loci)), variants=sorted(set(args.variant or [])),
                    regions=sorted(set(args.region or [])), build=args.build, min_pip=args.min_pip,
                    sources=sorted(set(args.source or [])), tissues=sorted(set(args.tissue or [])),
                    min_scores=score_bounds(args.min_score), mode=args.mapping_mode or 'positional',
                    window_bp=50000 if args.window_bp is None else args.window_bp)
    if args.max_score:
        resolved['max_scores'] = score_bounds(args.max_score)
    if args.complex_delimiter is not None:
        resolved['complex_delimiter'] = args.complex_delimiter
    return resolved


def select_records(variants, genes, evidence, rule):
    mode, build = rule['mode'], rule['build']
    use_external = mode in ('functional', 'union', 'intersection')
    if mode not in ('positional', 'functional', 'union', 'intersection') or use_external != (evidence is not None):
        raise ValueError('functional/union/intersection modes require --evidence; positional uses only Core evidence')
    if (use_external or rule['regions']) and not build:
        raise ValueError('--build is required for external evidence or interval selection')
    lower, upper = rule['min_scores'], rule.get('max_scores', {})
    if any(lower[k] > upper[k] for k in lower.keys() & upper.keys()):
        raise ValueError('minimum score exceeds maximum score')
    if not use_external and (rule['sources'] or rule['tissues'] or lower or upper):
        raise ValueError('source, tissue and score filters require external evidence')
    minimum = rule['min_pip']
    if minimum is not None and not 0 <= finite(minimum, 'min_pip') <= 1:
        raise ValueError('min_pip must be within [0,1]')
    if build:
        for gene in genes:
            if any(gene.get(key) not in ('', None, build) for key in ('genome_build', 'build')):
                raise ValueError(f"gene build mismatch for {gene['gene_id']}")
    by_id = {}
    by_rs = {}
    for v in variants:
        vid = v['variant_id']
        if not vid or not v['locus_id'] or vid in by_id:
            raise ValueError('missing locus/variant ID or duplicate variant ID')
        if build and any(v.get(key) not in ('', None, build) for key in ('genome_build', 'build')):
            raise ValueError(f'variant build mismatch for {vid}')
        by_id[vid] = v
        if v.get('rsid'):
            by_rs.setdefault(v['rsid'], []).append(vid)
    universe = {v['locus_id'] for v in variants}
    loci = set(rule['loci'])
    if loci - universe:
        raise ValueError(f'unknown qualified loci: {sorted(loci - universe)}')
    for region in rule['regions']:
        match = re.fullmatch(r'([^:]+):(\d+)-(\d+)', region)
        if not match or not 1 <= int(match[2]) <= int(match[3]):
            raise ValueError(f'invalid 1-based closed interval: {region}')
        loci.update(v['locus_id'] for v in variants if str(v['chrom']) == match[1]
                    and int(match[2]) <= int(v['position']) <= int(match[3]))
    exact = set()
    for token in rule['variants']:
        ids = [token] if token in by_id else by_rs.get(token, [])
        if len(ids) != 1:
            raise ValueError(f'unknown or ambiguous variant: {token}')
        exact.add(ids[0])
    if not any(rule[k] for k in ('loci', 'regions', 'variants')):
        loci = universe
    selected_loci = loci | {by_id[i]['locus_id'] for i in exact}
    members = [v for v in variants if v['locus_id'] in selected_loci]
    # Compute fallback on the entire qualified locus before projecting to a single SNP.
    core = core_mapping(members, genes, window_bp=rule['window_bp'])
    rows = core if mode != 'functional' else []
    if use_external:
        gene_ids = {g['gene_id']: g.get('gene_symbol') or g['gene_id'] for g in genes}
        for ev in evidence:
            locus, vid, gene = ev['locus_id'], ev.get('variant_id') or None, ev['gene_id']
            if locus not in universe or gene not in gene_ids or ev['build'] != build:
                raise ValueError(f'unaligned evidence locus, gene or build: {locus}, {gene}')
            if vid and (vid not in by_id or by_id[vid]['locus_id'] != locus):
                raise ValueError(f'variant is outside its qualified locus: {vid}')
            if not ev['source'] or not ev['version'] or not ev['metric']:
                raise ValueError('external evidence requires a named source, version and metric')
            if locus not in selected_loci or (rule['sources'] and ev['source'] not in rule['sources']):
                continue
            if rule['tissues'] and ev.get('tissue') not in rule['tissues']:
                continue
            score = finite(ev['score'], 'evidence score') if ev.get('score') else None
            key = ev['source'] + ':' + ev['metric']
            if (lower or upper) and (score is None or (key not in lower and key not in upper)
                                     or not lower.get(key, -math.inf) <= score <= upper.get(key, math.inf)):
                continue
            v = dict(by_id[vid]) if vid else {}
            if vid:
                _qualified_p_value(v)
            rows.append({**v, 'locus_id': locus, 'variant_id': vid, 'gene_id': gene,
                         'gene_symbol': gene_ids[gene], 'mapping_basis': 'external',
                         'evidence_scope': 'variant' if vid else 'signal',
                         'external_evidence': dict(ev), 'pip': float(v['pip']) if v.get('pip') not in ('', None) else None})
    kept = [row for row in rows if (row['locus_id'] in loci or row['variant_id'] in exact)
            and (minimum is None or (row.get('pip') is not None and row['pip'] >= minimum))]
    if mode == 'intersection':
        kept = intersect_witnesses(kept)
    return kept, sorted(selected_loci)


def intersect_witnesses(rows):
    # Keep both provenances. A signal witness never acquires a variant or PIP.
    core, external = {}, {}
    for index, row in enumerate(rows):
        pair = (row['locus_id'], row['gene_id'])
        vid = row['variant_id']
        if row['mapping_basis'] == 'external':
            signal = row['external_evidence'].get('signal_id')
            if not vid and not (signal or '').strip():
                raise ValueError('intersection needs an exact variant_id or aligned signal_id')
            key = ('variant', vid) if vid else ('signal', signal)
            external.setdefault((pair, key), []).append(index)
        else:
            core.setdefault((pair, ('variant', vid)), []).append(index)
            if row.get('signal_id'):
                core.setdefault((pair, ('signal', row['signal_id'])), []).append(index)
    matched = set()
    for key in core.keys() & external.keys():
        matched.update(core[key])
        matched.update(external[key])
    return [row for i, row in enumerate(rows) if i in matched]


def run_map(args, read_table, write_json):
    paths = {k: getattr(args, k) for k in ('variants', 'genes', 'catalogue', 'evidence') if getattr(args, k)}
    inputs = [p.resolve() for p in [*paths.values(), args.rule, args.loci_file] if p]
    outputs = [p.resolve() for p in (args.output, args.export_rule) if p]
    if len(set(outputs)) != len(outputs) or set(inputs) & set(outputs):
        raise ValueError('output paths must be distinct from each other and the inputs')
    rule = selection(args)
    hashes = {}
    for name, path in paths.items():
        with path.open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    if args.rule:
        if any(getattr(args, k) is not None for k in ('locus','loci_file','variant','region','build','source',
                'tissue','min_score','max_score','min_pip','mapping_mode','window_bp','complex_delimiter')):
            raise ValueError('replay accepts input/output paths only')
        saved = json.loads(args.rule.read_text(encoding='utf-8-sig'))
        if not isinstance(saved, dict) or saved.get('format') != 'lucent-map/1' or saved.get('inputs_sha256') != hashes:
            raise ValueError('rule version or input hashes differ from the export')
        candidate = saved.get('selection')
        optional = {'complex_delimiter', 'max_scores'}
        if not isinstance(candidate, dict) or candidate.keys() - optional != rule.keys() - optional:
            raise ValueError('invalid selection keys in saved rule')
        if 'complex_delimiter' in candidate and not isinstance(candidate['complex_delimiter'], str):
            raise ValueError('complex_delimiter must be a string')
        for key in ('loci', 'variants', 'regions', 'sources', 'tissues'):
            if not isinstance(candidate[key], list) or any(not isinstance(v, str) or not v for v in candidate[key]):
                raise ValueError(f'invalid list for {key}')
        for bounds in (candidate['min_scores'], candidate.get('max_scores', {})):
            if not isinstance(bounds, dict):
                raise ValueError('invalid score thresholds')
            for key, value in bounds.items():
                if len(key.split(':')) != 2 or not all(key.split(':')) or type(value) not in (float, int):
                    raise ValueError('invalid native score rule')
                finite(value, key)
        if candidate['min_pip'] is not None and type(candidate['min_pip']) not in (float, int):
            raise ValueError('min_pip must be numeric')
        rule = candidate
    evidence = read_evidence(args.evidence) if args.evidence else None
    rows, loci = select_records(read_table(args.variants), read_table(args.genes), evidence, rule)
    delim = rule.get('complex_delimiter', ':')
    channels, ledger = nominate_channels(rows, read_table(args.catalogue), complex_delimiter=delim)
    manifest = dict(format='lucent-map/1', selection=rule, inputs_sha256=hashes)
    write_json(args.output, dict(channels=channels, genetic_links=ledger, mapping_records=rows,
                                selected_loci=loci, nominated_loci=sorted({r['locus_id'] for r in ledger}),
                                rule=manifest))
    if args.export_rule:
        write_json(args.export_rule, manifest)
