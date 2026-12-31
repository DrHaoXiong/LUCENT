"""Core positional mapping and endpoint-resolved genetic provenance."""
import math
from decimal import Decimal, InvalidOperation


def _qualified_p_value(variant):
    """Preserve source precision while checking the GWS threshold.

    A reported zero needs an accompanying source -log10(p); it is
    retained as source text rather than represented as an exact zero in output.
    """
    raw = variant['p_value']
    if isinstance(raw, bool) or raw is None:
        raise ValueError('p_value must be a valid source probability')
    try:
        p = Decimal(str(raw).strip())
    except InvalidOperation as exc:
        raise ValueError('p_value must be a valid source probability') from exc
    if not p.is_finite() or p.is_signed() or p >= Decimal('5e-8'):
        raise ValueError('mapping requires GWS variants at valid positions')
    if p.is_zero():
        try:
            logp = float(variant.get('neglog10p', ''))
        except (TypeError, ValueError) as exc:
            raise ValueError('a source-reported zero requires finite neglog10p') from exc
        if not math.isfinite(logp) or logp <= -math.log10(5e-8):
            raise ValueError('a source-reported zero requires GWS neglog10p')
        variant.update(p_value=None, p_value_raw=str(raw),
                       p_value_status='source_reported_zero')
    elif float(p) == 0.0:
        variant.update(p_value=None, p_value_raw=str(raw),
                       p_value_status='below_float_range')
    elif float(p) >= 5e-8:
        # The exact decimal is significant, but rounding would reach the cutoff.
        variant.update(p_value=None, p_value_raw=str(raw),
                       p_value_status='rounded_at_threshold')
    else:
        variant['p_value'] = float(p)


def core_mapping(variants, genes, *, window_bp=50_000):
    """Map QC/LD-qualified GWS variants using body/window and locus-level fallback.

    Coordinates are 1-based, closed, and on a common genome assembly.
    Input variants retain allele-aware IDs and locus qualification from upstream.
    """
    if not isinstance(window_bp, int) or window_bp < 0:
        raise ValueError('window_bp must be a nonnegative integer')
    by_chrom = {}
    gene_ids = set()
    for gene in genes:
        gene = dict(gene)
        gene['start'], gene['end'] = int(gene['start']), int(gene['end'])
        if gene['start'] < 1 or gene['end'] < gene['start'] or gene['gene_id'] in gene_ids:
            raise ValueError('invalid or duplicate gene interval')
        gene_ids.add(gene['gene_id'])
        by_chrom.setdefault(str(gene['chrom']), []).append(gene)
    groups, seen = {}, set()
    for variant in variants:
        variant = dict(variant)
        if variant['variant_id'] in seen:
            raise ValueError('duplicate variant identity')
        seen.add(variant['variant_id'])
        variant['position'] = int(variant['position'])
        _qualified_p_value(variant)
        if variant['position'] < 1:
            raise ValueError('mapping requires GWS variants at valid positions')
        if variant.get('pip') in ('', None):
            variant['pip'] = None
        else:
            variant['pip'] = float(variant['pip'])
            if not math.isfinite(variant['pip']) or not 0 <= variant['pip'] <= 1:
                raise ValueError('PIP must be missing or in [0,1]')
        groups.setdefault(variant['locus_id'], []).append(variant)
    output = []
    for locus_id, members in groups.items():
        if len({str(v['chrom']) for v in members}) != 1:
            raise ValueError('a locus must lie on one chromosome')
        chrom_genes = by_chrom.get(str(members[0]['chrom']), [])
        lower = min(v['position'] for v in members) - window_bp
        upper = max(v['position'] for v in members) + window_bp
        nearby = [g for g in chrom_genes if g['end'] >= lower and g['start'] <= upper]
        selected = []
        for variant in members:
            position = variant['position']
            for gene in nearby:
                distance = max(gene['start']-position, position-gene['end'], 0)
                if distance <= window_bp:
                    selected.append((distance, variant, gene))
        fallback = not selected
        if fallback:
            # Nearest gene(s) for each eligible variant in a locus with no window link.
            for variant in members:
                pos = variant['position']
                options = [(max(g['start']-pos, pos-g['end'], 0), variant, g) for g in chrom_genes]
                if options:
                    minimum = min(x[0] for x in options)
                    selected.extend(x for x in options if x[0] == minimum)
        for distance, variant, gene in selected:
            output.append({**variant, 'gene_id': gene['gene_id'],
                           'gene_symbol': gene.get('gene_symbol', gene['gene_id']),
                           'distance_bp': distance,
                           'mapping_basis': 'nearest_gene' if fallback else
                           ('gene_body' if distance == 0 else 'positional_window')})
    return output


def parse_subunits(endpoint, delimiter=':'):
    """Split a single-gene or multi-subunit complex endpoint into unique subunit IDs."""
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError('endpoint identifier must be a nonempty string')
    name = endpoint.strip()
    if not delimiter or delimiter not in name:
        return (name,)
    parts = [part.strip() for part in name.split(delimiter)]
    if any(not part for part in parts) or len(set(parts)) != len(parts):
        raise ValueError(f'invalid multi-subunit endpoint: {endpoint!r}')
    return tuple(parts)


def endpoint_genes(channels, *, complex_delimiter=':'):
    """Return sorted unique constituent gene IDs across single-gene or complex channels."""
    genes = set()
    for channel in channels:
        for endpoint in ('ligand', 'receptor'):
            genes.update(parse_subunits(channel[endpoint], complex_delimiter))
    return sorted(genes)


def nominate_channels(mapping, catalogue, *, complex_delimiter=':'):
    """Join direct single-gene or multi-subunit channels to supporting mapping records."""
    by_gene = {}
    for record in mapping:
        by_gene.setdefault(record['gene_id'], []).append(record)
    channels, ledger, seen = [], [], set()
    for channel in catalogue:
        channel = dict(channel)
        if channel['channel_id'] in seen:
            raise ValueError('catalogue channel IDs must be unique')
        seen.add(channel['channel_id'])
        if channel.get('evidence', 'Direct') != 'Direct':
            continue
        links = []
        for endpoint in ('ligand', 'receptor'):
            subunits = parse_subunits(channel[endpoint], complex_delimiter)
            if len(subunits) > 1:
                channel[f'{endpoint}_subunits'] = list(subunits)
            for subunit in subunits:
                for row in by_gene.get(subunit, []):
                    entry = {**row, 'channel_id': channel['channel_id'], 'endpoint_role': endpoint}
                    if len(subunits) > 1:
                        entry['endpoint_gene'] = subunit
                        entry['endpoint_complex'] = channel[endpoint]
                    links.append(entry)
        if links:
            channels.append(channel)
            ledger.extend(links)
    return channels, ledger
