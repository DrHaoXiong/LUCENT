"""Run complete common-marginal source families and matched target readouts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy

from .. import __version__
from ..calibration.optimized.sequential import Stopped, stopped_p
from . import preflight, project, report, scan, track
from .files import digest, identity, require, table, write


def _engine():
    # A package version alone is ambiguous in a source checkout.
    package = Path(__file__).resolve().parents[1]
    files = {str(f.relative_to(package).as_posix()): digest(f)
             for f in sorted(package.rglob('*')) if f.suffix in ('.py', '.c', '.h')}
    return dict(lucent=__version__, numpy=np.__version__, scipy=scipy.__version__,
                implementation=identity(files))


def _reuse(folder, signature, settings):
    """Accept only complete W1 results, with the same family and random-stream inputs."""
    manifest = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))
    path = folder / 'stages.json'
    require(manifest.get('scan_signature') == signature, 'Incompatible source run for --reuse-scan')
    require(digest(path) == manifest['sha256']['stages.json'], 'Staged result checksum mismatch')
    records = json.loads(path.read_text(encoding='utf-8'))
    for row in records:
        for stage in ('shallow', 'deep'):
            if stage == 'deep' and row[stage] is None:
                continue
            item = Stopped(**row[stage])
            require(stopped_p(item.hits, item.draws, settings[stage][1], settings['target']) == item.p,
                    'Invalid saved sequential p')
            row[stage] = item
    return records


def _input_files(config, cfg):
    files = {'project': config, 'samples': config.parent / cfg['samples']}
    if 'aliases' in cfg:
        files['aliases'] = config.parent / cfg['aliases']
    for key, value in cfg['genetics'].items():
        if key != 'window_bp':
            files[key] = config.parent / value
    return files


def run_project(config, out, *, workers=None, plan_only=False, until='report', reuse_scan=None):
    """Run from a TOML path. Return the plan, final table or validated offline report path."""
    config, out = Path(config).resolve(), Path(out)
    require(until in ('scan', 'track', 'report'), 'Unknown final workflow stage')
    require(not (plan_only and reuse_scan), 'Choose --plan or --reuse-scan')
    require(not out.exists(), f'Output directory already exists: {out}')
    try:
        cfg = project.settings(config, workers)
        files = _input_files(config, cfg)
        hashes = {k: digest(path) for k, path in files.items()}
        ledger = project.provenance(config.parent, cfg)
        links = report.report_links(ledger, cfg['build'])
        spatial_hashes = {}
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent, prefix='.lucent-inputs-') as temp:
            staging = Path(temp)/'prepared'
            staging.mkdir()
            samples = project.sections(config.parent, cfg, ledger['channels'], staging, spatial_hashes)
            out.mkdir(exist_ok=False)
            if any(staging.iterdir()):
                staging.rename(out/'prepared')
                for s in samples:
                    if s.file.parent == staging:
                        s.file = out/'prepared'/s.file.name
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f'Invalid project input or provenance field: {exc}') from exc
    source, targets = samples[0], samples[1:]
    rows = scan.family(source, ledger['channels'])
    details = scan.plan(samples, rows, cfg)
    preflight.resources(samples, cfg, out, details)
    engine = _engine()
    write(out/'inputs.json', dict(engine=engine, files=hashes, config=cfg,
          sections=[dict(section_id=s.section_id, donor_id=s.donor_id, role=s.role,
                         sha256=s.sha256, source_to_local=s.local, preparation=s.preparation)
                    for s in samples]))
    write(out/'provenance.json', ledger)
    table(out/'family.tsv', rows, scan.FAMILY)
    write(out/'plan.json', details)
    write(out/'batch.json', scan.batch_config(source, rows, cfg['scan']))
    print(f"{source.section_id}: {len(rows)} hypotheses, {details['evaluable']} evaluable, "
          f"{details['eligible']} positive across {details['receiver_groups']} receiver groups", flush=True)
    for s in samples:
        info = s.preparation
        print(f"{s.section_id}: {info['locations']} locations, {info['edges']} edges, "
              f"{info['measured_endpoints']}/{info['endpoints']} measured endpoints "
              f"({info['graph']})", flush=True)
    for message in details['warnings']:
        print('Warning:', message, flush=True)
    if plan_only:
        capacity = details['resources']
        print(f"Source: {details['receiver_groups']} active groups, largest pool "
              f"{details['largest_active_pool']}, one dense matrix "
              f"{details['one_dense_matrix_bytes'] / 2**30:.3f} GiB. "
              f"Logical CPUs: {capacity['logical_cpus']}. No simulations run.")
        return out/'plan.json'

    signature = identity('lucent-scan/1', engine, source.sha256, source.section_id, source.donor_id,
                         cfg['build'], cfg['trait'], cfg['scan'], digest(out/'family.tsv'),
                         digest(out/'provenance.json'))
    if reuse_scan is None:
        stages = scan.calibrate(source, rows, cfg['scan'])
    else:
        stages = _reuse(Path(reuse_scan), signature, cfg['scan'])
    scan.adjust(rows, cfg['scan'], stages)
    write(out/'stages.json', stages)
    del stages
    result = out/'association.tsv'
    table(result, rows, scan.FAMILY+' status screen_p deep_p correction_p BH BY')
    selected = []
    if until != 'scan' and targets:
        selected = track.nominate(rows, cfg['tracking']['selection'])
    if until != 'scan':
        for row in rows:
            row.setdefault('selected', False)
        write(out/'nominations.json', dict(source=source.section_id, requested=bool(targets),
              rule=cfg['tracking']['selection'], unit_ids=[x['id'] for x in selected]))
        print(f'Tracking {len(selected)} candidates across {len(targets)} target sections', flush=True)
        evidence, summaries, candidates = track.consistency(targets, selected, cfg['tracking'])
        result = out/'tracking.tsv'
        table(result, evidence, track.TRACK_COLUMNS)
        table(out/'consistency.tsv', summaries, 'section_id donor_id '+track.SUMMARY_COLUMNS)
        table(out/'candidates.tsv', candidates, 'id channel_id sender receiver '+track.SUMMARY_COLUMNS)
    if until == 'report':
        check = report.deliver(out/'report', cfg, samples, links, rows, evidence, summaries, candidates)
        write(out/'verification.json', check)
        result = out/'report/index.html'

    require(all(value == digest(file) for file, value in spatial_hashes.items()) and
            all(s.sha256 == digest(s.file) for s in samples if s.file not in spatial_hashes) and
            all(hashes[k] == digest(f) for k, f in files.items()), 'Inputs changed during the run')
    manifest = dict(stage=until, scan_signature=signature, reused_scan=reuse_scan is not None,
                    sha256={f.name: digest(f) for f in sorted(out.iterdir()) if f.is_file()})
    if until == 'report':
        manifest['report_manifest'] = digest(out/'report/REPORT_MANIFEST.json')
    write(out/'complete.json', manifest)
    return result
