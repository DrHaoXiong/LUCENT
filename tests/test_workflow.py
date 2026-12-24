"""End-to-end and failure-path checks for the workflow layer."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import platform
import runpy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import false_discovery_control

from lucent.cli import main, read_table
from lucent.calibration.optimized.sequential import Stopped
from lucent.report.verify import verify_report
from lucent.spatial import SpatialData
from lucent.workflow import run_project, scan, track
from lucent.workflow.report import report_links


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Workflow(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        demo = Path(__file__).resolve().parents[1]/'examples/workflow/make_inputs.py'
        self.config = runpy.run_path(str(demo))['create'](self.root/'demo')
        self.out = self.root/'result'
        output = redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def cli(self, out, *args):
        stream = io.StringIO()
        with redirect_stderr(stream):
            code = main(['run', str(self.config), '--out', str(out), *map(str, args)])
        self.assertEqual(code, 0, stream.getvalue())

    def replace(self, old, new, name='project.toml'):
        path = self.config.parent/name
        text = path.read_text(encoding='utf-8')
        self.assertIn(old, text)
        path.write_text(text.replace(old, new), encoding='utf-8')

    def test_plan_map_roundtrip_and_existing_output(self):
        with patch.object(scan, 'calibrate_batch', side_effect=AssertionError), \
                patch.object(track, 'test_hypothesis', side_effect=AssertionError):
            self.cli(self.out, '--plan', '--workers', 2)
        plan = load(self.out/'plan.json')
        self.assertEqual((plan['family'],plan['evaluable'],plan['eligible']), (20,8,4))
        self.assertEqual(plan['scan']['workers'], 2)
        self.assertEqual(plan['missing_labels'], {'S2':[], 'S3':['Epithelium']})
        self.assertEqual(len(load(self.out/'batch.json')['hypotheses']), 4)
        self.assertFalse((self.out/'complete.json').exists())
        self.assertFalse((self.out/'stages.json').exists())
        self.assertEqual(len(load(self.out/'provenance.json')['genetic_links']), 12)
        text = self.config.read_text()
        self.config.write_text(text[:text.index('[genetics]')] +
                               '[genetics]\nprovenance = "../result/provenance.json"\n')
        other = self.root/'from_map'
        self.cli(other, '--plan')
        self.assertEqual((other/'family.tsv').read_bytes(), (self.out/'family.tsv').read_bytes())
        with self.assertRaisesRegex(ValueError, 'already exists'):
            run_project(self.config, self.out)

    def test_source_only_no_positive(self):
        self.replace('aliases = "aliases.tsv"', '')
        path = self.config.parent/'samples.tsv'
        path.write_text('\n'.join(path.read_text().splitlines()[:2])+'\n')
        path = self.config.parent/'catalogue.tsv'
        path.write_text('\n'.join(path.read_text().splitlines()[0:1]+path.read_text().splitlines()[3:]))
        with patch.object(scan, 'calibrate_batch', side_effect=AssertionError):
            self.cli(self.out)
        self.assertEqual(len(read_table(self.out/'association.tsv')), 12)
        self.assertTrue(all(float(r['BH']) == 1 and not r['screen_p']
                            for r in read_table(self.out/'association.tsv')))
        self.assertEqual(read_table(self.out/'tracking.tsv'), [])
        self.assertFalse(load(self.out/'nominations.json')['requested'])
        self.assertEqual(verify_report(self.out/'report')['counts']['sections'], 1)

    def test_promotion_and_incomplete_results(self):
        with patch.object(scan, 'calibrate_batch', return_value=[]):
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                run_project(self.config, self.out)
        self.assertFalse((self.out/'complete.json').exists())
        with self.assertRaisesRegex(ValueError, 'promotion'):
            scan.adjust([dict(id='a', eligible=True)], {'cutoff':.05},
                        [dict(id='a', shallow=Stopped(0,19,.05), deep=None, family_input=1.)])

    def test_bad_metadata(self):
        self.replace('S3\tD3','S3\tD2','samples.tsv')
        with self.assertRaisesRegex(ValueError, 'donor_id'):
            run_project(self.config, self.out, plan_only=True)
        self.replace('S3\tD2','S3\tD3','samples.tsv')
        self.replace('Connective\tStroma', 'Connective\tEpithelium', 'aliases.tsv')
        with self.assertRaisesRegex(ValueError, 'merge'):
            run_project(self.config, self.out, plan_only=True)
        self.replace('workers = 1', 'workers = true')
        with self.assertRaisesRegex(ValueError, 'workers'):
            run_project(self.config, self.out, plan_only=True)
        self.assertFalse(self.out.exists())

    def test_no_edges_small_pool(self):
        data = SpatialData.load(self.config.parent/'source.npz')
        data.labels[:] = 'A'
        data.labels[0] = 'B'
        data.receiver = np.array([0])
        data.sender = np.array([1])
        rows = [dict(ligand='L', receptor='R', sender=a, receiver=b)
                for a,b in [('A','B'), ('B','A')]]
        scan.score_rows(data, {'A':'A','B':'B'}, rows)
        self.assertEqual([r['reason'] for r in rows], ['RECEIVER_POOL_TOO_SMALL', 'NO_EDGES'])

    def test_tracking_rules_and_absent_denominators(self):
        self.assertEqual([track.direction(v) for v in (None, -1e-12, 0., 1e-12, 2e-12)],
                         [None, 'zero', 'zero', 'zero', 'positive'])
        empty = track.summarize([])
        self.assertIsNone(empty['coverage'])
        self.assertIsNone(empty['nominal'])
        rows = [dict(screen_p=p, deep_p=.01, BH=p, evaluable=True) for p in [.05,.049]]
        for rule in ('deep_bh','screen_nominal'):
            self.assertEqual(track.nominate(rows,rule), rows[1:])

    def test_duplicate_external_evidence_preserved(self):
        links = [dict(channel_id='c', locus_id='l', gene_id='g', endpoint_role='ligand',
                      mapping_basis='external', external_evidence={'source':k}) for k in ['a','b']]
        saved = report_links({'genetic_links':links}, 'GRCh37')
        self.assertEqual(len(saved),1)
        self.assertEqual([r['external_evidence']['source'] for r in saved[0]['supporting_records']], ['a','b'])

    @unittest.skipUnless(platform.system() == 'Linux' and platform.machine() == 'x86_64', 'Native batch')
    def test_nngp_source_scores_only(self):
        self.replace('sampler = "eigen"', 'sampler = "nngp64"')
        self.replace('mode = "calibrated"', 'mode = "scores"')
        self.cli(self.out, '--workers', '2')
        self.assertEqual(len(load(self.out/'stages.json')), 4)
        self.assertEqual(len(read_table(self.out/'tracking.tsv')), 16)
        for r in read_table(self.out/'consistency.tsv'):
            self.assertEqual(r['with_p'], '0')
            self.assertEqual(r['nominal'], '')
        self.assertEqual(verify_report(self.out/'report')['counts']['sections'], 3)

    @unittest.skipUnless(platform.system() == 'Linux' and platform.machine() == 'x86_64', 'Native batch')
    def test_full_cli_and_scan_reuse(self):
        self.cli(self.out)
        self.assertTrue((self.out/'complete.json').is_file())
        raw = self.root/'batch.json'
        self.assertEqual(main(['batch','--input', str(self.config.parent/'source.npz'),
                               '--config',str(self.out/'batch.json'),'--output',str(raw)]),0)
        self.assertEqual(load(raw)['rows'], load(self.out/'stages.json'))
        rows = read_table(self.out/'association.tsv')
        self.assertEqual(len(rows),20)
        self.assertEqual(sum(bool(x['screen_p']) for x in rows),8)
        self.assertEqual(sum(x['reason']=='NONPOSITIVE' and float(x['screen_p'])==1 for x in rows),4)
        for method in ('BH','BY'):
            expected = false_discovery_control([float(x['deep_p'] or 1) for x in rows],
                                               method=method.lower())
            np.testing.assert_array_equal(expected, [float(x[method]) for x in rows])
        targets = read_table(self.out/'tracking.tsv')
        self.assertEqual(len(targets), 16)
        self.assertEqual(sum(x['reason']=='MISSING_LABEL' and not x['p'] for x in targets),6)
        self.assertEqual(sum(bool(x['p']) for x in targets),10)
        stats = read_table(self.out/'consistency.tsv')
        self.assertEqual([float(x['coverage']) for x in stats],[1,.25])
        self.assertEqual([float(x['positive_among_evaluable']) for x in stats],[.5,.5])
        self.assertEqual([float(x['positive_yield']) for x in stats],[.5,.125])
        self.assertEqual(len(read_table(self.out/'candidates.tsv')),8)
        self.assertEqual(verify_report(self.out/'report')['counts'],
                         dict(units=20, sections=3, genetic_links=12, donor_evidence=16))
        self.replace('mode = "calibrated"', 'mode = "scores"')
        other = self.root/'reused'
        with patch.object(scan, 'calibrate_batch', side_effect=AssertionError), \
                patch.object(track, 'test_hypothesis', side_effect=AssertionError):
            self.cli(other,'--reuse-scan',self.out,'--until','track')
        self.assertEqual((other/'association.tsv').read_bytes(),(self.out/'association.tsv').read_bytes())
        self.assertTrue(all(not x['p'] for x in read_table(other/'tracking.tsv')))
        self.assertFalse((other/'report').exists())
        self.replace('all_evaluable','deep_bh')
        zero = self.root/'zero'
        self.cli(zero,'--reuse-scan',self.out)
        self.assertEqual(read_table(zero/'tracking.tsv'),[])
        self.assertTrue(all(not x['coverage'] for x in read_table(zero/'consistency.tsv')))
        self.replace('cutoff = 0.25', 'cutoff = 0.3')
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            run_project(self.config, self.root/'changed', reuse_scan=self.out)
        self.replace('cutoff = 0.3', 'cutoff = 0.25')
        (self.out/'stages.json').write_text('[]')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            run_project(self.config, self.root/'bad', reuse_scan=self.out)
