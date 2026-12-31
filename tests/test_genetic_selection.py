"""End-to-end checks of the aligned genetic evidence examples."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lucent.cli import main

DATA = Path(__file__).resolve().parents[1] / 'examples' / 'genetic_selection'


class GeneticSelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for f in DATA.glob('*.tsv'):
            shutil.copy(f, self.root)

    def run_map(self, name, *opts, mode='functional', error=False):
        out = self.root / 'out.json'
        args = ['map', '--output', str(out)]
        for key in ('variants', 'genes', 'catalogue'):
            args.extend(['--' + key, str(self.root / (key + '.tsv'))])
        if name:
            args.extend(['--evidence', str(self.root / (name + '.tsv'))])
        if name and '--rule' not in opts:
            args.extend(['--build', 'GRCh37', '--mapping-mode', mode])
        self.assertEqual(main(args + list(opts)), 2 if error else 0)
        if not error:
            return json.loads(out.read_text())

    def test_fusion_bounds_and_replay(self):
        path = str(self.root / 'rule.json')
        args = ['--max-score', 'FUSION:TWAS.P=1e-7', '--export-rule', path]
        result = self.run_map('fusion', *args)
        self.assertEqual([c['channel_id'] for c in result['channels']], ['B'])
        self.assertEqual(result, self.run_map('fusion', '--rule', path))
        self.run_map('fusion', '--rule', path, '--max-score', 'FUSION:TWAS.P=1', error=True)
        self.run_map('fusion', *args, '--min-score', 'FUSION:TWAS.P=0.2', error=True)
        self.run_map('fusion', '--max-score', 'FUSION:TWAS.P=nan', error=True)
        self.run_map(None, '--max-score', 'FUSION:TWAS.P=1', error=True)
        self.assertNotIn('max_scores', self.run_map(None, '--build', 'GRCh37')['rule']['selection'])

    def test_signal_intersection(self):
        def select(*extra):
            return self.run_map('coloc', '--min-score', 'COLOC:PP.H4=0.8', *extra,
                                mode='intersection')['mapping_records']
        self.assertEqual([r['variant_id'] for r in select()], ['1:100:A:G', None])
        self.assertEqual(select('--min-pip', '0.1'), [])
        self.assertEqual(select('--variant', '1:100:A:G'), [])
        path = self.root / 'coloc.tsv'
        path.write_text(path.read_text().replace('S1', 'unknown'))
        self.assertEqual(select(), [])
        path.write_text(path.read_text().replace('unknown', ''))
        self.run_map('coloc', mode='intersection', error=True)

    def test_exact_intersection(self):
        def select():
            return self.run_map('susie', '--min-score', 'SuSiE:PIP=0.9',
                                mode='intersection')['mapping_records']
        self.assertEqual([r['variant_id'] for r in select()], ['1:100:A:G'] * 2)
        path = self.root / 'susie.tsv'
        path.write_text(path.read_text().replace('G1', 'G3'))
        self.assertEqual(select(), [])

    def test_smr_same_row(self):
        src = self.root / 'smr.tsv'
        header, first, *rest = src.read_text().splitlines()
        with src.open('a') as stream:
            for value in ('0.05', 'NA', ''):
                stream.write(first.replace('0.21', value) + '\n')
            stream.write(first.replace('0.02', '0.05') + '\n')
        subprocess.run([sys.executable, DATA / 'filter_smr.py', src,
                        self.root / 'filtered.tsv'], check=True)
        rows = self.run_map('filtered')['mapping_records']
        self.assertEqual([r['gene_id'] for r in rows], ['G1'])
        self.assertEqual(rows[0]['external_evidence']['HEIDI.P'], '0.21')
