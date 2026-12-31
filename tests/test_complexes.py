"""Multi-subunit ligand-receptor catalogue mapping, complex count aggregation and inference."""
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from lucent import CountCalibrationConfig, SpatialData, aggregate_complex_counts, test_hypothesis
from lucent.cli import main, read_table
from lucent.family import adjust, prepare_batch
from lucent.provenance import core_mapping, endpoint_genes, nominate_channels, parse_subunits
from lucent.spatial import directed_knn


class ComplexEndpointTests(unittest.TestCase):
    def test_parse_subunits_and_endpoint_genes(self):
        self.assertEqual(parse_subunits('ITGB1'), ('ITGB1',))
        self.assertEqual(parse_subunits('ITGA6:ITGB4'), ('ITGA6', 'ITGB4'))
        self.assertEqual(parse_subunits('LAMA3_LAMB3_LAMC2', '_'), ('LAMA3', 'LAMB3', 'LAMC2'))
        self.assertEqual(parse_subunits('GENE:LITERAL', ''), ('GENE:LITERAL',))
        for bad in ('', '   ', 'A::B', ':A', 'A:', 'A:A'):
            with self.assertRaises(ValueError):
                parse_subunits(bad)
        channels = [
            dict(channel_id='c1', ligand='LAMA3:LAMB3:LAMC2', receptor='ITGA6:ITGB4'),
            dict(channel_id='c2', ligand='FN1', receptor='ITGA5:ITGB1'),
        ]
        self.assertEqual(
            endpoint_genes(channels),
            ['FN1', 'ITGA5', 'ITGA6', 'ITGB1', 'ITGB4', 'LAMA3', 'LAMB3', 'LAMC2'],
        )

    def test_nominate_channels_preserves_subunit_provenance_and_single_gene_compat(self):
        genes = [
            dict(gene_id='LAMC2', chrom='1', start=100, end=200),
            dict(gene_id='ITGA6', chrom='2', start=100, end=200),
            dict(gene_id='ITGB4', chrom='17', start=100, end=200),
        ]
        variants = [
            dict(variant_id='v1', locus_id='L1', chrom='1', position=150, p_value=1e-10, pip=0.8),
            dict(variant_id='v2', locus_id='L2', chrom='2', position=150, p_value=1e-9, pip=0.6),
            dict(variant_id='v3', locus_id='L3', chrom='17', position=150, p_value=1e-12, pip=0.9),
        ]
        mapped = core_mapping(variants, genes)
        catalogue = [
            dict(channel_id='single', ligand='LAMC2', receptor='ITGB4'),
            dict(channel_id='hetero', ligand='LAMA3:LAMB3:LAMC2', receptor='ITGA6:ITGB4'),
            dict(channel_id='unlinked', ligand='A:B', receptor='C:D'),
        ]
        channels, ledger = nominate_channels(mapped, catalogue)
        self.assertEqual([c['channel_id'] for c in channels], ['single', 'hetero'])
        # Single-gene channel stays byte-compatible without extra complex keys.
        self.assertNotIn('ligand_subunits', channels[0])
        self.assertNotIn('receptor_subunits', channels[0])
        single_links = [r for r in ledger if r['channel_id'] == 'single']
        self.assertEqual(len(single_links), 2)
        self.assertTrue(all('endpoint_gene' not in r for r in single_links))
        # Complex channel is nominated once while preserving every subunit link.
        self.assertEqual(channels[1]['ligand_subunits'], ['LAMA3', 'LAMB3', 'LAMC2'])
        self.assertEqual(channels[1]['receptor_subunits'], ['ITGA6', 'ITGB4'])
        hetero_links = [r for r in ledger if r['channel_id'] == 'hetero']
        self.assertEqual(
            [(r['variant_id'], r['endpoint_role'], r['endpoint_gene'], r['endpoint_complex'])
             for r in hetero_links],
            [
                ('v1', 'ligand', 'LAMC2', 'LAMA3:LAMB3:LAMC2'),
                ('v2', 'receptor', 'ITGA6', 'ITGA6:ITGB4'),
                ('v3', 'receptor', 'ITGB4', 'ITGA6:ITGB4'),
            ],
        )

    def test_cli_map_custom_delimiter_and_rule_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'v.tsv').write_text(
                'variant_id\tlocus_id\tchrom\tposition\tp_value\tbuild\n'
                'v1\tL1\t1\t150\t1e-10\tGRCh37\n',
                encoding='utf-8',
            )
            (root / 'g.tsv').write_text(
                'gene_id\tchrom\tstart\tend\nLAMC2\t1\t100\t200\n',
                encoding='utf-8',
            )
            (root / 'c.tsv').write_text(
                'channel_id\tligand\treceptor\n'
                'cx\tLAMA3_LAMB3_LAMC2\tITGA6_ITGB4\n',
                encoding='utf-8',
            )
            out1 = root / 'p1.json'
            out2 = root / 'p2.json'
            rule = root / 'rule.json'
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = main([
                    'map', '--variants', str(root / 'v.tsv'), '--genes', str(root / 'g.tsv'),
                    '--catalogue', str(root / 'c.tsv'), '--complex-delimiter', '_',
                    '--export-rule', str(rule), '--output', str(out1),
                ])
            self.assertEqual(rc, 0)
            res1 = json.loads(out1.read_text(encoding='utf-8'))
            self.assertEqual([c['channel_id'] for c in res1['channels']], ['cx'])
            self.assertEqual(res1['genetic_links'][0]['endpoint_gene'], 'LAMC2')
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc2 = main([
                    'map', '--variants', str(root / 'v.tsv'), '--genes', str(root / 'g.tsv'),
                    '--catalogue', str(root / 'c.tsv'), '--rule', str(rule), '--output', str(out2),
                ])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(out2.read_text(encoding='utf-8')), res1)

    def test_aggregate_complex_counts_min_and_geom(self):
        sub = np.array([
            [0, 5, 10],
            [1, 1, 1],
            [2, 8, 4],
            [1, 2, 1],
            [1000, 1000, 1000],
        ], dtype=np.int32)
        np.testing.assert_array_equal(aggregate_complex_counts(sub, 'min'), [0, 1, 2, 1, 1000])
        # geom: row0=0 (zero subunit), row1=1, row2=(64)^(1/3)=4, row3=(2)^(1/3)=1.26->1, row4=1000
        np.testing.assert_array_equal(aggregate_complex_counts(sub, 'geom'), [0, 1, 4, 1, 1000])
        np.testing.assert_array_equal(aggregate_complex_counts(sub[:, :1], 'geom'), sub[:, 0])
        with self.assertRaises(ValueError):
            aggregate_complex_counts(sub, 'mean')
        with self.assertRaises(ValueError):
            aggregate_complex_counts(np.array([[-1, 2]]), 'min')
        with self.assertRaises(ValueError):
            aggregate_complex_counts(np.array([[1.5, 2.0]]), 'geom')

    def test_spatial_with_complexes_calibration_tier2_and_batch_pipeline(self):
        rng = np.random.default_rng(42)
        n = 36
        xy = rng.uniform(size=(n, 2))
        s, r = directed_knn(xy, 4)
        labels = np.array(['Stroma'] * 18 + ['Tumour'] * 18)
        base_sig = rng.poisson(3, size=n) + 1
        # Correlated trimer on sender side and heterodimer on receiver side.
        counts = np.column_stack([
            base_sig,
            base_sig + rng.poisson(1, size=n),
            base_sig + rng.poisson(2, size=n),
            base_sig,
            base_sig + rng.poisson(1, size=n),
        ])
        genes = np.array(['LAMA3', 'LAMB3', 'LAMC2', 'ITGA6', 'ITGB4'])
        total_depth = counts.sum(axis=1).astype(float) + 50.0
        comp = np.column_stack([np.full(n, 0.6), np.full(n, 0.4)])
        data = SpatialData(counts, genes, xy, labels, s, r,
                           total_depth=total_depth, composition=comp)
        enriched = data.with_complexes(['LAMA3:LAMB3:LAMC2', 'ITGA6:ITGB4'], method='geom')
        self.assertIn('LAMA3:LAMB3:LAMC2', enriched.genes)
        self.assertIn('ITGA6:ITGB4', enriched.genes)
        self.assertEqual(set(enriched.derived_genes.tolist()), {'LAMA3:LAMB3:LAMC2', 'ITGA6:ITGB4'})
        # Missing subunit raises unless allow_missing=True.
        with self.assertRaises(ValueError):
            data.with_complexes(['ITGA6:MISSING'])
        skipped = data.with_complexes(['ITGA6:MISSING'], allow_missing=True)
        np.testing.assert_array_equal(skipped.genes, data.genes)
        # Single-hypothesis calibration works natively on aggregated complex columns.
        cfg = CountCalibrationConfig(inner_draws=19, outer_draws=29)
        res = test_hypothesis(enriched, 'LAMA3:LAMB3:LAMC2', 'ITGA6:ITGB4',
                              'Stroma', 'Tumour', seed=11, config=cfg, threads=1)
        self.assertTrue(res['calibration']['evaluable'])
        self.assertIsNotNone(res['calibration']['p'])
        if importlib.util.find_spec('sklearn'):
            t2 = test_hypothesis(enriched, 'LAMA3:LAMB3:LAMC2', 'ITGA6:ITGB4',
                                 'Stroma', 'Tumour', seed=11, config=cfg, threads=1,
                                 tier2={'platform': 'visium'})
            self.assertTrue(t2['tier2']['readouts']['full']['calibration']['evaluable'])
        # Full save/load round-trip + prepare-batch -> batch -> adjust works seamlessly.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            npz = root / 'sec.npz'
            np.savez_compressed(npz, **vars(enriched))
            reloaded = SpatialData.load(npz)
            np.testing.assert_array_equal(reloaded.derived_genes, enriched.derived_genes)
            prov = root / 'prov.json'
            prov.write_text(json.dumps({
                'channels': [dict(channel_id='lam332_a6b4',
                                  ligand='LAMA3:LAMB3:LAMC2',
                                  receptor='ITGA6:ITGB4')]
            }), encoding='utf-8')
            settings = root / 'settings.json'
            settings.write_text(json.dumps({'shallow': [19, 19], 'deep': [29, 29],
                                            'target': 3, 'cutoff': 1.0}), encoding='utf-8')
            plan = root / 'plan'
            prepare_batch(npz, prov, 'S1', plan, settings)
            rows_path = root / 'rows.json'
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = main(['batch', '--input', str(npz), '--config', str(plan / 'batch.json'),
                           '--backend', 'reference', '--output', str(rows_path)])
            self.assertEqual(rc, 0)
            adj = root / 'adjusted.tsv'
            adjust(plan / 'family.tsv', rows_path, adj, 'deep')
            table = read_table(adj)
            self.assertEqual(len(table), 4)
            self.assertEqual({row['ligand'] for row in table}, {'LAMA3:LAMB3:LAMC2'})
            self.assertEqual({row['receptor'] for row in table}, {'ITGA6:ITGB4'})

    @unittest.skipUnless(importlib.util.find_spec('anndata'), 'optional anndata not installed')
    def test_prepare_spatial_complex_aggregation_cli(self):
        import anndata as ad
        import pandas as pd
        from scipy.sparse import csr_matrix

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counts = np.array([
                [0, 4, 2, 10],
                [2, 8, 4, 10],
                [3, 3, 6, 10],
                [4, 9, 1, 10],
            ], dtype=np.int32)
            a = ad.AnnData(
                csr_matrix(counts),
                obs=pd.DataFrame({'type': ['A', 'A', 'B', 'B']}, index=['c1', 'c2', 'c3', 'c4']),
                var=pd.DataFrame(index=['G1', 'G2', 'G3', 'BG']),
                obsm={'spatial': np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])},
            )
            a.write_h5ad(root / 'sec.h5ad')
            (root / 'genes.txt').write_text('G1\nG1:G2\nG1:MISSING\n', encoding='utf-8')
            out = root / 'out.npz'
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = main([
                    'prepare-spatial', '--h5ad', str(root / 'sec.h5ad'),
                    '--genes-file', str(root / 'genes.txt'), '--k', '2',
                    '--label-key', 'type', '--complex-agg', 'geom',
                    '--allow-missing-genes', '--output', str(out),
                ])
            self.assertEqual(rc, 0)
            data = SpatialData.load(out)
            self.assertEqual(data.genes.tolist(), ['G1', 'G1:G2'])
            self.assertEqual(data.derived_genes.tolist(), ['G1:G2'])
            # G1:G2 geom: [0, sqrt(16)=4, sqrt(9)=3, sqrt(36)=6]
            np.testing.assert_array_equal(data.counts[:, 1], [0, 4, 3, 6])
            np.testing.assert_array_equal(data.total_depth, counts.sum(axis=1))
            with np.load(out, allow_pickle=False) as z:
                self.assertEqual(z['missing_genes'].tolist(), ['G1:MISSING'])
                self.assertEqual(str(z['complex_agg']), 'geom')


if __name__ == '__main__':
    unittest.main()
