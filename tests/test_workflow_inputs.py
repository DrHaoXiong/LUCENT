"""Project discovery, input integrity and equivalence of spatial preparation."""
import importlib.util
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import platform
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lucent.cli import main, read_table
from lucent.spatial import SpatialData, directed_knn
from lucent.workflow import run_project
from lucent.workflow.files import digest
from lucent.workflow.h5ad import extract


class ProjectTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.study = self.base/'original study'
        self.study.mkdir()
        self.project = self.base/'project'
        self.out = self.base/'plan'
        self.config = self.project/'project.toml'
        demo = Path(__file__).resolve().parents[1]/'examples/workflow'
        for f in ('catalogue.tsv', 'genes.tsv', 'variants.tsv'):
            shutil.copyfile(demo/f, self.study/f)
        self.xy = np.random.default_rng(32).uniform(size=(20,2))
        self.cells = np.array([f'c{i}' for i in range(20)])
        self.labels = np.where(np.arange(20)<10, 'X', 'Y')
        self.counts = np.stack([np.arange(20), np.arange(20)%3, np.zeros(20)],axis=1).astype(int)

    def cli(self,*args):
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            code = main(list(map(str,args)))
        self.assertEqual(code,0,stderr.getvalue())

    def init(self,*extra):
        self.cli('init','--input',self.study,'--out',self.project,'--build','synthetic',
                 '--trait','Synthetic',*extra)

    def npz(self, name, **extra):
        np.savez(self.study/name, counts=self.counts, labels=self.labels, coordinates=self.xy,
                 unit_ids=self.cells, genes=['L','R','Z'], **extra)

    def plan(self):
        with patch('lucent.workflow.scan.calibrate_batch', side_effect=AssertionError):
            self.cli('run',self.config,'--plan','--out',self.out)
        return json.loads((self.out/'plan.json').read_text())


class ProjectInputs(ProjectTest):
    def test_npz_knn_exact_edges_and_missing_features(self):
        self.npz('slide.npz')
        self.init('--one-section-per-donor','--k',4)
        plan = self.plan()
        self.assertEqual(plan['family'],20)
        info = plan['sections']['slide']
        self.assertEqual(info['missing_endpoints'],['N','UNMEASURED'])
        self.assertEqual(info['all_zero_endpoints'],['Z'])
        self.assertEqual(info['edges'],80)
        data = SpatialData.load(self.out/info['prepared'])
        expected = directed_knn(self.xy,4)
        np.testing.assert_array_equal(data.sender,expected[0])
        np.testing.assert_array_equal(data.receiver,expected[1])
        self.assertIn('logical_cpus',plan['resources'])
        self.assertFalse((self.out/'stages.json').exists())

    def test_no_guessing_or_overwriting(self):
        self.npz('B.npz')
        self.npz('A.npz')
        self.cli('init','--input',self.study,'--out',self.project)
        sheet = read_table(self.project/'samples.tsv')
        self.assertEqual([r['section_id'] for r in sheet],['A','B'])
        self.assertTrue(all(not r['donor_id'] and not r['role'] for r in sheet))
        self.assertGreaterEqual(len(json.loads((self.project/'init.json').read_text())['review']),5)
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(['init','--input',str(self.study),'--out',str(self.project)]),2)
        with self.assertRaises(ValueError):
            run_project(self.config,self.out,plan_only=True)

    def test_existing_graph_and_manifest(self):
        sender, receiver = directed_knn(self.xy,2)
        self.npz('slide.npz', sender=sender, receiver=receiver)
        (self.study/'samples.tsv').write_text('section_id\tdonor_id\trole\tspatial\n'
                                               'Source\tD1\tsource\tslide.npz\n')
        self.init('--k',8)
        info = self.plan()['sections']['Source']
        self.assertEqual((info['edges'],info['graph']),(40,'embedded'))
        self.assertFalse((self.out/'prepared').exists())

    def test_external_graph_alignment(self):
        self.npz('slide.npz')
        sender,receiver = directed_knn(self.xy,3)
        graph = self.study/'slide.graph.npz'
        np.savez(graph,unit_ids=self.cells[::-1],sender=sender,receiver=receiver)
        self.init('--one-section-per-donor')
        with self.assertRaisesRegex(ValueError,'observation order'):
            run_project(self.config,self.out,plan_only=True)
        self.assertFalse(self.out.exists())
        np.savez(graph,unit_ids=self.cells,sender=sender,receiver=receiver)
        self.assertEqual(self.plan()['sections']['slide']['graph'],'saved')


@unittest.skipUnless(importlib.util.find_spec('anndata'), 'optional anndata not installed')
class H5adInputs(ProjectTest):
    def setUp(self):
        super().setUp()
        import anndata as ad
        import pandas as pd
        from scipy.sparse import csr_matrix, csc_matrix
        idx = [f'c{i}' for i in range(40)]
        obs = pd.DataFrame({'region':list(self.labels)*2,'sample':['A']*20+['B']*20},index=idx)
        var = pd.DataFrame({'gene_ids':['L','R','Z']},index=['a','b','c'])
        xy = np.vstack([self.xy,self.xy])
        self.a = ad.AnnData(np.full((40,3),.25),obs=obs,var=var,obsm={'spatial':xy})
        values = np.vstack([self.counts, self.counts[::-1]])
        self.a.layers['counts'] = csr_matrix(values)
        self.a.layers['cols'] = csc_matrix(values)
        self.a.layers['dense'] = values
        raw = ad.AnnData(csr_matrix(values[:,[1,0]]), obs=obs.copy(), var=var.iloc[[1,0]].copy())
        self.a.raw = raw
        self.path = self.study/'combined.h5ad'
        self.a.write_h5ad(self.path)
        self.settings = dict(section_key='sample', section_value='A', layer='counts', label_key='region')

    def initialize(self):
        self.init('--source','A','--section-key','sample','--one-section-per-donor',
                  '--label-key','region','--layer','counts','--k',3)

    def test_split_before_knn_and_rank(self):
        before = digest(self.path)
        self.initialize()
        info = self.plan()['sections']
        self.assertEqual(set(info),{'A','B'})
        for key in info:
            self.assertEqual(info[key]['gene_key'],'gene_ids')
            spatial = SpatialData.load(self.out/info[key]['prepared'])
            np.testing.assert_array_equal(spatial.counts,self.counts if key=='A' else self.counts[::-1])
            np.testing.assert_array_equal(spatial.coordinates,self.xy)
            np.testing.assert_array_equal(spatial.receiver,directed_knn(self.xy,3)[1])
        self.assertEqual(digest(self.path),before)

    def test_dense_sparse_raw_axes(self):
        for source in ('counts','dense','cols','raw.X'):
            with self.subTest(source=source):
                data,_ = extract(self.path,dict(self.settings,layer=source),{'L','Z','R'})
                expected = self.counts[:,[1,0]] if source=='raw.X' else self.counts
                np.testing.assert_array_equal(data['counts'],expected)
                np.testing.assert_array_equal(data['unit_ids'],self.cells)
        empty,_ = extract(self.path,self.settings,{'missing'})
        self.assertEqual(empty['counts'].shape,(20,0))

    def test_refuse_unsafe_selections(self):
        with self.assertRaisesRegex(ValueError,'Multiple obs'):
            extract(self.path,dict(layer='counts',label_key='region'),{'L'})
        with self.assertRaisesRegex(ValueError,'count source'):
            extract(self.path,dict(self.settings,layer=''),{'L'})
        self.initialize()
        self.config.write_text(self.config.read_text().replace('layer = "counts"','layer = "X"'))
        with self.assertRaisesRegex(ValueError,'integer'):
            run_project(self.config,self.out,plan_only=True)
        self.assertFalse(self.out.exists())

    def test_ambiguous_gene_key(self):
        self.a.var['symbol'] = ['R','L','Z']
        self.a.write_h5ad(self.path)
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            extract(self.path,self.settings,{'L','R'})
        self.a.var['gene_ids'] = ['L','L','Z']
        self.a.write_h5ad(self.path)
        with self.assertRaisesRegex(ValueError,'Duplicate endpoint'):
            extract(self.path,dict(self.settings,gene_key='gene_ids'),{'L'})

    @unittest.skipUnless(platform.system()=='Linux' and platform.machine()=='x86_64','Native batch')
    def test_h5ad_entire_workflow_and_reuse(self):
        self.initialize()
        with self.config.open('a') as f:
            f.write('\n[scan]\nshallow=[7,9]\ndeep=[9,11]\ntarget=2\n'
                    '[tracking]\nmode="scores"\nselection="all_evaluable"\n')
        self.cli('run',self.config,'--out',self.out)
        self.assertTrue((self.out/'report/index.html').exists())
        other = self.base/'again'
        with patch('lucent.workflow.scan.calibrate_batch',side_effect=AssertionError):
            self.cli('run',self.config,'--reuse-scan',self.out,'--out',other)
        self.assertEqual((self.out/'tracking.tsv').read_bytes(),(other/'tracking.tsv').read_bytes())
        self.assertGreater(len(read_table(other/'tracking.tsv')),0)
