"""A complete family includes unavailable and nonpositive pairs even if no job runs."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lucent.cli import main, read_table
from lucent.family import adjust, prepare_batch


class FamilyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.npz, self.ledger = root/'data.npz', root/'provenance.json'
        self.family, self.cfg = root/'family.tsv', root/'batch.json'
        self.results, self.table = root/'rows.json', root/'table.tsv'
        # The A -> B edges connect matching raw ranks, or their exact reverse.
        x = np.arange(10)
        np.savez(self.npz, counts=np.column_stack([np.tile(v, 2) for v in (x, x, x[::-1])]),
                 genes=['L','R','N'], labels=['A']*10+['B']*10,
                 coordinates=np.column_stack((np.arange(20), np.zeros(20))),
                 sender=x, receiver=x+10)
        channels = [dict(channel_id=g, ligand=g, receptor='R') for g in ('L','N','R','missing')]
        self.ledger.write_text(json.dumps({'channels':channels}))

    def plan(self, three=False):
        settings = self.root/'settings.json'
        settings.write_text(json.dumps({'ultra':[249999,99999]} if three else {}))
        prepare_batch(self.npz, self.ledger, 'source', self.root, settings)
        cfg = json.loads(self.cfg.read_text())
        meta = cfg.pop('prepared')
        plan = cfg.pop('hypotheses')
        self.assertEqual(len(plan),1)
        self.assertEqual(cfg.pop('section'),'source')
        self.assertEqual(cfg['cutoff'],.005)
        return dict(section='source', prepared=meta, input_sha256=meta['input_sha256'], settings=cfg,
                    rows=[dict(id=plan[0]['id'], shallow=dict(hits=0,draws=1999,p=.0005),
                               deep=dict(hits=0,draws=19999,p=.00005),family_input=.00005)])

    def test_complete_family_and_both_corrections(self):
        run = self.plan()
        self.results.write_text(json.dumps(run))
        adjust(self.family,self.results,self.table,'deep')
        table = read_table(self.table)
        self.assertEqual(len(table),16)
        self.assertEqual(sum(x['reason']=='UNMEASURED_ENDPOINT' for x in table),4)
        self.assertEqual(sum(x['reason']=='SAME_GENE' for x in table),4)
        self.assertEqual(sum(x['reason']=='NONPOSITIVE' for x in table),1)
        self.assertEqual(sum(x['reason']=='NO_EDGES' for x in table),6)
        positive = next(x for x in table if x['reason']=='POSITIVE')
        self.assertAlmostEqual(float(positive['BH']),.00005*16)
        self.assertAlmostEqual(float(positive['BY']),.00005*16*sum(1/j for j in range(1,17)))
        for x in table:
            if x['reason']!='POSITIVE':
                self.assertEqual(float(x['correction_p']),1.)
                self.assertEqual(x['screen_p'],'1.0' if x['reason']=='NONPOSITIVE' else '')

    def test_stage_identity_and_cad_substitution(self):
        run = self.plan(True)
        row = run['rows'][0]
        row.update(ultra=dict(hits=0,draws=99999,p=.00001),ultra_family_input=.00001)
        for stage, expected in [('deep',.00005),('ultra',.00001),('cad-combined',.00001)]:
            self.results.write_text(json.dumps(run))
            out=self.root/(stage+'.tsv')
            adjust(self.family,self.results,out,stage)
            self.assertAlmostEqual(min(float(x['correction_p']) for x in read_table(out)),expected)
        # Extra historical CAD promotions must contribute 1 to the combined family.
        run['settings']['cutoff']=.02
        row['shallow']=dict(hits=19,draws=1999,p=.01)
        self.results.write_text(json.dumps(run))
        adjust(self.family,self.results,self.table,'cad-combined')
        self.assertTrue(all(float(x['correction_p'])==1 for x in read_table(self.table)))

    def test_reject_omissions_mixed_family_and_invalid_stopping(self):
        run=self.plan()
        row=run['rows'][0]
        for records in [[], [row,row], [dict(row,deep=None,family_input=1.)],
                        [dict(row,deep=dict(hits=1,draws=19999,p=.00005))]]:
            self.results.write_text(json.dumps(dict(run,rows=records)))
            with self.assertRaises(ValueError):
                adjust(self.family,self.results,self.table,'deep')
        self.results.write_text(json.dumps(run))
        self.family.write_bytes(self.family.read_bytes().rsplit(b'\n',2)[0]+b'\n')
        with self.assertRaisesRegex(ValueError,'unchanged'):
            adjust(self.family,self.results,self.table,'deep')
        self.assertFalse(self.table.exists())

    def test_no_eligible_jobs(self):
        self.ledger.write_text(json.dumps({'channels':[dict(channel_id='m',ligand='absent',receptor='R')]}))
        prepare_batch(self.npz,self.ledger,'source',self.root)
        self.assertEqual(main(['batch','--input',str(self.npz),'--config',str(self.cfg),
                               '--output',str(self.results)]),0)
        adjust(self.family,self.results,self.table,'deep')
        table=read_table(self.table)
        self.assertEqual(len(table),4)
        self.assertTrue(all(float(x['BH'])==1 for x in table))
