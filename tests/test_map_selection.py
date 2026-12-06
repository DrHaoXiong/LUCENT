"""Genetic selectors must preserve locus fallback and native evidence scope."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from lucent.cli import main


class MapSelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.write('v', 'variant_id\tlocus_id\tchrom\tposition\tp_value\trsid\tpip\tbuild\n'
                   'x\tA\t1\t99\t1e-10\trs1\t0.9\tGRCh37\n'
                   'y\tA\t1\t999\t1e-12\trs2\t\tGRCh37\n'
                   'z\tB\t2\t99\t1e-11\trs1\t\tGRCh37\n')
        self.write('g', 'gene_id\tchrom\tstart\tend\nG\t1\t90\t110\nH\t1\t500000\t500010\n')
        self.write('c', 'channel_id\tligand\treceptor\np\tG\tZ\nq\tZ\tH\n')
        self.write('e', 'locus_id\tvariant_id\tgene_id\tbuild\tsource\tversion\tmetric\tscore\ttissue\n'
                   'A\t\tH\tGRCh37\tL2G\tv1\tL2G\t0.95\tgeneral\n'
                   'A\tx\tH\tGRCh37\tABC\tv2\tABC\t0.22\tartery\n')

    def write(self, file, content):
        (self.root/file).write_text(content, encoding='utf-8')

    def invoke(self, *options, ok=True):
        args=['map','--variants','v','--genes','g','--catalogue','c','--output','out']
        args.extend(options)
        for i, v in enumerate(args):
            if v in ('--variants','--genes','--catalogue','--output','--export-rule','--rule','--evidence','--loci-file'):
                args[i+1]=str(self.root/args[i+1])
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code=main(args)
        self.assertEqual(code,0 if ok else 2)
        if ok:
            return json.loads((self.root/'out').read_text())

    def test_whole_locus_and_variant(self):
        result=self.invoke('--region','1:995-1000','--build','GRCh37','--window-bp','0')
        self.assertEqual(result['nominated_loci'],['A'])
        self.assertEqual([r['variant_id'] for r in result['mapping_records']],['x'])
        self.assertEqual(self.invoke('--variant','y','--window-bp','0')['mapping_records'],[])
        self.invoke('--variant','rs1',ok=False)
        self.invoke('--locus','missing',ok=False)
        self.write('list','# no ids\n')
        self.invoke('--loci-file','list',ok=False)

    def test_typed_rules(self):
        args=['--evidence','e','--mapping-mode','functional','--build','GRCh37']
        rows=self.invoke(*args,'--min-score','L2G:L2G=0.8')['genetic_links']
        self.assertEqual(len(rows),1)
        self.assertIsNone(rows[0]['variant_id'])
        self.assertIsNone(rows[0]['pip'])
        rows=self.invoke(*args,'--min-pip','0.8')['genetic_links']
        self.assertEqual([(r['variant_id'],r['endpoint_role']) for r in rows],[('x','receptor')])
        self.assertEqual(self.invoke(*args,'--source','L2G','--tissue','artery')['channels'],[])
        self.assertEqual(len(self.invoke(*args,'--variant','x')['genetic_links']),1)
        self.assertEqual(len(self.invoke(*args)['channels']),1)
        self.invoke(*args,'--min-score','L2G:L2G=nan',ok=False)
        self.invoke('--evidence','e','--mapping-mode','functional','--build','GRCh38',ok=False)

    def test_declared_gene_build_must_match(self):
        self.write('g', 'gene_id\tchrom\tstart\tend\tgenome_build\nG\t1\t90\t110\tGRCh38\n')
        self.invoke('--build', 'GRCh37', ok=False)
        self.invoke('--build', 'GRCh38', ok=False)

    def test_rule_replays_and_checks_content(self):
        self.write('list','A\n')
        first=self.invoke('--loci-file','list','--export-rule','rule')
        self.write('list','B\n')
        self.assertEqual(first,self.invoke('--rule','rule'))
        self.invoke('--rule','rule','--locus','A',ok=False)
        self.write('c','channel_id\tligand\treceptor\np\tG\tZ\n')
        self.invoke('--rule','rule',ok=False)

    def test_union_recovers_distal_endpoint_once(self):
        self.assertEqual([c['channel_id'] for c in self.invoke()['channels']], ['p'])
        union=self.invoke('--evidence','e','--mapping-mode','union','--build','GRCh37')
        self.assertEqual([c['channel_id'] for c in union['channels']], ['p','q'])
        self.assertEqual(len([r for r in union['genetic_links'] if r['channel_id']=='q']),2)
