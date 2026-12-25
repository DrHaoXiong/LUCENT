import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lucent.prepare import prepare_h5ad_section
from lucent.spatial import SpatialData, prepare_hypothesis


@unittest.skipUnless(importlib.util.find_spec('anndata'), 'optional anndata not installed')
class H5adPreparationTests(unittest.TestCase):
    def test_whole_section_and_saved_graph_are_retained(self):
        import anndata as ad
        import pandas as pd
        from scipy.sparse import csr_matrix
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            counts=np.array([[0,1,7],[1,0,8],[2,2,9],[3,1,10]],dtype=np.int32)
            a=ad.AnnData(csr_matrix(counts),
                obs=pd.DataFrame({'type':['a','a','b','b']},index=['c1','c2','c3','c4']),
                var=pd.DataFrame(index=['L','R','unused']),
                obsm={'spatial':np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])})
            a.layers['raw_counts']=csr_matrix(counts*2)
            a.obs['anatomy'] = ['core','core','outer','outer']
            a.obs['depth'] = counts.sum(axis=1)
            a.obsm['abundance'] = np.array([[1,0],[2,1],[0,1],[1,1]])
            a.write_h5ad(root/'section.h5ad')
            sender=np.array([0,1,2,3]); receiver=np.array([2,3,0,1])
            np.savez(root/'graph.npz',unit_ids=np.array(['c1','c2','c3','c4']),
                     sender_index=sender,receiver_index=receiver)
            prepare_h5ad_section(root/'section.h5ad',['R','L'],root/'graph.npz',
                                 root/'out.npz',label_key='type', anatomy_key='anatomy',
                                 depth_key='depth', coordinates_um_key='spatial', composition_key='abundance')
            data=SpatialData.load(root/'out.npz')
            np.testing.assert_array_equal(data.counts,counts[:,[1,0]])
            np.testing.assert_array_equal(data.sender,sender)
            np.testing.assert_array_equal(data.receiver,receiver)
            np.testing.assert_array_equal(data.anatomy, a.obs['anatomy'])
            np.testing.assert_array_equal(data.total_depth, counts.sum(axis=1))
            np.testing.assert_array_equal(data.composition, a.obsm['abundance'])
            np.testing.assert_array_equal(data.coordinates_um, a.obsm['spatial'])
            with np.load(root/'out.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['unit_ids'],a.obs_names.to_numpy())
            h=prepare_hypothesis(data,'L','R','a','b')
            self.assertEqual(h['summary']['n_section'],4)
            self.assertEqual(h['summary']['n_receiver'],2)
            prepare_h5ad_section(root/'section.h5ad',['R','L'],root/'graph.npz',
                                 root/'layer.npz',label_key='type',layer='raw_counts')
            np.testing.assert_array_equal(SpatialData.load(root/'layer.npz').counts,counts[:,[1,0]]*2)
            np.savez(root/'bad_graph.npz',unit_ids=np.array(['c2','c1','c3','c4']),
                     sender=sender,receiver=receiver)
            with self.assertRaisesRegex(ValueError,'observation order'):
                prepare_h5ad_section(root/'section.h5ad',['L'],root/'bad_graph.npz',
                                     root/'bad.npz',label_key='type')
            with self.assertRaisesRegex(ValueError,'absent from H5AD'):
                prepare_h5ad_section(root/'section.h5ad',['missing'],root/'graph.npz',
                                     root/'missing.npz',label_key='type')
            with self.assertRaisesRegex(ValueError,'already exists'):
                prepare_h5ad_section(root/'section.h5ad',['L'],root/'graph.npz',
                                     root/'out.npz',label_key='type')

    def test_selected_section_raw_depth_knn_and_missing(self):
        import anndata as ad
        import pandas as pd
        from scipy.sparse import csr_matrix
        from lucent.cli import main
        from lucent.spatial import directed_knn
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = np.arange(60).reshape(20, 3)
            xy = np.column_stack((np.arange(20), np.zeros(20)))
            obs = pd.DataFrame({'type': ['A']*20, 'sec': ['a','b']*10},
                               index=[str(i) for i in range(20)])
            a = ad.AnnData(csr_matrix(x), obs=obs, var=pd.DataFrame(index=['L','R','extra']),
                           obsm={'spatial': xy, 'mix': np.ones((20, 2))})
            a.raw = a
            a = a[:, ['R']].copy()
            a.layers['counts'] = 2*x[:, 1:2]
            a.write_h5ad(root/'all.h5ad')
            (root/'genes.txt').write_text('R\nmissing\nL\n')
            cli = ['prepare-spatial', '--h5ad', str(root/'all.h5ad'), '--genes-file',
                   str(root/'genes.txt'), '--raw', '--section-key', 'sec', '--section-id', 'b',
                   '--label-key', 'type', '--composition-key', 'mix', '--k', '8',
                   '--allow-missing-genes', '--output', str(root/'b.npz')]
            self.assertEqual(main(cli), 0)
            data = SpatialData.load(root/'b.npz')
            np.testing.assert_array_equal(data.counts, x[1::2][:, [1, 0]])
            np.testing.assert_array_equal(data.total_depth, x[1::2].sum(axis=1))
            np.testing.assert_array_equal(data.coordinates, xy[1::2])
            np.testing.assert_array_equal((data.sender,data.receiver), directed_knn(xy[1::2],8))
            self.assertEqual(data.composition.shape, (10, 2))
            with np.load(root/'b.npz') as z:
                self.assertEqual(z['missing_genes'].tolist(), ['missing'])
                self.assertEqual(str(z['depth_source']), 'raw.X')
                self.assertEqual(z['unit_ids'].tolist(), obs.index[1::2].tolist())
            prepare_h5ad_section(root/'all.h5ad', ['L'], None, root/'all.npz', k=2,
                                 label_key='type', layer='counts', allow_missing_genes=True)
            empty = SpatialData.load(root/'all.npz')
            self.assertEqual(empty.counts.shape, (20, 0))
            np.testing.assert_array_equal(empty.total_depth, 2*x[:, 1])
            with self.assertRaisesRegex(ValueError, 'together'):
                prepare_h5ad_section(root/'all.h5ad', ['R'], None, root/'bad.npz', k=2,
                                     label_key='type', section_id='b')
