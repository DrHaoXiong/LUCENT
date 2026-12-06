import unittest
from unittest.mock import patch

import numpy as np

from lucent import CountCalibrationConfig, SpatialData, test_hypothesis as run_test
from lucent.spatial import directed_knn, positive_ranks
from lucent.tier2 import within_contrast


class StratifiedReferenceTests(unittest.TestCase):
    def setUp(self):
        xy = np.column_stack(np.unravel_index(np.arange(36), (6, 6))).astype(float)
        s, r = directed_knn(xy)
        counts = np.random.default_rng(43).integers(0, 8, size=(36, 2))
        self.data = SpatialData(counts, ['L','R'], xy, ['M']*36, s, r,
                                anatomy=np.where(xy[:,0] < 3, 'A', 'B'),
                                coordinates_um=xy * 15)
        self.cfg = CountCalibrationConfig(inner_draws=7, outer_draws=7)

    def test_full_pool_ordered_contrasts_and_own_ligand(self):
        data = self.data
        out = run_test(data,'L','R','M','M',seed=123,threads=1,config=self.cfg,
                       tier2={'platform':'xenium','annulus_um':[36,58]})
        tier = out['tier2']
        self.assertEqual(tier['primary'], 'within')
        self.assertTrue(tier['distance']['evaluable'])
        self.assertAlmostEqual(tier['distance']['delta'],
                               tier['distance']['near_score']-tier['distance']['annular_score'])
        s,r = data.sender,data.receiver
        l = positive_ranks(data.counts[:,0])[s]
        target = positive_ranks(data.counts[:,1])
        for name, row in tier['readouts'].items():
            strata = data.anatomy
            if name == 'within_own_ligand':
                strata = np.char.add(strata, (data.counts[:,0] > 0).astype(str))
            score = np.mean((l-l.mean()) * target[r])
            if name != 'full':
                c = within_contrast(l, r, data.anatomy[s], strata)
                for g in set(strata):
                    self.assertAlmostEqual(sum(c[strata==g]), 0.)
                score = c @ target
            self.assertAlmostEqual(row['score'], score)
            self.assertEqual(sum(v['receivers'] for v in row['strata'].values()), 36)
            self.assertEqual(sum(v['incoming_edges'] for v in row['strata'].values()), len(s))

    def test_tier2_inputs_and_degenerate_geometry(self):
        self.data.coordinates_um = None
        self.data.labels[0] = 'X'
        out = run_test(self.data,'L','R','M','X',seed=1,config=self.cfg,tier2={'platform':'xenium'})
        tier = out['tier2']
        self.assertEqual(set(tier['readouts']), {'full', 'within'})
        self.assertEqual(tier['readouts']['within']['calibration']['reason'], 'RECEIVER_POOL_TOO_SMALL')
        self.assertEqual(tier['distance']['reason'], 'NO_MICROMETRE_COORDINATES')
        with self.assertRaisesRegex(ValueError, 'composition'):
            run_test(self.data,'L','R','M','X',seed=1,tier2={'platform':'visium'})
        with self.assertRaisesRegex(ValueError, 'accepts'):
            run_test(self.data,'L','R','M','X',seed=1,tier2={'platform':'xenium','reference':'uniform'})

    def test_visium_partition_uses_endpoint_excluded_depth_even_with_one_stratum(self):
        data = self.data
        background = np.arange(len(data.labels)) + 10
        data.composition = np.ones((len(background), 2))
        data.total_depth = background + data.counts.sum(axis=1)
        with patch('lucent.tier2.composition_strata', return_value=np.zeros(len(background), int)) as cluster:
            out = run_test(data,'L','R','M','M',seed=3,threads=1,config=self.cfg,tier2={'platform':'visium'})
        cluster.assert_called_once()
        np.testing.assert_array_equal(cluster.call_args.args[1], background)
        tier = out['tier2']
        self.assertEqual(tier['primary'], 'full')
        self.assertEqual(set(tier['readouts']), {'full','within'})
        self.assertAlmostEqual(tier['readouts']['within']['score'],out['calibration']['score'])
