import unittest
from unittest.mock import patch

import numpy as np

from lucent import CountCalibrationConfig, SpatialData, test_hypothesis as run_test
from lucent.spatial import directed_knn, positive_ranks
from lucent.tier2 import own_ligand_levels, within_contrast


class StratifiedReferenceTests(unittest.TestCase):
    def test_negative_single_query_skips_geometry(self):
        self.data.counts[:, 0] = np.arange(36) + 1
        self.data.counts[:, 1] = 36 - np.arange(36)
        with patch('lucent.spatial.CountGeometry', side_effect=AssertionError('unused geometry')):
            out = run_test(self.data, 'L', 'R', 'M', 'M', seed=1, config=self.cfg)
        self.assertLess(out['calibration']['score'], 0)
        self.assertEqual(out['calibration']['p'], 1)

    def test_shared_fields_reproduce_independent_readouts(self):
        from lucent.calibration import calibrate_count_reference
        self.data.counts[:, 0] = self.data.counts[:, 1] = np.arange(36) + 1
        options = dict(seed=5, config=self.cfg, threads=1, tier2={'platform': 'xenium'})
        args = (self.data, 'L', 'R', 'M', 'M')
        def independent(raw, contrasts, values, outside, reference, **kwargs):
            return [calibrate_count_reference(raw, c, values, outside, reference, **kwargs) for c in contrasts]
        for config in (self.cfg, CountCalibrationConfig(inner_draws=13, outer_draws=11,
                       inner_batch=3, decision_only=True, alphas=(0.25,))):
            options['config'] = config
            with patch('lucent.tier2.calibrate_count_reference_multi', independent):
                separate = run_test(*args, **options)
            self.assertEqual(run_test(*args, **options), separate)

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
                raw = data.counts[:, 0]
                median = np.median(raw[raw > 0])
                levels = np.where(raw == 0, 'zero', np.where(raw <= median, 'low', 'high'))
                strata = np.char.add(np.char.add(strata, '|own='), levels)
                self.assertEqual(row['positive_median_cutoff'], median)
                self.assertEqual(row['grouping'], 'graded')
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
        self.assertEqual(set(tier['readouts']), {'full','within','within_own_ligand'})
        self.assertAlmostEqual(tier['readouts']['within']['score'],out['calibration']['score'])

    def test_own_ligand_levels_use_the_full_pool_and_keep_ties_together(self):
        for raw, expected, cutoff in [
            ([1, 2, 2, 3, 7], ['low', 'low', 'low', 'high', 'high'], 2),
            ([0, 1, 2, 3, 4], ['zero', 'low', 'low', 'high', 'high'], 2.5),
            ([0, 0, 1, 2], ['zero', 'zero', 'detected', 'detected'], None),
            ([0, 1, 1, 1, 4], ['zero', 'detected', 'detected', 'detected', 'detected'], None),
            ([3, 3, 3, 3], ['detected'] * 4, None),
            ([0, 0], ['zero', 'zero'], None),
            ([], [], None),
        ]:
            levels, actual = own_ligand_levels(np.array(raw))
            np.testing.assert_array_equal(levels, expected)
            self.assertEqual(actual, cutoff)
