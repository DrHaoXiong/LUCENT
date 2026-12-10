import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from lucent import SpatialData, CountCalibrationConfig, prepare_hypothesis, test_hypothesis
from lucent.spatial import directed_knn, positive_ranks
from lucent.calibration.refit import positive_ecdf, calibrate_count_reference, _rng
from lucent.calibration.copula import CountGeometry, GRID_FRACTIONS, GRID_RANGES
from lucent.calibration.geometry import LazyGeometryModel
from lucent.calibration.backend import CPUBackend
from lucent.calibration.threaded import grouped_pair_indices
from lucent.provenance import core_mapping, nominate_channels


class CoreTests(unittest.TestCase):
    def test_count_categories_matches_sorted_inverse_and_skips_empty_bins(self):
        from lucent.calibration.threaded import count_categories
        for raw in (np.array([3, 0, 3, 0, 0], dtype=np.int32),
                    np.array([2, 2, 2], dtype=np.uint64), np.array([0, 2**63], dtype=np.uint64),
                    np.array([], dtype=int), np.array([0., 1., 0.])):
            expected = np.unique(raw, return_inverse=True, return_counts=True)
            for actual, ref in zip(count_categories(raw), expected):
                self.assertEqual(actual.dtype, ref.dtype)
                np.testing.assert_array_equal(actual, ref)

    def test_saturated_observed_count_skips_refits_and_keeps_stopping_bounds(self):
        from lucent.calibration.refit import calibrate_count_reference_multi

        raw = np.array([0, 1, 1, 0])
        values, outside = np.array([0, 1]), np.zeros(2, dtype=int)
        tied = np.array([-1., 1., 0., 0.])
        other = np.array([0., 0., 1., -1.])

        class Backend:
            calls = 0

            def fit(self, field):
                return {}

            def bootstrap(self, fit, eps):
                self.calls += 1
                column = raw if eps.shape[1] == 1 else [0, 1, 0, 1]
                return np.repeat(np.asarray(column)[:, None], eps.shape[1], axis=1)

        for decision_only in (False, True):
            cfg = CountCalibrationConfig(inner_draws=4, outer_draws=9,
                                         alphas=(.35,), decision_only=decision_only)
            backend = Backend()
            result = calibrate_count_reference(raw, tied, values, outside, backend, seed=3, config=cfg)
            self.assertEqual(backend.calls, 1)
            self.assertEqual(result['fits'], 0)
            self.assertEqual(result['inner_generated'], 0)
            done = 3 if decision_only else 9
            self.assertEqual((result['outer_done'], result['outer_hits']), (done, done))
            self.assertEqual(result['p_interval'], [(done+1)/10, 1.])
            self.assertEqual(result['p'], None if decision_only else 1.)
            mixed = calibrate_count_reference_multi(raw, [other, tied], values, outside,
                                                    Backend(), seed=3, config=cfg)
            self.assertEqual(mixed[1], result)
            self.assertEqual(mixed[0], calibrate_count_reference(
                raw, other, values, outside, Backend(), seed=3, config=cfg))

    def test_knn_preserves_query_order_at_ties(self):
        from scipy.spatial import cKDTree
        for xy in (np.zeros((16, 2)), np.indices((4, 4)).reshape(2, -1).T):
            for k in (1, 8, len(xy)-1):
                rows = cKDTree(xy).query(xy, k=k+1)[1]
                expected = np.concatenate([row[row != i][:k] for i, row in enumerate(rows)])
                sender, receiver = directed_knn(xy, k)
                np.testing.assert_array_equal(sender, np.repeat(np.arange(len(xy)), k))
                np.testing.assert_array_equal(receiver, expected)

    def test_edge_keys_preserve_direction_and_input_order(self):
        from lucent.spatial import _has_duplicate_edges
        for n in (70_000, 2**32, 2**32+1):
            sender = np.array([n-1, 1, n-1], dtype=np.uint64)
            receiver = np.array([1, n-1, 0], dtype=np.int64)
            self.assertFalse(_has_duplicate_edges(sender, receiver, n))
            self.assertTrue(_has_duplicate_edges(np.append(sender, sender[0]),
                                                 np.append(receiver, receiver[0]), n))
            np.testing.assert_array_equal(sender, [n-1, 1, n-1])
            np.testing.assert_array_equal(receiver, [1, n-1, 0])

    def test_count_validation_across_dtypes(self):
        def section(counts):
            n = len(counts)
            empty = np.array([], dtype=int)
            return SpatialData(counts.reshape(n, 1), ['L'], np.zeros((n, 2)),
                               ['pool'] * n, empty, empty)

        for valid in (np.array([], dtype=int), np.array([0, 2], dtype=np.int8),
                      np.array([2**64-1], dtype=np.uint64), np.array([0., 2.])):
            np.testing.assert_array_equal(section(valid).counts[:, 0], valid)
        for invalid in ([-1], [0.5], [np.nan], [np.inf], [True]):
            with self.assertRaisesRegex(ValueError, 'counts must'):
                section(np.array(invalid))

    def test_interval_tail_selection_preserves_broadcast_probabilities(self):
        from scipy.special import ndtr
        from lucent.calibration.copula import normal_interval
        lower = np.array([-np.inf, -30., -1., -0., 0., .2, 8., 30.])[:, None]
        upper = np.maximum(lower, np.array([-.5, 0., 1., 9., np.inf]))
        expected = np.where(lower > 0, ndtr(-lower) - ndtr(-upper),
                            ndtr(upper) - ndtr(lower))
        np.testing.assert_array_equal(normal_interval(lower, upper), expected)

    def test_repeated_quadrature_intervals_preserve_per_pair_order(self):
        from lucent.calibration.copula import rectangle
        rows = np.arange(384)
        lo = np.array([0., .2, .75, .9])
        hi = np.array([.2, .75, .9, 1.])
        a, b = rows % 4, (rows // 4) % 4
        args = (lo[a], hi[a], lo[b], hi[b], np.where(rows % 3, .5, 0.))
        # Short chunks calculate every node separately. The full array reuses
        # nodes for repeated intervals, including ties in the interval width.
        chunks = [rectangle(*(v[j:j+64] for v in args), 256) for j in range(0, len(rows), 64)]
        np.testing.assert_array_equal(rectangle(*args, 256), np.concatenate(chunks))

    def test_shared_stream_keeps_per_contrast_stops_and_ties(self):
        from lucent.calibration.refit import calibrate_count_reference_multi

        class IndependentCounts:
            def fit(self, raw):
                return {}

            def bootstrap(self, fit, draws):
                return (draws > 0).astype(int)

        raw = np.tile([0, 0, 1, 1], 6)
        contrast = raw - raw.mean()
        weak = contrast.copy()
        weak[:10] *= -1
        weak -= weak.mean()
        contrasts = [contrast, weak, -contrast, np.zeros_like(contrast)]
        values, outside = np.array([0, 1]), np.array([5, 4])
        for decision in (True, False):
            cfg = CountCalibrationConfig(inner_draws=13, outer_draws=23, inner_batch=5,
                                         decision_only=decision, alphas=(.25,))
            opts = dict(config=cfg, seed=19)
            separate = [calibrate_count_reference(raw, c, values, outside, IndependentCounts(), **opts)
                        for c in contrasts]
            shared = calibrate_count_reference_multi(raw, contrasts, values, outside, IndependentCounts(), **opts)
            self.assertEqual(shared, separate)
            self.assertEqual(shared[2]['p'], 1.)
            self.assertFalse(shared[3]['evaluable'])

    def test_pair_groups_preserve_order_and_first_orientation(self):
        distances = np.array([1, 0, 1, 0, 1])
        for categories in (8, 2**32):
            last = categories - 1
            left = np.array([last, 0, 2, last, 0], dtype=np.int64)
            right = np.array([2, last, last, 0, 2], dtype=np.int64)
            first, weights = grouped_pair_indices(distances, left, right, categories)
            np.testing.assert_array_equal(first, [1, 4, 0])
            np.testing.assert_array_equal(weights, [2, 1, 2])

    def fixture(self):
        rng=np.random.default_rng(7)
        xy=rng.uniform(size=(36,2))
        raw=rng.poisson(1.5,size=(36,2))
        labels=np.array(['A']*18+['B']*18)
        s,r=directed_knn(xy,4)
        return SpatialData(raw,np.array(['L','R']),xy,labels,s,r)

    def test_centering_and_complete_receiver(self):
        data=self.fixture()
        h=prepare_hypothesis(data,'L','R','A','B')
        self.assertEqual(len(h['raw']),18)
        self.assertEqual(h['outside'].sum(),18)
        self.assertAlmostEqual(h['contrast'].sum(),0,places=14)
        summary=h['summary']
        self.assertAlmostEqual(summary['centered_score'],summary['product_score']-summary['marginal_product'],places=14)
        y=positive_ecdf(h['raw'][:,None],h['values'],h['outside'])[:,0]
        np.testing.assert_array_equal(y,positive_ranks(data.counts[:,1])[18:])

    def test_no_positive_conditioning(self):
        data=self.fixture()
        data.counts[18:22,1]=0
        h=prepare_hypothesis(data,'L','R','A','B')
        self.assertEqual(len(h['raw']),18)
        self.assertTrue(np.all(h['raw'][:4]==0))

    def test_nonpositive_and_missing_are_distinct(self):
        data=self.fixture()
        data.counts[:,1]=0
        out=test_hypothesis(data,'L','R','A','B',seed=1,threads=1)
        self.assertFalse(out['calibration']['evaluable'])
        self.assertIsNone(out['calibration']['p'])

    def test_nonpositive_score_skips_simulation(self):
        class UnusedBackend:
            def fit(self, raw):
                raise AssertionError('nonpositive scores must not fit a reference')
        result=calibrate_count_reference(np.array([0,1,2]), np.array([1.,0.,-1.]),
                                         np.array([0,1,2]), np.zeros(3,dtype=int),
                                         UnusedBackend(),seed=1)
        self.assertTrue(result['evaluable'])
        self.assertEqual(result['p'],1.)
        self.assertEqual(result['outer_done'],0)

    def test_exact_inner_stopping_matches_full_draws(self):
        # Independent finite-budget loop: every inner draw is generated.
        data=self.fixture()
        h=prepare_hypothesis(data,'L','R','A','B')
        c=h['contrast'].copy()
        observed=positive_ecdf(h['raw'][:,None],h['values'],h['outside'])
        if float(np.einsum('i,ij->j',c,observed,optimize=False)[0]) < 0:
            c=-c
        geom=CountGeometry(h['coordinates'],LazyGeometryModel(h['coordinates'],GRID_FRACTIONS,GRID_RANGES))
        backend=CPUBackend(geom,1)
        cfg=CountCalibrationConfig(inner_draws=19,outer_draws=23,inner_batch=4)
        seed=901
        score=lambda y:np.einsum('i,ij->j',c,y,optimize=False)
        transform=lambda raw:positive_ecdf(raw,h['values'],h['outside'])
        try:
            actual=calibrate_count_reference(h['raw'],c,h['values'],h['outside'],backend,seed=seed,config=cfg)
            fit=backend.fit(h['raw'])
            draw=backend.bootstrap(fit,_rng(seed,'observed_inner').normal(size=(19,len(c))).T)
            k0=np.count_nonzero(score(transform(draw))>=score(observed)[0])
            hits=0
            for b in range(23):
                raw=backend.bootstrap(fit,_rng(seed,'outer',b).normal(size=(len(c),1)))
                y=transform(raw);t=score(y)[0]
                if np.ptp(y)<=1e-15 or t<=1e-12:
                    qualifies=k0==19
                else:
                    fitted=backend.fit(raw[:,0])
                    eps=_rng(seed,'inner',b).normal(size=(19,len(c))).T
                    count=np.count_nonzero(score(transform(backend.bootstrap(fitted,eps)))>=t)
                    qualifies=count<=k0
                hits+=int(qualifies)
            self.assertEqual(actual['outer_hits'],hits)
            self.assertEqual(actual['p'],(hits+1)/24)
            self.assertEqual(actual['outer_done'],23)
        finally:
            backend.close()

    def test_core_fallback_is_locus_level(self):
        genes=[dict(gene_id='G1',chrom='1',start=100,end=200),dict(gene_id='G2',chrom='1',start=400,end=500)]
        variants=[dict(variant_id='v1',locus_id='locusA',chrom='1',position=150,p_value=1e-9),
                  dict(variant_id='v2',locus_id='locusA',chrom='1',position=300,p_value=1e-9),
                  dict(variant_id='v3',locus_id='locusB',chrom='1',position=300,p_value=1e-9,pip=.9)]
        result=core_mapping(variants,genes,window_bp=20)
        self.assertEqual([(x['variant_id'],x['gene_id']) for x in result],[('v1','G1'),('v3','G1'),('v3','G2')])
        self.assertEqual([x['mapping_basis'] for x in result],['gene_body','nearest_gene','nearest_gene'])
        channels,ledger=nominate_channels(result,[dict(channel_id='c',ligand='G1',receptor='G2')])
        self.assertEqual(len(channels),1)
        self.assertEqual(len(ledger),3)
        self.assertEqual({x['endpoint_role'] for x in ledger},{'ligand','receptor'})

    def test_core_preserves_underflow_and_requires_source_evidence(self):
        genes=[dict(gene_id='G',chrom='1',start=100,end=200)]
        base=dict(variant_id='v',locus_id='locus',chrom='1',position=150)
        link=core_mapping([{**base,'p_value':'0.0','neglog10p':'549.014'}],genes)[0]
        self.assertIsNone(link['p_value'])
        self.assertEqual(link['p_value_raw'],'0.0')
        self.assertEqual(link['p_value_status'],'source_reported_zero')
        self.assertEqual(link['neglog10p'],'549.014')
        link=core_mapping([{**base,'p_value':'1e-500'}],genes)[0]
        self.assertIsNone(link['p_value'])
        self.assertEqual(link['p_value_raw'],'1e-500')
        self.assertEqual(link['p_value_status'],'below_float_range')
        link=core_mapping([{**base,'p_value':'4.9999999999999999e-8'}],genes)[0]
        self.assertIsNone(link['p_value'])
        self.assertEqual(link['p_value_status'],'rounded_at_threshold')
        for p,logp in [('0.0',None),('0','nan'),('0','inf'),('0','7'),
                       ('5e-8','9'),('-0.0','549'),('-1e-500','549'),('nan','9')]:
            with self.subTest(p=p,logp=logp):
                with self.assertRaises(ValueError):
                    core_mapping([{**base,'p_value':p,'neglog10p':logp}],genes)

if __name__=='__main__':
    unittest.main()
