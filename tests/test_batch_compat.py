"""Cross-platform grouped calibration, with the native backend as a Linux oracle."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lucent.calibration.optimized import calibrate_batch, adjust_family
from lucent.calibration.optimized import compat
from lucent.cli import main, read_table


class BatchCompatibility(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "section.npz"
        x = np.tile(np.arange(6), 12)
        rows = np.arange(len(x))
        np.savez(self.data, counts=np.column_stack((x, x//2, x, x//2, 5-x)),
                 genes=["L", "L2", "R", "R2", "neg"], labels=np.where(rows < 36, "Z", "A"),
                 coordinates=np.column_stack((x, rows//6)),
                 sender=rows, receiver=(rows//36)*36 + (rows+6)%36)
        self.groups = {("R","Z"): {12: ("L","Z"), 4: ("L2","Z")},
                       ("R","A"): {3: ("L","A")}, ("R2","Z"): {9: ("L","Z")}}
        self.budgets = dict(shallow=(11, 13), deep=(15, 17), target=3, cutoff=1., block_size=2)

    def run_batch(self, backend, sampler="eigen", workers=1, **changes):
        return calibrate_batch(self.data, "section", self.groups, workers=workers,
                               sampler=sampler, backend=backend, **(self.budgets | changes))

    def test_reference_workers_order_and_stopping(self):
        for sampler in ("eigen", "cpu-cholesky"):
            with self.subTest(sampler=sampler), patch.object(compat, "check_native",
                                                            side_effect=AssertionError):
                rows = self.run_batch("reference", sampler)
                self.assertEqual([r["id"] for r in rows], [12, 4, 3, 9])
                self.assertEqual(rows, self.run_batch("reference", sampler, workers=2))
                unpromoted = self.run_batch("reference", sampler, cutoff=0.)
                self.assertEqual([r["shallow"] for r in rows], [r["shallow"] for r in unpromoted])
                self.assertTrue(all(r["deep"] is None and r["family_input"] == 1.
                                    for r in unpromoted))

    def test_same_grouped_rows_and_adjustment_as_native(self):
        try:
            compat.check_native()
        except compat.NativeUnavailable as exc:
            self.skipTest(str(exc))
        for sampler in ("eigen", "cpu-cholesky"):
            with self.subTest(sampler=sampler):
                ref = self.run_batch("reference", sampler)
                native = self.run_batch("native", sampler)
                self.assertEqual(native, ref)
                ids = [r["id"] for r in ref]
                a, b = (adjust_family(ids + ["absent"], ids, rows) for rows in (native, ref))
                for key in ("p", "BH", "BY"):
                    np.testing.assert_array_equal(a[key], b[key])

    def test_platform_fallback_and_required_native(self):
        expected = self.run_batch("reference")
        for system in ("Darwin", "Windows"):
            with patch.object(compat.platform, "system", return_value=system):
                with self.assertWarnsRegex(RuntimeWarning, "reference"):
                    self.assertEqual(self.run_batch("auto"), expected)
                for sampler in ("eigen", "cpu-cholesky", "nngp64", "cuda-cholesky"):
                    with self.assertRaisesRegex(compat.NativeUnavailable, "Linux"):
                        self.run_batch("native", sampler)
                for sampler in ("nngp64", "cuda-cholesky"):
                    with self.assertRaisesRegex(compat.NativeUnavailable, "Linux"):
                        self.run_batch("auto", sampler)
                    with self.assertRaisesRegex(ValueError, "requires the native"):
                        self.run_batch("reference", sampler)

    def test_incompatible_scipy_and_missing_libraries(self):
        from scipy.special import cython_special
        with patch.object(compat.platform, "system", return_value="Linux"), \
             patch.object(compat.platform, "machine", return_value="x86_64"), \
             patch.object(Path, "read_text", return_value="flags avx2"):
            with patch.object(Path, "read_text", return_value="flags sse2"):
                with self.assertRaisesRegex(compat.NativeUnavailable, "AVX2"):
                    compat.check_native()
            with patch.object(compat.shutil, "which", return_value=None):
                with self.assertRaisesRegex(compat.NativeUnavailable, "compiler"):
                    compat.check_native()
            with patch.object(compat.shutil, "which", return_value="cc"):
                with patch.object(compat.ct, "CDLL", return_value=object()):
                    with self.assertRaisesRegex(compat.NativeUnavailable, "libmvec"):
                        compat.check_native()
        wrong_signature = getattr(cython_special, "__pyx_capi__", {}).get("owens_t")
        with patch.object(cython_special, "__pyx_capi__", {}, create=True) as api:
            with self.assertRaisesRegex(compat.NativeUnavailable, "SciPy"):
                compat.special_pointers()
            # A valid capsule with a different signature must be refused before invocation.
            api["__pyx_fuse_1ndtr"] = wrong_signature
            with self.assertRaisesRegex(compat.NativeUnavailable, "SciPy"):
                compat.special_pointers()

    def test_numerical_mismatch_prevents_binding(self):
        with patch.object(compat.special, "ndtr", return_value=-1.0):
            with self.assertRaisesRegex(compat.NativeUnavailable, "SciPy"):
                compat.special_pointers()

    def test_cli_prepared_family_auto_fallback(self):
        ledger = self.root / "ledger.json"
        ledger.write_text(json.dumps(dict(channels=[
            dict(channel_id=gene, ligand=gene, receptor="R") for gene in ["L","neg","absent"]])))
        settings = self.root / "settings.json"
        settings.write_text(json.dumps({k:v for k,v in self.budgets.items() if k != "block_size"}))
        out = self.root / "rows.json"
        adjusted = self.root / "adj.tsv"
        self.assertEqual(main(["prepare-batch","--input",str(self.data),"--section","section",
                               "--provenance",str(ledger),"--settings",str(settings),
                               "--output",str(self.root)]), 0)
        with patch.object(compat, "check_native", side_effect=compat.NativeUnavailable("SciPy")):
            with self.assertWarnsRegex(RuntimeWarning, "SciPy"):
                self.assertEqual(main(["batch","--input",str(self.data),
                                       "--config",str(self.root/"batch.json"),"--output",str(out)]), 0)
        obj = json.loads(out.read_text())
        self.assertEqual((obj["backend"], obj["sampler"]), ("reference", "eigen"))
        self.assertEqual(main(["adjust","--family",str(self.root/"family.tsv"),
                               "--results",str(out),"--stage","deep","--output",str(adjusted)]), 0)
        table = read_table(adjusted)
        self.assertEqual(len(table), 12)
        self.assertEqual(len(obj["rows"]), 2)
        self.assertTrue(all(float(r["correction_p"]) == 1 for r in table if r["reason"] != "POSITIVE"))
