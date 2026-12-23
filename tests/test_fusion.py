"""Run with python -m unittest discover -s tests -p test_fusion.py."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from deepsurv_mlp.fusion.inputs import CLINICAL, MRI, load_fold


class FusionInputsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cohort_path = Path(tmp.name) / "cohort.csv"
        self.manifest_path = Path(tmp.name) / "folds.csv"
        rng = np.random.default_rng(123)
        ids = [f"{i:03d}" for i in range(10)]
        columns = CLINICAL + MRI
        self.cohort = pd.DataFrame(rng.normal(size=(len(ids), len(columns))), columns=columns)
        self.cohort["RID"] = ids
        self.cohort["time"] = np.arange(1, 11)
        self.cohort["event"] = np.arange(10) % 2
        self.cohort.loc[0, "MMSE"] = np.nan
        self.cohort.loc[7, "FAQ"] = np.nan
        self.manifest = self.cohort[["RID", "event"]].copy()
        self.manifest["fold"] = 1
        self.manifest["role"] = ["train"] * 6 + ["validation"] * 2 + ["test"] * 2

    def load(self, **kwargs):
        # Deliberately give the two files different row orders.
        self.cohort.iloc[::-1].to_csv(self.cohort_path, index=False)
        self.manifest.to_csv(self.manifest_path, index=False)
        return load_fold(cohort_path=self.cohort_path, manifest_path=self.manifest_path, **kwargs)

    def test_alignment_and_dimensions(self):
        data = self.load()
        self.assertIsNone(data.test)
        self.assertEqual(data.train.clinical.shape, (6, 9))
        self.assertEqual(data.train.mri.shape, (6, 5))
        self.assertTrue(np.isfinite(data.train.clinical).all())
        np.testing.assert_array_equal(data.validation.rid, ["006", "007"])
        np.testing.assert_array_equal(data.validation.time, [7, 8])
        np.testing.assert_array_equal(data.validation.event, [0, 1])
        np.testing.assert_array_equal(data.validation.clinical[:, -1], [0, 1])
        data = self.load(include_test=True, n_components=2)
        self.assertEqual(data.test.mri.shape, (2, 2))
        np.testing.assert_array_equal(data.test.rid, ["008", "009"])

    def test_held_out_features_do_not_affect_training(self):
        before = self.load(include_test=True)
        self.cohort.loc[6:, CLINICAL + MRI] = 10000.0
        after = self.load(include_test=True)
        np.testing.assert_allclose(before.train.clinical, after.train.clinical)
        np.testing.assert_allclose(before.train.mri, after.train.mri)

    def test_rejects_duplicate_rid_across_roles(self):
        self.manifest.loc[6, "RID"] = "000"
        with self.assertRaisesRegex(ValueError, "unique"):
            self.load()

    def test_rejects_mismatched_cohort(self):
        self.manifest.loc[0, "RID"] = "999"
        with self.assertRaisesRegex(ValueError, "RID sets"):
            self.load()

    def test_rejects_mismatched_labels(self):
        self.manifest.loc[0, "event"] = 1
        with self.assertRaisesRegex(ValueError, "event labels"):
            self.load()

    def test_held_out_test_split_is_opt_in(self):
        self.cohort.loc[9, MRI[0]] = np.nan
        self.assertIsNone(self.load().test)
        with self.assertRaisesRegex(ValueError, "MRI"):
            self.load(include_test=True)


if __name__ == "__main__":
    unittest.main()
