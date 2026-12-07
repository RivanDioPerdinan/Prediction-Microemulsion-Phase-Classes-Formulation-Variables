"""Focused checks for scientific failure modes introduced by the revision."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import reviewer_revision_analysis as revision
import reproducible_microemulsion_workflow as workflow


class RevisionSafetyTests(unittest.TestCase):
    def test_phase_labels_are_not_silently_truncated(self):
        data = pd.read_csv(workflow.REPO_ROOT / "data/raw_dataset.csv").rename(columns=workflow.COLUMN_RENAME_MAP)
        data["phase"] = data["phase"].astype(float)
        data.loc[0, "phase"] = 1.5
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fractional.csv"
            data.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "never rounded"):
                workflow.load_dataset(path)

    def test_infinity_cannot_enter_cross_validation(self):
        data = pd.read_csv(workflow.REPO_ROOT / "data/raw_dataset.csv").rename(columns=workflow.COLUMN_RENAME_MAP)
        data.loc[0, workflow.FEATURE_COLUMNS[0]] = np.inf
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "infinite.csv"
            data.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "infinite"):
                workflow.load_dataset(path)

    def test_smote_rejects_singleton_minority(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            revision.revision_specs()[3].build(pd.Series([1, 1, 2]))

    def test_proxy_group_leakage_is_rejected_before_fit(self):
        X = pd.DataFrame({"x": range(6)})
        y = pd.Series([1, 2, 3, 1, 2, 3])
        with self.assertRaisesRegex(ValueError, "Proxy group leakage"):
            revision.evaluate_splits(X, y, [], [(1, 1, 1, np.array([0, 1, 2]), np.array([3, 4, 5]))],
                                     "test", pd.Series([0, 1, 2, 0, 3, 4]))

    def test_partial_normalization_preserves_non_mass_variables_and_source(self):
        X = pd.DataFrame({revision.MASSES[0]: [8.0], revision.MASSES[1]: [2.0],
                          revision.MASSES[2]: [1.0], "HLB": [15.0]})
        source = X.copy(deep=True)
        normalized = revision.PartialMassNormalizer().fit_transform(X)
        pd.testing.assert_frame_equal(X, source)
        self.assertAlmostEqual(normalized[revision.MASSES].sum(axis=1).iloc[0], 1.0)
        self.assertEqual(normalized.HLB.iloc[0], 15.0)
        X[revision.MASSES] = 0.0
        with self.assertRaisesRegex(ValueError, "positive subtotals"):
            revision.PartialMassNormalizer().fit_transform(X)

    def test_exact_interval_and_prior_reweighting_from_known_confusion(self):
        y = pd.Series([1] * 22 + [2] * 14 + [3] * 6)
        pred = np.array([1] * 20 + [2] * 2 + [1] + [2] * 13 + [1] * 3 + [2] * 2 + [3])
        with tempfile.TemporaryDirectory() as folder:
            exact, priors = revision.holdout_uncertainty_and_priors(y, pred, Path(folder))
        phase3 = exact.set_index("phase").loc[3]
        self.assertEqual(phase3.true_positive, 1)
        self.assertEqual(phase3.predicted_positive, 1)
        self.assertAlmostEqual(phase3.recall_exact_ci95_low, 0.0042107445, places=8)
        self.assertAlmostEqual(phase3.recall_exact_ci95_high, 0.6412345780, places=8)
        self.assertAlmostEqual(priors.set_index("scenario").loc["phase3_prior_50_percent", "expected_accuracy"], 0.5427489177, places=8)


if __name__ == "__main__":
    unittest.main()
