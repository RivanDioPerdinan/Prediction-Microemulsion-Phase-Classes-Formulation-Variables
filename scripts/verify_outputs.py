"""Independent checks on saved predictions, partitions, metrics and claim audit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]


def verify(output, require_manuscript_match=True):
    tables = output / "tables"
    metadata = json.loads((output / "json/manuscript_summary.json").read_text(encoding="utf-8"))
    assert metadata["dataset_summary"]["n_rows_raw"] == 212, "Unexpected raw record count"
    assert metadata["dataset_summary"]["n_rows_after_cleaning"] == 206, "Unexpected cleaned record count"
    assert metadata["best_model_training_only_cv"]["model"] == "DecisionTree + scaling + SMOTE"
    original_folds = pd.read_csv(tables / "cv_model_fold_results_training_only.csv")
    assert len(original_folds) == 45 and original_folds.groupby("model").size().eq(5).all()
    membership = pd.read_csv(tables / "proxy_group_membership.csv").set_index("sample_index")
    training_ids = set(membership.index[membership.partition == "training"])
    holdout_ids = set(membership.index[membership.partition == "fixed_holdout"])
    assert len(training_ids) == 164 and len(holdout_ids) == 42 and not training_ids & holdout_ids
    checks = ["original data counts, nine configurations, and selected model"]
    for prefix, n_repeats, n_models in [("reviewer_training", 1, 12), ("reviewer_group", 10, 8)]:
        folds = pd.read_csv(tables / f"{prefix}_cv_fold_results.csv")
        assignments = pd.read_csv(tables / f"{prefix}_cv_assignments.csv")
        predictions = pd.read_csv(tables / f"{prefix}_cv_predictions.csv")
        assert len(folds) == n_repeats * 5 * n_models
        assert len(assignments) == 164 * n_repeats
        assert len(predictions) == 164 * n_repeats * n_models
        assert set(assignments.sample_index) == training_ids
        assert not set(predictions.sample_index) & holdout_ids, "Supplementary holdout contamination"
        assert assignments.groupby(["repeat", "sample_index"]).size().eq(1).all()
        assert predictions.groupby(["configuration", "repeat", "sample_index"]).size().eq(1).all()
        for (repeat, fold), assignment in assignments.groupby(["repeat", "fold"]):
            assert set(assignment.true_phase) == {1, 2, 3}
            if prefix == "reviewer_group":
                valid_ids = set(assignment.sample_index)
                valid_groups = set(membership.loc[list(valid_ids), "proxy_group"])
                train_groups = set(membership.loc[list(training_ids - valid_ids), "proxy_group"])
                assert not valid_groups & train_groups, "Proxy group leakage"
        expected = folds.set_index(["configuration", "repeat", "fold"])
        for key, prediction in predictions.groupby(["configuration", "repeat", "fold"]):
            true, pred = prediction.true_phase, prediction.predicted_phase
            actual = {"accuracy": accuracy_score(true, pred),
                      "f1_macro": f1_score(true, pred, labels=[1, 2, 3], average="macro", zero_division=0),
                      "balanced_accuracy": recall_score(true, pred, labels=[1, 2, 3], average="macro", zero_division=0),
                      "phase3_recall": recall_score(true, pred, labels=[3], average="macro", zero_division=0)}
            for metric, value in actual.items():
                assert np.isclose(value, expected.loc[key, metric], atol=1e-12), (key, metric)
        checks.append(f"{prefix}: complete training OOF coverage, group separation and metrics from saved predictions")
    dependence = pd.read_csv(tables / "shap_dependence_hlb_oof_values.csv")
    assert set(dependence.sample_index) == training_ids and not dependence.sample_index.duplicated().any()
    levels = pd.read_csv(tables / "shap_hlb_level_summary.csv")
    assert len(levels) == 30 and levels.groupby("phase").n.sum().eq(164).all()
    normal = pd.read_csv(tables / "training_partial_mass_normalized.csv")
    assert np.allclose(normal[["Oil Amount (g)", "Surfactant Amount (g)", "Water Phase Amount (g)"]].sum(axis=1), 1)
    checks.append("OOF SHAP coverage, HLB counts and partial mass closure")
    audit = json.loads((output / "json/revision_claim_audit.json").read_text(encoding="utf-8"))
    if require_manuscript_match:
        assert audit["all_claims_match"], f"{audit['mismatching_claims']} manuscript claims need reconciliation; inspect revision_claim_comparison.csv"
    checks.append(f"numeric manuscript audit: {audit['matching_claims']}/{audit['checked_numeric_claims']} agree")
    workbook_audit = json.loads((output / "json/source_workbook_audit.json").read_text(encoding="utf-8"))
    assert workbook_audit["matching_values"] == workbook_audit["checked_values"], "Supplied workbook figure values differ"
    checks.append(f"source workbook figures: {workbook_audit['matching_values']}/{workbook_audit['checked_values']} agree")
    coverage = pd.read_csv(tables / "reviewer_comment_coverage.csv")
    assert len(coverage) == 23 and coverage.concern.nunique() == 23, "Reviewer concern coverage incomplete"
    manifest_path = output / "json/artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected_hash in manifest["outputs"].items():
        path = output / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash, f"Artifact changed: {relative}"
    for relative, expected_hash in manifest["inputs"].items():
        path = ROOT / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash, f"Source/input changed since run: {relative}"
    checks.append("SHA-256 source/data/output manifest")
    result = {"status": "passed", "checks": checks, "manuscript_audit": audit["all_claims_match"]}
    (output / "logs/verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--allow-manuscript-differences", action="store_true")
    args = parser.parse_args()
    try:
        result = verify(args.output, not args.allow_manuscript_differences)
        print("Verified: " + "; ".join(result["checks"]))
    except (AssertionError, OSError, ValueError, KeyError) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        raise SystemExit(1)
