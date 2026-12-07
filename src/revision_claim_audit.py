"""Compare generated results with a frozen, attributed manuscript snapshot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def audit_claims(output):
    reference = json.loads((ROOT / "reference/revision_claims.json").read_text(encoding="utf-8"))
    tables = output / "tables"
    rows = []

    def compare(claim, expected, actual):
        expected, actual = float(expected), float(actual)
        rows.append({"claim": claim, "manuscript_value": expected, "computed_value": actual,
                     "absolute_difference": abs(actual - expected),
                     "matches_manuscript_4dp": bool(abs(actual - expected) <= 0.000050001)})

    for number, filename in [(7, "reviewer_table7_training_cv.csv"), (8, "reviewer_table8_proxy_group_cv.csv")]:
        computed = pd.read_csv(tables / filename).set_index("configuration")
        for record in reference["tables"][str(number)]:
            config = record["configuration"]
            for metric, expected in record.items():
                if metric != "configuration":
                    compare(f"Table {number}: {config}: {metric}", expected, computed.loc[config, metric])
    metadata = json.loads((output / "json/reviewer_analysis_metadata.json").read_text(encoding="utf-8"))
    primary = pd.read_csv(tables / "cv_model_summary_training_only.csv").iloc[0]
    holdout = pd.read_csv(tables / "holdout_selected_model_summary.csv").iloc[0]
    exact = pd.read_csv(tables / "holdout_classwise_exact_intervals.csv").set_index("phase")
    priors = pd.read_csv(tables / "class_prior_sensitivity.csv").set_index("scenario")
    hlb = pd.read_csv(tables / "shap_hlb_level_summary.csv")
    actuals = {
        "original_cv_accuracy": primary.accuracy_mean, "original_cv_f1_macro": primary.f1_macro_mean,
        "holdout_accuracy": holdout.accuracy, "holdout_f1_macro": holdout.f1_macro,
        "phase3_exact_ci95_low": exact.loc[3, "recall_exact_ci95_low"],
        "phase3_exact_ci95_high": exact.loc[3, "recall_exact_ci95_high"],
        "equal_prior_expected_accuracy": priors.loc["equal_class_priors", "expected_accuracy"],
        "phase3_half_prior_expected_accuracy": priors.loc["phase3_prior_50_percent", "expected_accuracy"],
        "mi_composition_rank_spearman": metadata["composition"]["mi_rank_spearman"],
        "rank_spearman_min": metadata["ranking_agreement"]["spearman_min"],
        "rank_spearman_max": metadata["ranking_agreement"]["spearman_max"],
        "kendall_w": metadata["ranking_agreement"]["kendall_w"],
        **{key: metadata[key] for key in ["proxy_groups_cleaned", "proxy_groups_training", "proxy_groups_crossing_original_split"]},
        "training_hlb_levels": hlb.surfactant_hlb.nunique(),
        "hlb_level_count_min": hlb.n.min(), "hlb_level_count_max": hlb.n.max(),
    }
    for name, actual in actuals.items():
        compare(name, reference["other_claims"][name], actual)
    cm = pd.read_csv(tables / "holdout_selected_model_confusion_matrix_counts.csv", index_col=0).to_numpy()
    for i in range(3):
        for j in range(3):
            compare(f"holdout_confusion_matrix[{i},{j}]", reference["other_claims"]["holdout_confusion_matrix"][i][j], cm[i, j])
    frame = pd.DataFrame(rows)
    frame.to_csv(tables / "revision_claim_comparison.csv", index=False)
    mismatches = frame.loc[~frame.matches_manuscript_4dp]
    result = {"reference_source": reference["source_name"], "reference_sha256": reference["source_sha256"],
              "checked_numeric_claims": len(frame), "matching_claims": len(frame) - len(mismatches),
              "mismatching_claims": len(mismatches), "all_claims_match": len(mismatches) == 0,
              "mismatch_details": mismatches.to_dict(orient="records")}
    (output / "json/revision_claim_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    report = ["Revised manuscript numeric claim audit", "",
              f"Source: {reference['source_name']}",
              f"Matching claims: {len(frame) - len(mismatches)}/{len(frame)} at four-decimal precision.", ""]
    if len(mismatches):
        report += ["Values requiring reconciliation before submission:"]
        report += [f"{r.claim}: manuscript {r.manuscript_value:.4f}; computed {r.computed_value:.4f}" for r in mismatches.itertuples()]
        report += ["", "Do not substitute manuscript expectations for calculated results.",
                   "The supplied manuscript describes two software environments; inspect protocol/version differences."]
    else:
        report += ["All checked values agree. Use generated results and cite the actual software environment."]
    report += ["", "Experimental limitations remain: no verified batches, rater agreement, independent thermodynamic labels, or external/prospective validation.",
               "Code reproduces computational evidence; it cannot supply missing experimental records."]
    (output / "snippets/revision_claim_audit.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Manuscript numeric audit: {result['matching_claims']}/{len(frame)} match; {len(mismatches)} require reconciliation.", flush=True)
    audit_workbook_figures(output)
    return result


def audit_workbook_figures(output):
    snapshot = json.loads((ROOT / "reference/workbook_figure_claims.json").read_text(encoding="utf-8"))
    tables = output / "tables"
    cv = pd.read_csv(tables / "cv_model_summary_training_only.csv").set_index("model")
    rows = []
    for record in snapshot["figure2"]:
        for metric in ["accuracy_mean", "accuracy_std"]:
            actual = float(cv.loc[record["model"], metric])
            rows.append({"sheet": "Fig 2", "item": record["model"], "metric": metric,
                         "workbook_value": record[metric], "computed_value": actual,
                         "matches": abs(record[metric] - actual) <= 0.000050001})
    for record in snapshot["figure4"]:
        current = pd.read_csv(tables / record["file"]).set_index("feature")
        for item in record["values"]:
            actual = float(current.loc[item["feature"], "score"])
            rows.append({"sheet": "Fig 4", "item": record["file"] + ": " + item["feature"], "metric": "score",
                         "workbook_value": item["score"], "computed_value": actual,
                         "matches": abs(item["score"] - actual) <= 1e-12})
    frame = pd.DataFrame(rows)
    frame.to_csv(tables / "source_workbook_figure_comparison.csv", index=False)
    summary = {"source_name": snapshot["source_name"], "source_sha256": snapshot["source_sha256"],
               "checked_values": len(frame), "matching_values": int(frame.matches.sum()),
               "legacy_tabs": snapshot["legacy_tabs"], "notice": snapshot["legacy_notice"]}
    (output / "json/source_workbook_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Supplied workbook Fig 2/Fig 4: {summary['matching_values']}/{len(frame)} values agree.", flush=True)
    return summary


def write_manifest(output, data_path):
    paths = [ROOT / "requirements.txt", data_path, ROOT / "reference/revision_claims.json",
             ROOT / "reference/workbook_figure_claims.json",
             ROOT / "reference/reviewer_coverage.csv", ROOT / "run.ps1", ROOT / "run.bat", ROOT / "run.sh"]
    paths += sorted((ROOT / "src").glob("*.py"))
    paths += sorted(path for path in (ROOT / "scripts").iterdir() if path.suffix in {".py", ".ps1"})
    inputs = {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in paths}
    outputs = {str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
               for folder in ["tables", "figures", "json", "snippets", "manuscript", "submission"]
               for path in sorted((output / folder).rglob("*")) if path.is_file() and path.name != "artifact_manifest.json"}
    result = {"hash_algorithm": "SHA-256", "inputs": inputs, "outputs": outputs,
              "note": "Execution times vary; scientific values and partitions are compared separately."}
    (output / "json/artifact_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
