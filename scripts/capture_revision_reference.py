"""Capture numeric claims from the supplied revision without modifying it.

Run only when the reference revision itself changes. This snapshot is used for
comparison, never as model predictions or training targets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
ROOT = Path(__file__).resolve().parents[1]


def capture(path):
    with zipfile.ZipFile(path) as archive:
        document = ET.fromstring(archive.read("word/document.xml"))
    tables = document.findall(".//w:tbl", NS)
    result = {"source_name": path.name, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "numeric_precision": 4, "tables": {}}
    for table_number, table in [(7, tables[11]), (8, tables[12])]:
        metrics = ["accuracy", "f1_macro", "balanced_accuracy", "phase3_recall"] if table_number == 7 else ["f1_macro", "balanced_accuracy", "phase3_recall"]
        rows = []
        for row in table.findall("w:tr", NS)[1:]:
            cells = ["".join(cell.itertext()).strip() for cell in row.findall("w:tc", NS)]
            record = {"configuration": cells[0]}
            for metric, text in zip(metrics, cells[1:]):
                values = re.findall(r"\d+\.\d+", text)
                if len(values) != 2:
                    raise ValueError(f"Expected mean and SD: {cells[0]} {text}")
                record[metric + "_mean"], record[metric + "_std"] = map(float, values)
            rows.append(record)
        result["tables"][str(table_number)] = rows
    # Other explicit claims in the supplied response and revised manuscript.
    result["other_claims"] = {
        "original_cv_accuracy": 0.9085, "original_cv_f1_macro": 0.8853,
        "holdout_accuracy": 0.8095, "holdout_f1_macro": 0.6647,
        "holdout_confusion_matrix": [[20, 2, 0], [1, 13, 0], [3, 2, 1]],
        "phase3_exact_ci95_low": 0.0042, "phase3_exact_ci95_high": 0.6412,
        "equal_prior_expected_accuracy": 0.6681, "phase3_half_prior_expected_accuracy": 0.5427,
        "mi_composition_rank_spearman": 0.8214, "rank_spearman_min": 0.3929,
        "rank_spearman_max": 1.0, "kendall_w": 0.7202,
        "proxy_groups_cleaned": 94, "proxy_groups_training": 81,
        "proxy_groups_crossing_original_split": 16,
        "training_hlb_levels": 10, "hlb_level_count_min": 4, "hlb_level_count_max": 80,
    }
    result["source_protocol"] = {
        "original": "scikit-learn 1.4.2; imbalanced-learn 0.13.0",
        "supplementary_as_described": "scikit-learn 1.8.0; seeded nearest-neighbor custom interpolation",
        "proxy_group_seeds": list(range(1, 11)),
        "notice": "Expected claims are audit inputs only. Failures require disclosure, never adjusting predictions to match."}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuscript", type=Path, default=ROOT.parent / "JADS_1703_Revised_Manuscript_Highlighted.docx")
    parser.add_argument("--output", type=Path, default=ROOT / "reference/revision_claims.json")
    args = parser.parse_args()
    result = capture(args.manuscript)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Captured Tables 7-8 and supporting claims from {args.manuscript.name}")
