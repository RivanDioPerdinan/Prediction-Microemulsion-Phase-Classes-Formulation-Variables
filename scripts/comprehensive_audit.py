"""Cross-artifact checks beyond the original numerical manuscript snapshot."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def normalized(text):
    return " ".join(str(text).split())


def audit(output, baseline=None, source_dir=None):
    dest = output / "audit"
    dest.mkdir(parents=True, exist_ok=True)
    checks, inventory = [], []
    tables = output / "tables"
    def check(category, item, passed, detail=""):
        checks.append({"category": category, "item": str(item), "passed": bool(passed), "detail": str(detail)})
    def close(a, b):
        return bool(np.allclose(a, b, atol=1e-12, rtol=1e-10, equal_nan=True))
    def read(name):
        return pd.read_csv(tables / name)

    # Every data artifact is read, not merely counted or checked for existence.
    for folder in [tables, output / "manuscript/tables"]:
        for path in sorted(folder.glob("*.csv")):
            frame = pd.read_csv(path)
            numeric = frame.select_dtypes(include=np.number)
            finite = not np.isinf(numeric.to_numpy(dtype=float)).any()
            ok = len(frame) > 0 and len(frame.columns) > 0 and finite
            check("table_integrity", path.relative_to(output), ok, f"{len(frame)} rows, {len(frame.columns)} columns; no infinite numeric values")
            inventory.append({"path": str(path.relative_to(output)), "type": "CSV", "rows": len(frame), "columns": len(frame.columns),
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "status": "parsed"})
    for folder in [output / "figures", output / "manuscript/figures"]:
        for path in sorted(folder.glob("*.png")):
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                dpi = image.info.get("dpi", (0, 0))
                sample = np.asarray(image.convert("RGB").resize((200, 200)))
                ok = width >= 1000 and height >= 1000 and min(dpi) >= 599 and sample.std() > 5
            check("figure_integrity", path.relative_to(output), ok, f"{width}x{height}; DPI {dpi}; nonblank pixels")
            inventory.append({"path": str(path.relative_to(output)), "type": "PNG", "rows": height, "columns": width,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "status": "decoded; visual review separate"})
    for path in sorted((output / "json").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        check("json_integrity", path.name, isinstance(payload, (dict, list)))
        inventory.append({"path": str(path.relative_to(output)), "type": "JSON", "rows": len(payload), "columns": "",
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "status": "parsed"})
    for path in [output / "data_dictionary.csv", output / "protocol_summary.txt", *sorted((output / "snippets").glob("*.txt"))]:
        text = path.read_text(encoding="utf-8")
        check("text_integrity", path.relative_to(output), bool(text.strip()) and "Traceback (most recent call last)" not in text)
        inventory.append({"path": str(path.relative_to(output)), "type": path.suffix.upper(), "rows": len(text.splitlines()), "columns": "",
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "status": "read"})

    # Primary model metrics independently reconstructed from saved OOF predictions.
    primary_pred = read("cv_model_oof_predictions_training_only.csv")
    primary_folds = read("cv_model_fold_results_training_only.csv").set_index(["model", "fold"])
    check("primary_oof", "coverage", len(primary_pred) == 9 * 164 and primary_pred.groupby(["model", "sample_index"]).size().eq(1).all())
    for key, part in primary_pred.groupby(["model", "fold"]):
        actual = {"accuracy": accuracy_score(part.true_phase, part.predicted_phase),
                  "precision_macro": precision_score(part.true_phase, part.predicted_phase, labels=[1,2,3], average="macro", zero_division=0),
                  "recall_macro": recall_score(part.true_phase, part.predicted_phase, labels=[1,2,3], average="macro", zero_division=0),
                  "f1_macro": f1_score(part.true_phase, part.predicted_phase, labels=[1,2,3], average="macro", zero_division=0)}
        check("primary_oof", key, all(close(value, primary_folds.loc[key, metric]) for metric, value in actual.items()))
    for summary_name, fold_name, keys in [
        ("cv_model_summary_training_only.csv", "cv_model_fold_results_training_only.csv", ["model"]),
        ("feature_subset_model_comparison_training_only.csv", "feature_subset_model_fold_results_training_only.csv", ["feature_method", "model"])]:
        summary, folds = read(summary_name), read(fold_name)
        for key, part in folds.groupby(keys):
            if not isinstance(key, tuple):
                key = (key,)
            selected = summary.copy()
            for column, value in zip(keys, key):
                selected = selected[selected[column].eq(value)]
            matches = len(selected) == 1 and len(part) == 5
            if matches:
                row = selected.iloc[0]
                for metric in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
                    matches &= close(part[metric].mean(), row[metric + "_mean"]) and close(part[metric].std(ddof=1), row[metric + "_std"])
            check("fold_summary_reconciliation", f"{summary_name}: {key}", matches)
    # Every original holdout matrix must reproduce the corresponding summary.
    holdout = read("holdout_all_model_summary.csv")
    def filename(name):
        return re.sub(r"[^a-z0-9]+", "_", name.lower().replace("+", "plus")).strip("_")
    for row in holdout.itertuples():
        cm = pd.read_csv(tables / f"holdout_confusion_matrix_{filename(row.model)}.csv", index_col=0).to_numpy()
        tp, true_count, predicted_count = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
        precision = np.divide(tp, predicted_count, out=np.zeros(3), where=predicted_count != 0)
        recall = tp / true_count
        f1 = np.divide(2*tp, true_count + predicted_count, out=np.zeros(3), where=(true_count+predicted_count) != 0)
        ok = cm.shape == (3,3) and cm.sum() == 42 and np.array_equal(true_count, [22,14,6])
        ok &= close([tp.sum()/42, precision.mean(), recall.mean(), f1.mean()], [row.accuracy, row.precision_macro, row.recall_macro, row.f1_macro])
        check("holdout_confusion_reconciliation", row.model, ok)
    report = read("holdout_selected_model_classwise_report.csv")
    check("classwise_support", "accuracy is not a class with fractional support", "accuracy" not in set(report.label.astype(str)) and report.support.eq(report.support.astype(int)).all())
    split_raw = read("train_test_split_sensitivity_50seeds_raw.csv")
    split_summary = read("train_test_split_sensitivity_50seeds_summary.csv").set_index("model")
    for model, part in split_raw.groupby("model"):
        ok = len(part) == 50 and set(part.seed) == set(range(1, 51))
        for metric in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "phase1_recall", "phase2_recall", "phase3_recall"]:
            for statistic in ["mean", "std", "min", "max"]:
                value = getattr(part[metric], statistic)()
                ok &= close(value, split_summary.loc[model, metric + "_" + statistic])
        check("split_sensitivity_reconciliation", model, ok)
    smote = read("smote_fold_distributions.csv")
    check("smote", "five training folds balanced, correct synthetic counts", len(smote) == 5 and
          smote[["after_phase_1","after_phase_2","after_phase_3"]].eq(smote.after_phase_1, axis=0).all().all() and
          np.array_equal(smote.synthetic_samples_added, smote[["after_phase_1","after_phase_2","after_phase_3"]].sum(axis=1)-smote[["before_phase_1","before_phase_2","before_phase_3"]].sum(axis=1)))
    ranges = read("smote_feature_range_summary.csv")
    check("smote", "reported marginal range audit", ranges.out_of_original_fold_range_count.eq(0).all() and ranges.within_original_fold_min_max.all())
    leaves = read("selected_decision_tree_terminal_nodes.csv")
    check("tree_structure", "18 leaves and resampled training support", len(leaves) == 18 and close(leaves.weighted_n_node_samples.sum(),255) and close(leaves[["class1_count","class2_count","class3_count"]].sum(axis=1),leaves.weighted_n_node_samples))
    if baseline is not None:
        for path in sorted((baseline / "tables").glob("*.csv")):
            current = tables / path.name
            before, after = pd.read_csv(path), pd.read_csv(current)
            if "label" in before and "label" in after:
                before = before[before.label.astype(str) != "accuracy"].reset_index(drop=True)
            shared = [c for c in before.select_dtypes(include=np.number).columns if c in after and "time" not in c.lower()]
            comparable = len(before) == len(after)
            check("clean_rerun_reproduction", path.name, comparable and close(before[shared].to_numpy(),after[shared].to_numpy()),
                  "Shared scientific numeric columns compared; execution times excluded; invalid legacy accuracy-class row intentionally removed.")

    # Saved Word content and actual referenced image bytes are cross-checked.
    document_paths = sorted((output / "submission").glob("*.docx"))
    response_paragraphs = []
    for path in document_paths:
        with zipfile.ZipFile(path) as archive:
            root = ET.fromstring(archive.read("word/document.xml"))
            body = root.find("w:body", NS)
            paragraphs = ["".join(t.text or "" for t in p.findall(".//w:t",NS)) for p in body.findall("w:p",NS)]
            full = "\n".join(paragraphs)
            if "Response_to_Reviewers" in path.name:
                response_paragraphs = paragraphs
                continue
            for number in range(1, 9):
                caption_index = next(i for i,node in enumerate(body) if node.tag == "{"+NS['w']+"}p" and re.match(rf"Table\s+{number}\.", "".join(t.text or "" for t in node.findall(".//w:t",NS))))
                table = next(n for n in list(body)[caption_index+1:] if n.tag == "{"+NS['w']+"}tbl")
                actual = [[normalized("".join(t.text or "" for t in cell.findall(".//w:t",NS))) for cell in row.findall("w:tc",NS)] for row in table.findall("w:tr",NS)]
                with (output / f"manuscript/tables/table_{number}.csv").open(encoding="utf-8",newline="") as stream:
                    expected = [[normalized(c) for c in row] for row in csv.reader(stream)]
                check("word_table", f"{path.name}: Table {number}", actual == expected, f"Every header and cell compared; {len(expected)-1} data rows")
            rels = ET.fromstring(archive.read("word/_rels/document.xml.rels"))
            rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
            figure_files = sorted((output / "manuscript/figures").glob("*.png"))
            for number, figure in enumerate(figure_files,1):
                index = next(i for i,node in enumerate(body) if node.tag == "{"+NS['w']+"}p" and re.match(rf"Figure\s+{number}\.", "".join(t.text or "" for t in node.findall(".//w:t",NS))))
                blips = body[index-1].findall(".//a:blip", NS)
                media = ["word/"+rel_map[b.attrib["{"+NS['r']+"}embed"]] for b in blips]
                check("word_figure", f"{path.name}: Figure {number}", len(media)==1 and hashlib.sha256(archive.read(media[0])).digest()==hashlib.sha256(figure.read_bytes()).digest())
            abstract = next(p for p in paragraphs if p.startswith("This study investigated whether"))
            check("abstract", path.name, 250 <= len(abstract.split()) <= 300 and not re.search(r"\b(?:SMOTE|SHAP|HLB|CV|SVM|F1)\b",abstract), f"{len(abstract.split())} whitespace-delimited words")
            check("software_consistency", path.name, "custom interpolator" not in full and "not the original imbalanced-learn implementation" not in full and "NumPy 2.3.5" not in full and "SciPy 1.13.0" in full)
            check("section_numbering", path.name, all(any(p.startswith(f"3.{i}. ") for p in paragraphs) for i in range(1,8)), "Method subsections explicitly numbered 3.1-3.7 to match response locators")
            for phrase in ["not mapped to classical Winsor", "observer agreement", "co-surfactant mass is unavailable", "measurement timing is unknown", "not confirmation of batch independence", "No extrapolation"]:
                check("chemical_limits", f"{path.name}: {phrase}", phrase in full)
    concerns = {}
    for i, text in enumerate(response_paragraphs):
        if re.match(r"(?:Editor|Reviewer#\d), Concern#\d:",text):
            concerns[text.split(":")[0]] = response_paragraphs[i+1]
    check("response_coverage", "editor plus all 22 reviewer points", len(concerns)==23)
    expected_numbers = {
        "Reviewer#1, Concern#2": [0.0042,0.6412,0.6681,0.5427], "Reviewer#1, Concern#3": [0.8853,0.6647,0.8988,0.8467,0.8067],
        "Reviewer#1, Concern#4": [0.8428,0.8606,0.8853], "Reviewer#1, Concern#5": [0.8214],
        "Reviewer#2, Concern#3": [0.8813,0.9124,0.7860,0.8271], "Reviewer#2, Concern#5": [0.8853,0.7995,0.8741,0.8083,0.8067,0.7667,0.7848],
        "Reviewer#2, Concern#6": [0.8988], "Reviewer#2, Concern#7": [0.3929,1.0,0.7202],
        "Reviewer#3, Concern#1": [0.0042,0.6412,1.0], "Reviewer#3, Concern#3": [0.7667,0.1576],
        "Reviewer#3, Concern#5": [0.2276,0.7329,0.8500], "Reviewer#3, Concern#6": [0.8214,0.8794]}
    for concern, numbers in expected_numbers.items():
        text = concerns.get(concern, "")
        check("response_numbers", concern, all(f"{value:.4f}" in text for value in numbers))
    for concern in ["Reviewer#1, Concern#1", "Reviewer#2, Concern#2", "Reviewer#3, Concern#2", "Reviewer#3, Concern#3", "Reviewer#3, Concern#5", "Reviewer#3, Concern#7"]:
        check("response_information_limits", concern, bool(re.search(r"unavailable|not document|cannot|incomplete",concerns.get(concern,""),re.I)))
    if source_dir is not None and list(source_dir.glob("*.pdf")):
        from pypdf import PdfReader
        source_pdf = next(source_dir.glob("*.pdf"))
        text = "\n".join(p.extract_text() or "" for p in PdfReader(source_pdf).pages)
        check("reviewer_pdf", "all three reviewer sections and editorial guidance available", all(marker in text for marker in ["REVIEWER 01","REVIEWER 02","REVIEWER 03","250–300"]))
    from pypdf import PdfReader
    for path in sorted((output / "submission").glob("*.pdf")):
        reader = PdfReader(path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        check("rendered_pdf", path.name, len(reader.pages) > 0 and len(text.strip()) > 1000 and "Error! Reference source not found" not in text,
              f"{len(reader.pages)} pages; text present; visual layout reviewed separately")
        inventory.append({"path": str(path.relative_to(output)), "type": "PDF", "rows": len(reader.pages), "columns": "",
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "status": "rendered; text read; visual review separate"})
    for path in document_paths:
        inventory.append({"path": str(path.relative_to(output)), "type": "DOCX", "rows": "", "columns": "",
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "status": "tables, image references, claims and limits checked"})
    frame = pd.DataFrame(checks)
    frame.to_csv(dest / "comprehensive_checks.csv",index=False)
    pd.DataFrame(inventory).to_csv(dest / "artifact_inventory.csv",index=False)
    result = {"status": "passed" if frame.passed.all() else "failed", "checks":len(frame), "passed":int(frame.passed.sum()),
              "failed":int((~frame.passed).sum()), "failure_details":frame.loc[~frame.passed].to_dict("records"),
              "tables_read":sum(r['type']=='CSV' for r in inventory), "figures_decoded":sum(r['type']=='PNG' for r in inventory),
              "submission_documents":len(document_paths), "reviewer_concerns":len(concerns),
              "visual_inspection": "See visual_review.json and rendered submission PDFs; numerical parsing alone is not layout verification.",
              "scientific_scope": "Recorded visual categories; chemistry gaps are answered by explicit limitations, not invented experiments."}
    (dest / "comprehensive_audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"outputs")
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--source-dir",type=Path,default=ROOT.parent)
    args=parser.parse_args()
    result=audit(args.output,args.baseline,args.source_dir)
    raise SystemExit(0 if result['status']=='passed' else 1)
