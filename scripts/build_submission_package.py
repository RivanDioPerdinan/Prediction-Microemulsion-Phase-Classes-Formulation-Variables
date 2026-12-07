"""Synchronize supplied Word revisions with computed publication artifacts.

Original documents are read-only inputs. Corrected submission copies are saved
inside outputs/submission. No missing chemical procedures or results are added.
"""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

NAMES = ["JADS_1703_Revised_Manuscript_Clean.docx", "JADS_1703_Revised_Manuscript_Highlighted.docx", "JADS_1703_Response_to_Reviewers.docx"]
CHEMICAL_LIMITS = [
    ("Visual target and label reliability", "Exact category boundaries, observation and equilibration protocols, blinding, repeated assessments and independent rater agreement are not documented. The labels are retained as recorded visual categories. No Winsor mapping or thermodynamic confirmation is inferred.", "R1-1; R2-2; R3-2"),
    ("Formulation identity and conditions", "Complete component identities, molecular grades, suppliers, salinity, temperature and sample-level preparation conditions are unavailable. Seven numeric descriptors do not provide a complete molecular or experimental representation.", "R1-5; R3-6"),
    ("Water-phase potential", "Its precise physicochemical identity, instrument/reference, measurement protocol and timing are unavailable. Exclusion is an ablation sensitivity analysis; neither leakage nor causality is established. Prospective predictors require verified pre-outcome availability.", "R2-5"),
    ("Composition and physical baselines", "Absolute co-surfactant mass is missing. Normalizing the three recorded masses by their subtotal gives partial fractions, not complete mixture fractions. A validated physicochemical phase diagram cannot be reconstructed from incomplete composition and unconfirmed thermodynamic labels.", "R1-5; R3-5; R3-6"),
    ("Synthetic samples", "SMOTE interpolates numerical descriptors for training only. Staying within marginal ranges does not demonstrate chemical feasibility, physical realizability or experimentally confirmed class identity.", "R1-4; R2-6"),
    ("Batch and series independence", "Verified experimental batch or formulation-series identifiers are unavailable. Exact descriptor tuples provide proxy groups only. Repeated proxy-group validation is sensitivity analysis, not actual batch-held-out validation.", "R3-3; R3-7"),
    ("External validity and concentration domain", "No new independent or prospective experiments are available. Marginal observed ranges do not define a validated joint formulation domain. Practical extrapolation and novel-formulation screening require independently prepared experimental series.", "R1-6; R3-7"),
    ("Minority-class evidence", "Only six Phase 3 observations occur in the fixed holdout and one is correctly identified. The wide uncertainty intervals and split dependence limit reliability. New Phase 3 measurements cannot be supplied by synthetic oversampling.", "R1-2; R3-1"),
]


def write_paragraph(paragraph, text, highlight=False):
    props = next((deepcopy(r._r.rPr) for r in paragraph.runs if r.text and r._r.rPr is not None), None)
    paragraph.clear()
    run = paragraph.add_run(text)
    if props is not None:
        run._r.insert(0, props)
    if highlight:
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return paragraph


def replace_start(doc, prefix, text, highlight=False):
    matches = [p for p in doc.paragraphs if p.text.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph beginning {prefix!r}; found {len(matches)}")
    return write_paragraph(matches[0], text, highlight)


def table_after_caption(doc, number):
    caption = next(p for p in doc.paragraphs if re.match(rf"Table\s+{number}\.", p.text))
    node = caption._p.getnext()
    while node is not None and node.tag != qn("w:tbl"):
        node = node.getnext()
    if node is None:
        raise ValueError(f"No table after caption {number}")
    return next(t for t in doc.tables if t._tbl is node)


def fill_table(table, matrix, highlight=False):
    if len(table.rows) != len(matrix) or len(table.columns) != len(matrix[0]):
        raise ValueError("Source table dimensions differ from publication table")
    for row, values in zip(table.rows, matrix):
        for cell, text in zip(row.cells, values):
            first = cell.paragraphs[0]
            p_props = deepcopy(first._p.pPr) if first._p.pPr is not None else None
            r_props = next((deepcopy(r._r.rPr) for r in first.runs if r._r.rPr is not None), None)
            old = " ".join(t.text or "" for t in cell._tc.iter(qn("w:t")))
            for child in list(cell._tc):
                if child.tag != qn("w:tcPr"):
                    cell._tc.remove(child)
            p = cell.add_paragraph()
            if p_props is not None:
                p._p.insert(0, p_props)
            run = p.add_run(text)
            if r_props is not None:
                run._r.insert(0, r_props)
            run.font.size = Pt(10)
            if highlight and old.strip() != text.strip():
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            p.paragraph_format.keep_with_next = False
            p.paragraph_format.keep_together = True
        row_properties = row._tr.get_or_add_trPr()
        for child in list(row_properties):
            if child.tag == qn("w:trHeight"):
                row_properties.remove(child)
        if row_properties.find(qn("w:cantSplit")) is None:
            row_properties.append(OxmlElement("w:cantSplit"))
    header = table.rows[0]._tr.get_or_add_trPr()
    if header.find(qn("w:tblHeader")) is None:
        header.append(OxmlElement("w:tblHeader"))


def replace_figure(doc, number, image_path):
    caption = next(p for p in doc.paragraphs if re.match(rf"Figure\s+{number}\.", p.text))
    previous = caption._p.getprevious()
    if previous is None:
        raise ValueError(f"Figure {number} has no preceding content")
    # The supplied Figure 4 is a two-column nested image table; others are paragraphs.
    section = doc.sections[0]
    width = section.page_width - section.left_margin - section.right_margin
    max_height = section.page_height - section.top_margin - section.bottom_margin - Inches(1)
    with Image.open(image_path) as image:
        ratio = image.height / image.width
    if width * ratio > max_height:
        width = int(max_height / ratio)
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.add_run().add_picture(str(image_path), width=width)
    previous.addprevious(paragraph._p)
    previous.getparent().remove(previous)
    caption.paragraph_format.keep_with_next = False
    caption.paragraph_format.keep_together = True


def clean_orphan_graphics(doc):
    namespace = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    used = {value for node in doc._element.iter() for key, value in node.attrib.items() if key.startswith("{" + namespace + "}")}
    for rid, relationship in list(doc.part.rels.items()):
        if relationship.reltype in [RT.IMAGE, RT.CHART] and rid not in used:
            doc.part.drop_rel(rid)


def update_manuscript(source, target, output, highlight):
    doc = Document(source)
    subsection_titles = ["Research Design and System Workflow", "Dataset and Target Definition",
                         "Data Preprocessing and Partitioning", "Model Development and Cross Validation",
                         "Feature Ranking and Descriptive Feature Subset Analysis",
                         "Internal Hold Out Evaluation and Robustness Analysis", "Software and Reproducibility"]
    for number, title in enumerate(subsection_titles, 1):
        paragraph = next(p for p in doc.paragraphs if re.sub(r"^\d+\.\d+\.?\s*", "", p.text.strip()) == title)
        write_paragraph(paragraph, f"3.{number}. {title}", highlight)
        numbering = paragraph._p.get_or_add_pPr().get_or_add_numPr()
        numbering.get_or_add_numId().val = 0
    for number in range(1, 9):
        with (output / f"manuscript/tables/table_{number}.csv").open(encoding="utf-8", newline="") as stream:
            matrix = list(csv.reader(stream))
        fill_table(table_after_caption(doc, number), matrix, highlight)
    figures = ["figure_1_workflow.png", "figure_2_training_cv.png", "figure_3_holdout_confusion.png",
               "figure_4_feature_rankings.png", "figure_5_hlb_oof.png"]
    for number, filename in enumerate(figures, 1):
        replace_figure(doc, number, output / "manuscript/figures" / filename)
        if highlight:
            caption = next(p for p in doc.paragraphs if re.match(rf"Figure\s+{number}\.", p.text))
            for run in caption.runs:
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
    # Primary comparisons have no repeats; supplementary proxy-group CV does.
    paragraph = next(p for p in doc.paragraphs if p.text.startswith("Model comparison was performed exclusively"))
    write_paragraph(paragraph, paragraph.text.replace("No repeated cross validation procedure was used.",
                    "No repeated cross-validation procedure was used for the nine original configurations; repeated proxy-group sensitivity is described separately below."), highlight)
    supplementary = next(p for p in doc.paragraphs if p.text.startswith("Supplementary reviewer-requested experiments"))
    prefix = supplementary.text.split("The supplemental script uses")[0].split("All supplementary analyses used")[0].strip()
    write_paragraph(supplementary, prefix + " All supplementary analyses used the same pinned environment and imbalanced-learn SMOTE implementation as the original workflow, with random_state = 42 and up to three training-fold neighbors. The results are exploratory training-only comparisons, not a replacement selected using the examined holdout.", highlight)
    proxy = next(p for p in doc.paragraphs if p.text.startswith("To assess dependence on similar formulations"))
    base = proxy.text.split(" Group identifiers were assigned")[0].strip()
    write_paragraph(proxy, base + " Group identifiers were assigned in first-appearance order on the cleaned dataset before partitioning. The corrected group-shuffle mapping of scikit-learn 1.8.0 was reproduced using seeded group-ID remapping and the public unshuffled StratifiedGroupKFold splitter in scikit-learn 1.4.2; this preserves the reported seeded partitions without changing the original estimator environment.", highlight)
    replace_start(doc, ("The workflow was implemented in Python", "The workflow and supplementary analyses were implemented in Python"), "The workflow and supplementary analyses were implemented in Python 3.12.3 using NumPy 2.0.2, pandas 2.2.2, scikit-learn 1.4.2, imbalanced-learn 0.13.0, SciPy 1.13.0, Matplotlib 3.8.4, and SHAP 0.50.0. All direct and supporting package versions are pinned in requirements.txt; execution records the installed versions. Random states and model configurations were explicitly fixed where applicable.", highlight)
    # Point to the complete local revision package without claiming it has already been uploaded.
    archive_paragraph = replace_start(doc, ("The raw dataset, cleaned modeling dataset", "The authors' archive reference"), "The authors' archive reference for the computational dataset and original workflow is https://zenodo.org/records/24914281. The revision-specific source code, cleaned data, generated tables and figures, software configuration, and verification reports are provided in the accompanying reproducibility package. Computational reproduction of these results does not establish independent reproduction of the chemical experiments because the available preparation, measurement, labeling, and batch metadata are incomplete.", highlight)
    archive_text = archive_paragraph.text
    archive_url = "https://zenodo.org/records/24914281"
    before, after = archive_text.split(archive_url)
    archive_paragraph.clear()
    archive_paragraph.add_run(before)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), doc.part.relate_to(archive_url, RT.HYPERLINK, is_external=True))
    link_run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    style = OxmlElement("w:rStyle"); style.set(qn("w:val"), "Hyperlink"); properties.append(style)
    link_run.append(properties)
    link_text = OxmlElement("w:t"); link_text.text = archive_url; link_run.append(link_text)
    link.append(link_run); archive_paragraph._p.append(link)
    archive_paragraph.add_run(after)
    if highlight:
        for run in archive_paragraph.runs:
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW
    for p in doc.paragraphs:
        if "six archived rankings" in p.text:
            write_paragraph(p, p.text.replace("six archived rankings", "six reproduced rankings"), highlight)
        if "six archived" not in p.text and "across the six archived rankings" in p.text:
            write_paragraph(p, p.text.replace("six archived rankings", "six reproduced rankings"), highlight)
        if "Faculty of Industrial Tecnology" in p.text:
            for run in p.runs:
                if "Tecnology" in run.text:
                    run.text = run.text.replace("Tecnology", "Technology")
                    if highlight:
                        run.font.highlight_color = WD_COLOR_INDEX.YELLOW
        if "agreed to the manuscript of the manuscript" in p.text:
            write_paragraph(p, p.text.replace("agreed to the manuscript of the manuscript", "agreed to the final version of the manuscript"), highlight)
    if not highlight:
        for element in list(doc._element.iter(qn("w:highlight"))):
            element.getparent().remove(element)
    clean_orphan_graphics(doc)
    doc.save(target)
    abstract = next(p.text for p in doc.paragraphs if p.text.startswith("This study investigated whether seven numerical"))
    return len(abstract.split())


def update_response(source, target, abstract_words):
    doc = Document(source)
    def labeled(paragraph, text):
        body_properties = next((deepcopy(run._r.rPr) for run in reversed(paragraph.runs) if run.text.strip() and run._r.rPr is not None), None)
        label, body = text.split(":", 1)
        paragraph.clear()
        label_run = paragraph.add_run(label + ":")
        body_run = paragraph.add_run(body)
        for run in [label_run, body_run]:
            if body_properties is not None:
                run._r.insert(0, deepcopy(body_properties))
        label_run.bold = True
        body_run.bold = False
    replacements = {
        "Editor, Concern#1": (
            f"Author response: We revised the abstract to {abstract_words} words without unexplained abbreviations and made the contribution and boundaries of interpretation explicit. We distinguish the original nine configurations from the supplementary training-only comparisons. All eight tables were synchronized with computed outputs, Table 3 notation was corrected, and Figures 1–5 were regenerated from the reproducible workflow. Missing chemical metadata and unavailable external experiments are stated as limitations.",
            "Author action: Abstract; Sections 1 and 3–5; Tables 1–8; Figures 1–5; accompanying source, output audit and reproducibility package."),
        "Reviewer#1, Concern#4": (
            "Author response: Raw and standardized decision trees both achieved macro F1-score 0.8428; oversampling without scaling achieved 0.8606 and their combination 0.8853. These settings were fixed baseline choices, not exhaustive optimization. All comparisons reuse the same training folds with fold-specific preprocessing. The revision source reproduces the supplementary results in the original pinned environment using imbalanced-learn SMOTE; classifier settings are saved with the outputs.",
            "Author action: Sections 3.4, 3.6 and 3.7; Table 7; software metadata and discussion of limited configuration search."),
        "Reviewer#2, Concern#9": (
            "Author response: Manuscript-format instructions were removed. Table 3 precision and missing mean ± sample-standard-deviation separators were corrected, and all eight tables now use the values in the generated publication CSVs. Figure 1 shows splitting before model development and fold-specific preprocessing; Figure 2 uses mean accuracy with sample-standard-deviation error bars. Figure 5 shows observations, counts and dispersion at discrete HLB levels, with readable panel labels. Figures 1–5 and their captions are synchronized with the source outputs.",
            "Author action: Sections 3–5; Tables 1–8; Figures 1–5; clean and highlighted revision copies and complete artifact audit."),
        "Reviewer#3, Concern#4": (
            "Author response: Scaling and oversampling are fitted only to the corresponding training fold; validation and fixed-holdout observations are not resampled. Figure 1 now makes this order explicit. Primary selection uses training-only cross-validation. Existing alternative holdout comparisons are descriptive post hoc outputs; the examined holdout is not reused to select supplementary classifiers. The unified source uses imbalanced-learn SMOTE in the original pinned environment. For repeated proxy-group sensitivity, seeded group-ID remapping reproduces the corrected scikit-learn 1.8.0 group-shuffle mapping through the public unshuffled splitter in scikit-learn 1.4.2.",
            "Author action: Sections 3.3–3.7; Figure 1; saved fold assignments, predictions, model configurations and package versions."),
    }
    for i, p in enumerate(doc.paragraphs):
        key = next((k for k in replacements if p.text.startswith(k)), None)
        if key:
            response, action = replacements[key]
            labeled(doc.paragraphs[i+1], response)
            labeled(doc.paragraphs[i+2], action)
    for p in doc.paragraphs:
        if "six archived rankings" in p.text:
            labeled(p, p.text.replace("six archived rankings", "six reproduced rankings"))
    doc.save(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=ROOT.parent)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    destination = args.output / "submission"
    destination.mkdir(parents=True, exist_ok=True)
    sources = {name: args.source_dir / name for name in NAMES}
    if not all(path.exists() for path in sources.values()):
        sources = {name: destination / name for name in NAMES}
    if not all(path.exists() for path in sources.values()):
        raise FileNotFoundError("Supply the clean manuscript, highlighted manuscript and response document using --source-dir.")
    source_hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()}
    words = update_manuscript(sources[NAMES[0]], destination / NAMES[0], args.output, False)
    update_manuscript(sources[NAMES[1]], destination / NAMES[1], args.output, True)
    update_response(sources[NAMES[2]], destination / NAMES[2], words)
    paragraphs = ["Chemical and experimental information limits", ""]
    for title, statement, concerns in CHEMICAL_LIMITS:
        paragraphs += [title + " (" + concerns + ")", statement, ""]
    (destination / "chemical_information_limits.txt").write_text("\n".join(paragraphs), encoding="utf-8")
    manifest = {"original_documents_modified": False, "source_document_hashes": source_hashes,
                "abstract_whitespace_word_count": words,
                "documents": {name: hashlib.sha256((destination / name).read_bytes()).hexdigest() for name in NAMES},
                "source_of_numeric_values": "Computed outputs/manuscript/tables and outputs/manuscript/figures",
                "external_archive_status": "Provided archive URL retained as authors' reference; revision package is local and no upload is claimed."}
    (destination / "document_sync_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Synchronized three Word submission copies; abstract {words} whitespace-delimited words. Original documents unchanged.")


if __name__ == "__main__":
    main()
