"""Article tables and figures derived from computed results, never typed scores."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

FEATURE_NAMES = {
    "Oil (mPa.s)": "Oil viscosity", "Oil Amount (g)": "Oil amount",
    "Surfactant (HLB)": "HLB", "Surfactant Amount (g)": "Surfactant amount",
    "Water-phase potential (V)": "Water-phase potential", "Water Phase Amount (g)": "Water-phase amount",
    "Co-Surfactant (Ratio)": "Co-surfactant ratio"}
MODEL_NAMES = {
    "DecisionTree + scaling + SMOTE": "Decision Tree + scaling + SMOTE",
    "Baseline SVM-linear (no scaling, with SMOTE)": "Baseline SVM-linear, no scaling, + SMOTE",
    "Baseline SVM-linear (no scaling, no SMOTE)": "Baseline SVM-linear, no scaling, no SMOTE",
    "SVM-poly + scaling + SMOTE": "SVM-polynomial + scaling + SMOTE",
    "SVM-rbf + scaling + SMOTE": "SVM-RBF + scaling + SMOTE"}
RANK_FILES = [
    ("Mutual Information", "mutual_information", "Mutual information (nats)"),
    ("LinearSVC-L1", "linearsvc_l1", "Mean absolute coefficient"),
    ("LinearSVC-L2", "linearsvc_l2", "Mean absolute coefficient"),
    ("SHAP – Decision Tree", "shap_rank_1_decisiontree_plus_scaling_plus_smote", "Mean absolute SHAP value"),
    ("SHAP – SVM-linear with SMOTE", "shap_rank_2_baseline_svm_linear_no_scaling_with_smote", "Mean absolute SHAP value"),
    ("SHAP – SVM-linear without SMOTE", "shap_rank_3_baseline_svm_linear_no_scaling_no_smote", "Mean absolute SHAP value")]


def mean_sd(row, stem):
    return f"{row[stem + '_mean']:.4f} ± {row[stem + '_std']:.4f}"


def article_tables(output):
    source = output / "tables"
    result = {}
    result[1] = pd.DataFrame([
        ["Oil viscosity", "mPa·s"], ["Oil amount", "g"], ["Surfactant HLB", "HLB value"],
        ["Surfactant amount", "g"], ["Water-phase potential", "V"], ["Water-phase amount", "g"],
        ["Co-surfactant", "Ratio"], ["Phase", "Recorded visual class (1, 2, 3)"]], columns=["Variable", "Unit/Representation"])
    configs = json.loads((output / "json/model_configurations.json").read_text())
    config_rows = []
    for i, cfg in enumerate(configs, 1):
        hp = cfg["hyperparameters"]
        if cfg["classifier"] == "SVC":
            settings = "C = 1.0; gamma = scale" + ("; degree = 3" if hp["kernel"] == "poly" else "")
        elif cfg["classifier"] == "KNeighborsClassifier":
            settings = f"K = {hp['n_neighbors']}; Minkowski; p = {hp['p']}; uniform weights"
        elif cfg["classifier"] == "GaussianNB":
            settings = f"var_smoothing = {hp['var_smoothing']:.0e}"
        else:
            settings = f"Gini; max_depth = {hp['max_depth']}; min_samples_split = {hp['min_samples_split']}; min_samples_leaf = {hp['min_samples_leaf']}"
        name = cfg["model"].split(" + scaling")[0]
        if name.startswith("Baseline"):
            name = "Baseline SVM-linear"
        name = {"SVM-rbf": "SVM-RBF", "SVM-poly": "SVM-polynomial", "DecisionTree": "Decision Tree"}.get(name, name)
        config_rows.append([i, name, "Yes" if cfg["uses_scaling"] else "No", "Yes" if cfg["uses_smote"] else "No", settings])
    result[2] = pd.DataFrame(config_rows, columns=["No.", "Configuration", "Scaling", "SMOTE", "Main estimator settings"])
    cv = pd.read_csv(source / "cv_model_summary_training_only.csv")
    result[3] = pd.DataFrame([
        [MODEL_NAMES.get(row.model, row.model)] + [mean_sd(row._asdict(), stem) for stem in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]]
        for row in cv.itertuples(index=False)], columns=["Model", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1"])
    boot = pd.read_csv(source / "holdout_bootstrap_ci_stratified.csv")
    labels = {"accuracy": "Accuracy", "precision_macro": "Macro precision", "recall_macro": "Macro recall", "f1_macro": "Macro F1-score",
              **{f"phase{phase}_recall": f"Phase {phase} recall" for phase in [1, 2, 3]}}
    result[4] = pd.DataFrame([[labels[r.metric], f"{r.point_estimate:.4f}", f"{r.ci95_low:.4f}–{r.ci95_high:.4f}"] for r in boot.itertuples()],
                             columns=["Metric", "Point Estimate", "95% stratified bootstrap interval"])
    result[5] = pd.DataFrame([[name, "; ".join(FEATURE_NAMES[f] for f in pd.read_csv(source / f"feature_importance_{stem}.csv").feature.head(6))]
                             for name, stem, _ in RANK_FILES], columns=["Method", "Ranked Predictors, Highest to Lowest"])
    sensitivity = pd.read_csv(source / "smote_sensitivity_with_without.csv")
    supplementary = pd.read_csv(source / "reviewer_table7_training_cv.csv").set_index("configuration")
    rows = []
    for smote in [False, True]:
        row = sensitivity[(sensitivity.model == "DecisionTree") & sensitivity.smote.eq(smote)].iloc[0]
        ref = supplementary.loc["DT scaling+SMOTE" if smote else "DT scaling"]
        name = "Decision Tree, scaling, " + ("+ SMOTE" if smote else "no SMOTE")
        rows.append(["5-fold training CV", name, f"{row.accuracy_cv_mean:.4f} ± {row.accuracy_cv_std:.4f}",
                     f"{row.f1_macro_cv_mean:.4f} ± {row.f1_macro_cv_std:.4f}", mean_sd(ref, "phase3_recall")])
    for smote in [False, True]:
        row = sensitivity[(sensitivity.model == "DecisionTree") & sensitivity.smote.eq(smote)].iloc[0]
        name = "Decision Tree, scaling, " + ("+ SMOTE" if smote else "no SMOTE")
        rows.append(["Fixed internal holdout", name, f"{row.holdout_accuracy:.4f}", f"{row.holdout_f1_macro:.4f}", f"{row.holdout_phase3_recall:.4f}"])
    split = pd.read_csv(source / "train_test_split_sensitivity_50seeds_summary.csv").set_index("model")
    for name in ["DecisionTree + scaling + SMOTE", "KNN + scaling + SMOTE", "SVM-rbf + scaling + SMOTE"]:
        row = split.loc[name]
        rows.append(["50-seed split sensitivity", MODEL_NAMES.get(name, name), mean_sd(row, "accuracy"), mean_sd(row, "f1_macro"), mean_sd(row, "phase3_recall")])
    result[6] = pd.DataFrame(rows, columns=["Analysis Scope", "Configuration", "Accuracy", "Macro F1", "Phase 3 Recall"])
    for number, filename, metrics in [(7, "reviewer_table7_training_cv.csv", ["accuracy", "f1_macro", "balanced_accuracy", "phase3_recall"]),
                                      (8, "reviewer_table8_proxy_group_cv.csv", ["f1_macro", "balanced_accuracy", "phase3_recall"])]:
        data = pd.read_csv(source / filename)
        headings = {"accuracy": "Accuracy", "f1_macro": "Macro F1", "balanced_accuracy": "Balanced accuracy", "phase3_recall": "Phase 3 recall"}
        result[number] = pd.DataFrame([[r["configuration"]] + [mean_sd(r, metric) for metric in metrics] for r in data.to_dict("records")],
                                      columns=["Configuration"] + [headings[m] for m in metrics])
    return result


def save(fig, path):
    fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def workflow_figure(path):
    fig, ax = plt.subplots(figsize=(7.2, 6.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 11)
    ax.axis("off")
    def box(x, y, w, h, text, color="#eff3f6"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=color, edgecolor="#344454", linewidth=0.8))
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=8.5)
    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": "#344454", "lw": 0.9})
    box(2.2, 10, 5.6, 0.75, "212 recorded observations\nRemove six exact duplicate records")
    box(2.2, 8.85, 5.6, 0.75, "206 cleaned observations\n7 numeric predictors; 3 recorded visual labels")
    arrow((5, 10), (5, 9.6))
    box(0.15, 7.45, 4.5, 0.8, "Training partition\n164 observations", "#e6f0f5")
    box(5.35, 7.45, 4.5, 0.8, "Fixed internal holdout: 42 records\nKept outside model development", "#f8efe4")
    arrow((4, 8.85), (2.4, 8.25)); arrow((6, 8.85), (7.6, 8.25))
    ax.text(5, 8.55, "Stratified 80:20 split, seed 42", fontsize=8, ha="center")
    box(0.15, 5.8, 4.5, 1.1, "One stratified 5-fold training CV\nNine original configurations\nFit scaler / SMOTE in training folds")
    arrow((2.4, 7.45), (2.4, 6.9))
    box(0.15, 4.35, 4.5, 0.9, "Original model chosen by training CV\nAccuracy; macro metrics break ties")
    arrow((2.4, 5.8), (2.4, 5.25))
    box(5.35, 4.35, 4.5, 1.25, "Refit selected model on 164 records\nEvaluate original 42-record holdout\nClass-wise counts and uncertainty")
    arrow((4.65, 4.8), (5.35, 4.8)); arrow((7.6, 7.45), (7.6, 5.6))
    box(0.15, 2.4, 4.5, 1.25, "Training-only feature analysis\nMI / LinearSVC; fold-based SHAP\nOOF HLB; descriptive top-six subsets")
    arrow((2.4, 4.35), (2.4, 3.65))
    box(5.35, 2.4, 4.5, 1.25, "Supplementary analyses: training only\nAblations, ensembles, class weights\nComposition; 10 × 5 proxy-group folds")
    box(0.15, 0.55, 9.7, 1.05, "Separate descriptive robustness: 50 alternative 80:20 splits\nInternal validation only; proxy groups are not verified batches\nMissing chemical metadata and external experiments limit interpretation", "#f5f5f5")
    ax.text(5, 0.08, "CV: cross-validation     OOF: out-of-fold     SMOTE: synthetic minority oversampling", fontsize=7.5, ha="center")
    save(fig, path)


def build_publication_outputs(output):
    root = output / "manuscript"
    tables_dir, figures_dir = root / "tables", root / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables = article_tables(output)
    for number, frame in tables.items():
        frame.to_csv(tables_dir / f"table_{number}.csv", index=False)
    workflow_figure(figures_dir / "figure_1_workflow.png")
    cv = pd.read_csv(output / "tables/cv_model_summary_training_only.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    labels = [textwrap.fill(MODEL_NAMES.get(name, name).replace(" + scaling + SMOTE", " / scaled + SMOTE"), 35) for name in cv.model]
    ax.barh(np.arange(9), cv.accuracy_mean, xerr=cv.accuracy_std, color="#4c78a8", capsize=3)
    ax.set_yticks(np.arange(9), labels, fontsize=8.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Training-only five-fold accuracy (mean ± sample SD)", fontsize=9)
    ax.tick_params(axis="x", labelsize=9)
    fig.tight_layout()
    save(fig, figures_dir / "figure_2_training_cv.png")
    cm = pd.read_csv(output / "tables/holdout_selected_model_confusion_matrix_counts.csv", index_col=0).to_numpy()
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=16, color="white" if cm[i, j] > 10 else "#172c3e")
    ax.set_xticks(range(3), ["Phase 1", "Phase 2", "Phase 3"])
    ax.set_yticks(range(3), ["Phase 1 (n=22)", "Phase 2 (n=14)", "Phase 3 (n=6)"])
    ax.set_xlabel("Predicted recorded class"); ax.set_ylabel("Actual recorded class")
    fig.tight_layout(); save(fig, figures_dir / "figure_3_holdout_confusion.png")
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 8.2))
    for letter, ax, (name, stem, xlabel) in zip("abcdef", axes.flat, RANK_FILES):
        data = pd.read_csv(output / "tables" / f"feature_importance_{stem}.csv").head(6).iloc[::-1]
        ax.barh(range(6), data.score, color="#4c78a8")
        ax.set_yticks(range(6), [textwrap.fill(FEATURE_NAMES[f], 20) for f in data.feature], fontsize=8)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_title(f"({letter}) {name}", fontsize=9)
    fig.tight_layout(h_pad=2.0, w_pad=1.5)
    save(fig, figures_dir / "figure_4_feature_rankings.png")
    levels = pd.read_csv(output / "tables/shap_dependence_hlb_oof_values.csv")
    summary = pd.read_csv(output / "tables/shap_hlb_level_summary.csv")
    observed = sorted(levels.surfactant_hlb.unique())
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.6))
    for phase, ax in zip([1, 2, 3], axes):
        for position, level in enumerate(observed):
            values = levels.loc[levels.surfactant_hlb == level, f"shap_phase_{phase}"].to_numpy()
            row = summary[(summary.phase == phase) & summary.surfactant_hlb.eq(level)].iloc[0]
            ax.scatter(position + rng.uniform(-0.12, 0.12, len(values)), values, color="#4c78a8", alpha=0.4, s=10)
            ax.errorbar(position, row.shap_mean, yerr=row.shap_sample_sd, fmt="o", capsize=3, color="#b44231", markersize=4)
        ax.axhline(0, color="grey", lw=0.7)
        counts = [int(levels.surfactant_hlb.eq(v).sum()) for v in observed]
        ax.set_xticks(range(len(observed)), [f"{v:g}\n(n={n})" for v, n in zip(observed, counts)], fontsize=8)
        ax.set_ylabel(f"Phase {phase} SHAP", fontsize=9)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlabel("Observed surfactant HLB level (discrete positions)", fontsize=8.5)
    fig.tight_layout(h_pad=1.7)
    save(fig, figures_dir / "figure_5_hlb_oof.png")
    manifest = {"tables": {str(n): f"tables/table_{n}.csv" for n in tables},
                "figures": [str(p.relative_to(root)) for p in sorted(figures_dir.glob("*.png"))],
                "table_6_note": "Phase 3 CV recall is now explicitly supplied from the same training folds; original table used dashes.",
                "scope": "All values derived from computed artifacts; mean ± sample SD unless an interval or point estimate is specified."}
    (root / "publication_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
