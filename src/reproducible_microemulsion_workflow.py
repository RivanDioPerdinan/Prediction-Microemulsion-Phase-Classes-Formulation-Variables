from __future__ import annotations

"""
Reproducible microemulsion phase-class prediction workflow.

This script is designed as the final manuscript-specific implementation for
repository release. It addresses the reviewers' reproducibility concerns by:

1. Using only the seven numerical formulation variables described in the manuscript.
2. Applying a strict column check; no unrelated variables are allowed in the workflow.
3. Avoiding LabelEncoder, One-Hot Encoding, or categorical preprocessing.
4. Performing an 80:20 stratified train-test split before model development.
5. Applying scaling and SMOTE only inside training pipelines and cross-validation folds.
6. Selecting models only from one stratified 5-fold cross-validation run on the training set.
7. Keeping the hold-out test set separate from model selection and using any
   additional hold-out comparisons only as clearly labelled post hoc analyses.
8. Computing Mutual Information and LinearSVC once on the complete training set,
   while SHAP is averaged across the same five training/validation folds.
9. Saving all tables, figures, JSON summaries, and manuscript-ready text outputs.
10. Saving figures at 600 dpi for journal submission.

Expected repository structure:

microemulsion-ml/
├── data/
│   ├── raw_dataset.csv
│   ├── cleaned_dataset_used_for_modeling.csv
│   └── data_dictionary.csv
├── src/
│   └── reproducible_microemulsion_workflow.py
├── outputs/                 # generated after running the script
│   ├── tables/
│   ├── figures/
│   ├── json/
│   ├── snippets/
│   └── logs/
├── requirements.txt
├── README.md
└── run.sh

Example usage from repository root:

python src/reproducible_microemulsion_workflow.py --data data/raw_dataset.csv --output outputs
"""

import argparse
import json
import math
import os
import random
import re
import sys
import textwrap
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

try:
    import shap  # type: ignore

    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
TOP_K_FEATURES = 6
SMOTE_K_NEIGHBORS = 3
FIGURE_DPI = 600
REPO_ROOT = Path(__file__).resolve().parents[1]
# Reviewer-requested Decision Tree depth sensitivity analysis
DECISION_TREE_MAX_DEPTH_GRID = [3, 5, 7, 10, None]

# Depth-limited Decision Tree used in the revised main workflow
DECISION_TREE_SELECTED_MAX_DEPTH = 10

DECISION_TREE_LEARNING_CURVE_SIZES = np.array([
    0.30,
    0.50,
    0.70,
    0.85,
    1.00,
])

FEATURE_COLUMNS = [
    "Oil (mPa.s)",
    "Oil Amount (g)",
    "Surfactant (HLB)",
    "Surfactant Amount (g)",
    "Water-phase potential (V)",
    "Water Phase Amount (g)",
    "Co-Surfactant (Ratio)",
]

TARGET_COLUMN = "phase"

FORBIDDEN_TERMS = [
    "JUMLAH LOGAM",
    "LabelEncoder",
    "OneHotEncoder",
    "categorical",
    "emultant"
]

COLUMN_RENAME_MAP = {
    "FASA": "phase",

    # English legacy names
    "Water Phase (V)": "Water-phase potential (V)",
    "water phase (V)": "Water-phase potential (V)",
    "Water Phase Potential (V)": "Water-phase potential (V)",

    # Indonesian raw dataset column names
    "MINYAK (mPa.s)": "Oil (mPa.s)",
    "JUMLAH MINYAK (g)": "Oil Amount (g)",
    "SURFAKTAN (HLB)": "Surfactant (HLB)",
    "JUMLAH SURFAKTAN (g)": "Surfactant Amount (g)",
    "FASA AIR (V)": "Water-phase potential (V)",
    "JUMLAH FASA AIR (g)": "Water Phase Amount (g)",
    "Ko-Surfaktan (Rasio)": "Co-Surfactant (Ratio)",
}

INVALID_MISSING_TOKENS = ["-", "", " ", "NA", "N/A", "NaN", "nan", "None", "null"]


@dataclass(frozen=True)
class ModelSpec:
    """Container for a model configuration used in the manuscript workflow."""

    name: str
    estimator_factory: Callable[[pd.Series], object]
    uses_scaling: bool
    uses_smote: bool

    def build(self, y_train: pd.Series):
        """Build a leakage-safe sklearn/imblearn pipeline."""
        steps: List[Tuple[str, object]] = []
        if self.uses_scaling:
            steps.append(("scaler", StandardScaler()))
        if self.uses_smote:
            steps.append(("smote", make_smote(y_train)))
        steps.append(("classifier", self.estimator_factory(y_train)))
        if self.uses_smote:
            return ImbPipeline(steps=steps)
        return Pipeline(steps=steps)


def set_seed(seed: int = RANDOM_STATE) -> None:
    """Set all random seeds used by this script."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace from column names."""
    out = df.copy()
    out.columns = [str(col).strip() for col in out.columns]
    return out

def validate_no_forbidden_columns(df: pd.DataFrame) -> None:
    forbidden_hits = []
    for col in df.columns:
        for term in FORBIDDEN_TERMS:
            if term.lower() in str(col).lower():
                forbidden_hits.append(col)

    if forbidden_hits:
        raise ValueError(
            "Forbidden/unrelated column names detected in dataset: "
            + ", ".join(sorted(set(forbidden_hits)))
        )

def ensure_output_dirs(base: Path) -> Dict[str, Path]:
    """Create and return the output directory structure."""
    paths = {
        "base": base,
        "tables": base / "tables",
        "figures": base / "figures",
        "json": base / "json",
        "snippets": base / "snippets",
        "logs": base / "logs",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def safe_filename(text: str) -> str:
    """Convert model or method names into stable file names."""
    text = text.lower().strip()
    text = text.replace("+", "plus")
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def validate_required_columns(df: pd.DataFrame, target_col: str) -> None:
    """Fail fast if the dataset does not match the manuscript-specific schema."""
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names after schema normalization.")
    required = FEATURE_COLUMNS + [target_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            "Missing required column(s): "
            + ", ".join(missing)
            + "\nExpected columns are: "
            + ", ".join(required)
        )


def load_dataset(path: Path, target_col: str = TARGET_COLUMN) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, dict]:
    """Load, validate, clean, and return the manuscript-specific dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df_raw = pd.read_csv(path)
    df_raw = clean_column_names(df_raw)
    df_raw = df_raw.rename(columns=COLUMN_RENAME_MAP)
    validate_no_forbidden_columns(df_raw)
    validate_required_columns(df_raw, target_col)
    
    # Use only manuscript-specific columns. Extra columns may exist in the CSV,
    # but they are intentionally ignored and documented in the output summary.
    ignored_columns = [col for col in df_raw.columns if col not in FEATURE_COLUMNS + [target_col]]
    df_raw_selected = df_raw[FEATURE_COLUMNS + [target_col]].copy()

    stats = {
        "dataset_path": str(path),
        "required_features": FEATURE_COLUMNS,
        "target_column": target_col,
        "ignored_extra_columns": ignored_columns,
        "n_rows_raw": int(len(df_raw_selected)),
        "n_duplicates_raw": int(df_raw_selected.duplicated().sum()),
        "random_state": RANDOM_STATE,
    }

    df_clean = df_raw_selected.replace(INVALID_MISSING_TOKENS, np.nan).copy()
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)

    before_numeric_drop = len(df_clean)
    for col in FEATURE_COLUMNS:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
    df_clean[target_col] = pd.to_numeric(df_clean[target_col], errors="coerce")

    df_clean = df_clean.dropna(subset=FEATURE_COLUMNS + [target_col]).reset_index(drop=True)
    n_invalid_or_missing = before_numeric_drop - len(df_clean)
    if not np.isfinite(df_clean.to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains infinite values; correct the source data.")
    if not df_clean[target_col].isin([1, 2, 3]).all():
        raise ValueError("Recorded phase labels must be the integers 1, 2, 3; labels are never rounded.")
    # Numeric coercion must not introduce otherwise identical recipes across folds.
    numeric_duplicates = int(df_clean.duplicated().sum())
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
    stats["n_numeric_equivalent_duplicates_removed"] = numeric_duplicates
    conflicting = int((df_clean.groupby(FEATURE_COLUMNS)[target_col].nunique() > 1).sum())
    stats["predictor_identical_groups_with_conflicting_labels"] = conflicting
    if conflicting:
        raise ValueError(f"Found {conflicting} identical predictor groups with conflicting phase labels.")
    stats["n_rows_after_cleaning"] = int(len(df_clean))
    stats["n_removed_duplicate_rows"] = int(stats["n_rows_raw"] - len(df_raw_selected.drop_duplicates()))
    stats["n_removed_invalid_or_missing_after_duplicate_removal"] = int(n_invalid_or_missing)

    X = df_clean[FEATURE_COLUMNS].astype(float)
    y = df_clean[target_col].astype(int)

    class_distribution = y.value_counts().sort_index().to_dict()
    stats["class_distribution_cleaned"] = {str(k): int(v) for k, v in class_distribution.items()}

    if y.nunique() < 2:
        raise ValueError("Target column must contain at least two classes.")

    min_class_count = int(y.value_counts().min())
    if min_class_count < N_SPLITS:
        raise ValueError(
            f"The smallest class has {min_class_count} samples, which is less than N_SPLITS={N_SPLITS}. "
            "Use fewer CV folds or add more samples."
        )

    return df_clean, X, y, stats


def make_smote(y_train: pd.Series) -> SMOTE:
    """Create SMOTE with a safe k_neighbors value for the smallest class in a fold."""
    min_class_count = int(pd.Series(y_train).value_counts().min())
    if min_class_count <= 1:
        raise ValueError("SMOTE requires at least two observations in every training class.")
    k_neighbors = max(1, min(SMOTE_K_NEIGHBORS, min_class_count - 1))
    return SMOTE(random_state=RANDOM_STATE, k_neighbors=k_neighbors)


def make_fixed_cv_splits(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create the one fixed stratified 5-fold partition used by every CV comparison.

    Materializing the indices once guarantees that every model, feature subset,
    SHAP fold, SMOTE audit, and pruning comparison uses identical validation
    observations. There are exactly five validation results per configuration;
    no repeat loop is used.
    """
    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    return [
        (train_idx.copy(), valid_idx.copy())
        for train_idx, valid_idx in splitter.split(X_train, y_train)
    ]


def cv_results_to_fold_rows(
    cv_results: Dict[str, np.ndarray],
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    **identifiers: object,
) -> List[dict]:
    """Convert scikit-learn CV arrays into transparent fold-level records."""
    rows: List[dict] = []
    for fold_index, (train_idx, valid_idx) in enumerate(cv_splits, start=1):
        row = dict(identifiers)
        row.update(
            {
                "fold": fold_index,
                "train_size": int(len(train_idx)),
                "validation_size": int(len(valid_idx)),
                "accuracy": float(cv_results["test_accuracy"][fold_index - 1]),
                "precision_macro": float(
                    cv_results["test_precision_macro"][fold_index - 1]
                ),
                "recall_macro": float(
                    cv_results["test_recall_macro"][fold_index - 1]
                ),
                "f1_macro": float(cv_results["test_f1_macro"][fold_index - 1]),
                "fit_time_seconds": float(cv_results["fit_time"][fold_index - 1]),
                "score_time_seconds": float(
                    cv_results["score_time"][fold_index - 1]
                ),
            }
        )
        rows.append(row)
    return rows


def get_model_specs() -> List[ModelSpec]:
    """
    Define all manuscript model configurations. The models use fixed, explicitly documented scikit-learn hyperparameters. Model selection is based on one fixed stratified 5-fold CV partition on the training set only.
    """
    return [
        ModelSpec(
            "Baseline SVM-linear (no scaling, no SMOTE)",
            lambda y: SVC(kernel="linear", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
            uses_scaling=False,
            uses_smote=False,
        ),
        ModelSpec(
            "Baseline SVM-linear (no scaling, with SMOTE)",
            lambda y: SVC(kernel="linear", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
            uses_scaling=False,
            uses_smote=True,
        ),
        ModelSpec(
            "SVM-linear + scaling + SMOTE",
            lambda y: SVC(kernel="linear", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
            uses_scaling=True,
            uses_smote=True,
        ),
        ModelSpec(
            "SVM-rbf + scaling + SMOTE",
            lambda y: SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
            uses_scaling=True,
            uses_smote=True,
        ),
        ModelSpec(
            "SVM-poly + scaling + SMOTE",
            lambda y: SVC(kernel="poly", C=1.0, gamma="scale", degree=3, probability=True, random_state=RANDOM_STATE),
            uses_scaling=True,
            uses_smote=True,
        ),
        ModelSpec(
            "SVM-sigmoid + scaling + SMOTE",
            lambda y: SVC(kernel="sigmoid", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
            uses_scaling=True,
            uses_smote=True,
        ),
        ModelSpec(
            "KNN + scaling + SMOTE",
            lambda y: KNeighborsClassifier(n_neighbors=5, metric="minkowski", weights="uniform"),
            uses_scaling=True,
            uses_smote=True,
        ),
        ModelSpec(
            "GaussianNB + scaling + SMOTE",
            lambda y: GaussianNB(var_smoothing=1e-9),
            uses_scaling=True,
            uses_smote=True,
        ),
        ModelSpec(
            "DecisionTree + scaling + SMOTE",
            lambda y: DecisionTreeClassifier(
                criterion="gini",
                max_depth=DECISION_TREE_SELECTED_MAX_DEPTH,
                min_samples_split=2,
                random_state=RANDOM_STATE,
            ),
            uses_scaling=True,
            uses_smote=True,
        ),
    ]


def scoring_dict() -> Dict[str, str]:
    """Return the metrics used for stratified 5-fold cross-validation."""
    return {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }


def summarize_cv_results(cv_results: Dict[str, np.ndarray], model_name: str) -> Dict[str, float | str]:
    """Summarize the five fold results with mean, SD, and an approximate 95% CI."""
    row: Dict[str, float | str] = {"model": model_name}
    n_obs = len(cv_results["test_accuracy"])
    for metric_key in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
        values = np.asarray(cv_results[f"test_{metric_key}"], dtype=float)
        row[f"{metric_key}_mean"] = float(values.mean())
        row[f"{metric_key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        row[f"{metric_key}_ci95"] = float(1.96 * values.std(ddof=1) / math.sqrt(n_obs)) if n_obs > 1 else 0.0

    fit_times = np.asarray(cv_results["fit_time"], dtype=float)
    row["training_time_mean"] = float(fit_times.mean())
    row["training_time_std"] = float(fit_times.std(ddof=1)) if len(fit_times) > 1 else 0.0
    return row


def evaluate_models_by_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    specs: List[ModelSpec],
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    table_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all models on the same fixed five folds of the training set."""
    rows = []
    fold_rows: List[dict] = []
    prediction_rows: List[dict] = []

    for spec in specs:
        pipe = spec.build(y_train)
        cv_results = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv_splits,
            scoring=scoring_dict(),
            return_train_score=False,
            return_estimator=True,
            n_jobs=None,
            error_score="raise",
        )
        rows.append(summarize_cv_results(cv_results, spec.name))
        for fold, ((_, valid), fitted) in enumerate(zip(cv_splits, cv_results["estimator"]), 1):
            predicted = fitted.predict(X_train.iloc[valid])
            prediction_rows.extend({"model": spec.name, "fold": fold, "sample_index": int(X_train.index[position]),
                                    "true_phase": int(y_train.iloc[position]), "predicted_phase": int(pred)}
                                   for position, pred in zip(valid, predicted))
        fold_rows.extend(
            cv_results_to_fold_rows(
                cv_results,
                cv_splits,
                model=spec.name,
                scaling=spec.uses_scaling,
                smote=spec.uses_smote,
            )
        )

    summary = pd.DataFrame(rows).sort_values(
        ["accuracy_mean", "f1_macro_mean", "precision_macro_mean", "recall_macro_mean"],
        ascending=False,
    ).reset_index(drop=True)
    if table_dir is not None:
        pd.DataFrame(prediction_rows).to_csv(table_dir / "cv_model_oof_predictions_training_only.csv", index=False)
    return summary, pd.DataFrame(fold_rows)


def save_figure(fig_path: Path) -> None:
    """Save current matplotlib figure at journal-ready resolution."""
    plt.tight_layout()
    plt.savefig(fig_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()


def plot_model_comparison(cv_summary: pd.DataFrame, fig_path: Path) -> None:
    """Plot 5-fold CV model accuracy with standard deviation error bars."""
    plot_df = cv_summary.copy().sort_values("accuracy_mean", ascending=True)
    plt.figure(figsize=(12, 8))
    plt.barh(plot_df["model"], plot_df["accuracy_mean"], xerr=plot_df["accuracy_std"], alpha=0.85)
    plt.xlabel("Mean accuracy (training-only stratified 5-fold CV)")
    plt.ylabel("Model")
    plt.title("All-feature model comparison using stratified 5-fold CV")
    save_figure(fig_path)


def evaluate_final_model_on_holdout(
    best_spec: ModelSpec,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    fig_dir: Path,
    table_dir: Path,
) -> Tuple[object, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Fit the selected model on training data and evaluate it once on hold-out test data."""
    model = best_spec.build(y_train)
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    y_pred = model.predict(X_test)
    labels = np.sort(pd.concat([y_train, y_test]).unique())

    acc = accuracy_score(y_test, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="macro",
        zero_division=0,
    )

    holdout_summary = pd.DataFrame(
        [
            {
                "selected_model": best_spec.name,
                "accuracy": acc,
                "precision_macro": p_macro,
                "recall_macro": r_macro,
                "f1_macro": f1_macro,
                "training_time_seconds": training_time,
            }
        ]
    )

    classwise = pd.DataFrame(
        classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    ).T.drop(index="accuracy").reset_index().rename(columns={"index": "label"})
    classwise["support"] = classwise["support"].astype(int)
    pd.DataFrame({"sample_index": X_test.index, "true_phase": np.asarray(y_test),
                  "predicted_phase": y_pred}).to_csv(table_dir / "holdout_selected_model_predictions.csv", index=False)

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"Actual_{label}" for label in labels], columns=[f"Pred_{label}" for label in labels])

    holdout_summary.to_csv(table_dir / "holdout_selected_model_summary.csv", index=False)
    classwise.to_csv(table_dir / "holdout_selected_model_classwise_report.csv", index=False)
    cm_df.to_csv(table_dir / "holdout_selected_model_confusion_matrix_counts.csv")
    classwise.to_csv(table_dir / "holdout_classwise_metrics.csv", index=False)
    cm_df.to_csv(table_dir / "holdout_confusion_matrix.csv")

    plt.figure(figsize=(7, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Selected original model: fixed internal holdout")
    plt.xlabel("Predicted recorded class")
    plt.ylabel("Actual recorded class")
    plt.xticks(np.arange(len(labels)), labels)
    plt.yticks(np.arange(len(labels)), labels)
    plt.colorbar(label="Count")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i,j] < cm.max()/2 else "black")
    save_figure(fig_dir / "holdout_selected_model_confusion_matrix.png")

    return model, holdout_summary, classwise, cm_df, y_pred

def bootstrap_holdout_ci(
    y_true: pd.Series,
    y_pred: np.ndarray,
    table_dir: Path,
    n_bootstrap: int = 5000,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compute stratified bootstrap 95% CI for hold-out metrics."""
    rng = np.random.default_rng(seed)
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    labels = np.array([1, 2, 3])

    idx_by_class = {label: np.where(y_true_arr == label)[0] for label in labels}
    rows = []

    def metric_row(y_t, y_p):
        p, r, f1, _ = precision_recall_fscore_support(
            y_t, y_p, average="macro", labels=labels, zero_division=0
        )
        recalls = recall_score(y_t, y_p, average=None, labels=labels, zero_division=0)
        return {
            "accuracy": accuracy_score(y_t, y_p),
            "precision_macro": p,
            "recall_macro": r,
            "f1_macro": f1,
            "phase1_recall": recalls[0],
            "phase2_recall": recalls[1],
            "phase3_recall": recalls[2],
        }

    point = metric_row(y_true_arr, y_pred_arr)

    for _ in range(n_bootstrap):
        boot_idx = []
        for label, idx in idx_by_class.items():
            boot_idx.extend(rng.choice(idx, size=len(idx), replace=True).tolist())
        boot_idx = np.asarray(boot_idx)
        rows.append(metric_row(y_true_arr[boot_idx], y_pred_arr[boot_idx]))

    boot_df = pd.DataFrame(rows)
    ci_rows = []
    for metric in point:
        ci_rows.append({
            "metric": metric,
            "point_estimate": point[metric],
            "ci95_low": float(np.percentile(boot_df[metric], 2.5)),
            "ci95_high": float(np.percentile(boot_df[metric], 97.5)),
        })

    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(table_dir / "holdout_bootstrap_ci_stratified.csv", index=False)
    return ci_df

def multi_seed_train_test_sensitivity(
    X: pd.DataFrame,
    y: pd.Series,
    table_dir: Path,
    seeds: range = range(1, 51),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate selected models across 50 alternative train-test random seeds.

    This is a reviewer-requested robustness analysis, not a repeat of the
    5-fold model-selection procedure and not a source of model selection.
    """
    rows = []
    labels = np.array([1, 2, 3])

    top_models = [
        ("DecisionTree + scaling + SMOTE", lambda y_train: ModelSpec(
            "DecisionTree + scaling + SMOTE",
            lambda y: DecisionTreeClassifier(
                criterion="gini",
                max_depth=DECISION_TREE_SELECTED_MAX_DEPTH,
                min_samples_split=2,
                random_state=RANDOM_STATE,
            ),
            uses_scaling=True,
            uses_smote=True,
        ).build(y_train)),
        ("KNN + scaling + SMOTE", lambda y_train: ModelSpec(
            "KNN + scaling + SMOTE",
            lambda y: KNeighborsClassifier(n_neighbors=5, metric="minkowski", weights="uniform"),
            uses_scaling=True,
            uses_smote=True,
        ).build(y_train)),
        ("SVM-rbf + scaling + SMOTE", lambda y_train: ModelSpec(
            "SVM-rbf + scaling + SMOTE",
            lambda y: SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
            uses_scaling=True,
            uses_smote=True,
        ).build(y_train)),
    ]

    for seed in seeds:
        X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=seed
        )

        for model_name, builder in top_models:
            model = builder(y_train_s)
            model.fit(X_train_s, y_train_s)
            y_pred_s = model.predict(X_test_s)

            p, r, f1, _ = precision_recall_fscore_support(
                y_test_s, y_pred_s, average="macro", labels=labels, zero_division=0
            )
            recalls = recall_score(
                y_test_s, y_pred_s, average=None, labels=labels, zero_division=0
            )

            rows.append({
                "seed": seed,
                "model": model_name,
                "accuracy": accuracy_score(y_test_s, y_pred_s),
                "precision_macro": p,
                "recall_macro": r,
                "f1_macro": f1,
                "phase1_recall": recalls[0],
                "phase2_recall": recalls[1],
                "phase3_recall": recalls[2],
            })

    raw_df = pd.DataFrame(rows)
    summary_df = raw_df.groupby("model").agg({
        "accuracy": ["mean", "std", "min", "max"],
        "precision_macro": ["mean", "std", "min", "max"],
        "recall_macro": ["mean", "std", "min", "max"],
        "f1_macro": ["mean", "std", "min", "max"],
        "phase1_recall": ["mean", "std", "min", "max"],
        "phase2_recall": ["mean", "std", "min", "max"],
        "phase3_recall": ["mean", "std", "min", "max"],
    }).reset_index()

    summary_df.columns = [
        "_".join([str(c) for c in col if c]).rstrip("_")
        if isinstance(col, tuple) else col
        for col in summary_df.columns
    ]

    raw_df.to_csv(
        table_dir / "train_test_split_sensitivity_50seeds_raw.csv",
        index=False,
    )
    summary_df.to_csv(
        table_dir / "train_test_split_sensitivity_50seeds_summary.csv",
        index=False,
    )
    return raw_df, summary_df


def evaluate_all_models_on_holdout(
    specs: List[ModelSpec],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    fig_dir: Path,
    table_dir: Path,
) -> pd.DataFrame:
    """Evaluate each predefined model on the hold-out test set for descriptive comparison."""
    rows = []
    labels = np.sort(pd.concat([y_train, y_test]).unique())

    for spec in specs:
        model = spec.build(y_train)
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        )

        rows.append(
            {
                "model": spec.name,
                "accuracy": acc,
                "precision_macro": p_macro,
                "recall_macro": r_macro,
                "f1_macro": f1_macro,
                "training_time_seconds": training_time,
            }
        )

        cm = confusion_matrix(y_test, y_pred, labels=labels)
        cm_df = pd.DataFrame(cm, index=[f"Actual_{label}" for label in labels], columns=[f"Pred_{label}" for label in labels])
        cm_df.to_csv(table_dir / f"holdout_confusion_matrix_{safe_filename(spec.name)}.csv")

    holdout_all = pd.DataFrame(rows).sort_values(
        ["accuracy", "f1_macro", "precision_macro", "recall_macro"],
        ascending=False,
    ).reset_index(drop=True)
    holdout_all["evaluation_scope"] = "descriptive_post_hoc_fixed_holdout_original_configurations"
    holdout_all.to_csv(table_dir / "holdout_all_model_summary.csv", index=False)

    plot_holdout_all_model_comparison(holdout_all, fig_dir / "holdout_all_model_comparison.png")
    plot_holdout_all_model_comparison_with_table(holdout_all, fig_dir / "holdout_all_model_comparison_with_table.png")
    return holdout_all


def plot_holdout_all_model_comparison(df: pd.DataFrame, fig_path: Path) -> None:
    """Plot hold-out metrics for all models."""
    plot_df = df.copy().sort_values("accuracy", ascending=True)
    y_pos = np.arange(len(plot_df))
    width = 0.18

    plt.figure(figsize=(14, 8))
    plt.barh(y_pos - 1.5 * width, plot_df["accuracy"], height=width, label="Accuracy")
    plt.barh(y_pos - 0.5 * width, plot_df["precision_macro"], height=width, label="Macro precision")
    plt.barh(y_pos + 0.5 * width, plot_df["recall_macro"], height=width, label="Macro recall")
    plt.barh(y_pos + 1.5 * width, plot_df["f1_macro"], height=width, label="Macro F1-score")
    plt.yticks(y_pos, plot_df["model"])
    plt.xlabel("Metric value on hold-out test set")
    plt.ylabel("Model")
    plt.title("Descriptive post hoc holdout comparison: original configurations")
    plt.legend()
    save_figure(fig_path)


def plot_holdout_all_model_comparison_with_table(df: pd.DataFrame, fig_path: Path) -> None:
    """Plot hold-out metrics with an embedded table."""
    plot_df = df.copy()
    display_df = pd.DataFrame(
        {
            "Model": [f"{i}. {name}" for i, name in enumerate(plot_df["model"], 1)],
            "Accuracy": plot_df["accuracy"].map(lambda x: f"{x:.4f}"),
            "Macro precision": plot_df["precision_macro"].map(lambda x: f"{x:.4f}"),
            "Macro recall": plot_df["recall_macro"].map(lambda x: f"{x:.4f}"),
            "Macro F1-score": plot_df["f1_macro"].map(lambda x: f"{x:.4f}"),
        }
    )

    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, 1, height_ratios=[3.2, 2.2], hspace=0.35)

    ax = fig.add_subplot(grid[0])
    x_pos = np.arange(len(plot_df))
    width = 0.18
    ax.bar(x_pos - 1.5 * width, plot_df["accuracy"], width=width, label="Accuracy")
    ax.bar(x_pos - 0.5 * width, plot_df["precision_macro"], width=width, label="Macro precision")
    ax.bar(x_pos + 0.5 * width, plot_df["recall_macro"], width=width, label="Macro recall")
    ax.bar(x_pos + 1.5 * width, plot_df["f1_macro"], width=width, label="Macro F1-score")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(i) for i in range(1, len(plot_df)+1)])
    ax.set_xlabel("Original configuration (model key in table below)")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Metric value")
    ax.set_title("Descriptive post hoc holdout comparison: original configurations")
    ax.legend()

    ax_table = fig.add_subplot(grid[1])
    ax_table.axis("off")
    table = ax_table.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        loc="center",
        cellLoc="center",
        colWidths=[0.50, 0.125, 0.125, 0.125, 0.125],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)

    plt.savefig(fig_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()


def mi_ranking(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Compute Mutual Information once on the complete training set."""
    scores = mutual_info_classif(X_train, y_train, random_state=RANDOM_STATE)
    ranking = pd.DataFrame(
        {
            "feature": X_train.columns,
            "score": scores,
            "ranking_scope": "once_on_complete_training_set",
            "ranking_fold_count": 0,
        }
    )
    return ranking.sort_values("score", ascending=False).reset_index(drop=True)


def linear_svc_ranking(X_train: pd.DataFrame, y_train: pd.Series, penalty: str) -> pd.DataFrame:
    """Compute a scaled LinearSVC coefficient ranking once on the complete training set."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    if penalty == "l1":
        model = LinearSVC(penalty="l1", dual=False, C=1.0, max_iter=5000, random_state=RANDOM_STATE)
    elif penalty == "l2":
        model = LinearSVC(penalty="l2", dual=True, C=1.0, max_iter=5000, random_state=RANDOM_STATE)
    else:
        raise ValueError("penalty must be 'l1' or 'l2'")

    model.fit(X_scaled, y_train)
    scores = np.mean(np.abs(model.coef_), axis=0)
    ranking = pd.DataFrame(
        {
            "feature": X_train.columns,
            "score": scores,
            "ranking_scope": "once_on_complete_training_set",
            "ranking_fold_count": 0,
        }
    )
    return ranking.sort_values("score", ascending=False).reset_index(drop=True)


def mean_abs_shap_array(shap_values: object, n_features_expected: int) -> np.ndarray:
    """Convert SHAP outputs from different model types into mean absolute feature importance."""
    if isinstance(shap_values, list):
        arr = np.stack([np.asarray(values) for values in shap_values], axis=0)
        importance = np.mean(np.abs(arr), axis=tuple(range(arr.ndim - 1)))
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 2:
            importance = np.mean(np.abs(arr), axis=0)
        elif arr.ndim == 3:
            feature_axis = None
            for axis, size in enumerate(arr.shape):
                if size == n_features_expected:
                    feature_axis = axis
                    break
            if feature_axis is None:
                feature_axis = arr.ndim - 1
            moved = np.moveaxis(arr, feature_axis, -1)
            importance = np.mean(np.abs(moved), axis=tuple(range(moved.ndim - 1)))
        else:
            raise ValueError(f"Unsupported SHAP output shape: {arr.shape}")

    importance = np.asarray(importance).reshape(-1)
    if importance.shape[0] != n_features_expected:
        raise ValueError(
            f"SHAP importance length mismatch: got {importance.shape[0]}, expected {n_features_expected}"
        )
    return importance


def shap_ranking(
    model_spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Optional[pd.DataFrame]:
    """
    Compute SHAP ranking without using the hold-out test set.

    SHAP background samples are taken from training folds. Explained instances are
    validation-fold samples from the training set only. This avoids test-set leakage.
    """
    if not SHAP_AVAILABLE:
        raise ImportError(
            "SHAP is required to reproduce manuscript feature-importance outputs. "
            "Install dependencies using: pip install -r requirements.txt"
        )

    fold_importances: List[np.ndarray] = []

    for fold_idx, (train_idx, valid_idx) in enumerate(cv_splits, start=1):
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        X_fold_valid = X_train.iloc[valid_idx]

        pipe = model_spec.build(y_fold_train)
        pipe.fit(X_fold_train, y_fold_train)

        background = X_fold_train.sample(min(40, len(X_fold_train)), random_state=RANDOM_STATE + fold_idx)
        explained = X_fold_valid.sample(min(20, len(X_fold_valid)), random_state=RANDOM_STATE + fold_idx)

        if "DecisionTree" in model_spec.name:
            transformed_explained = explained
            if "scaler" in pipe.named_steps:
                transformed_explained = pd.DataFrame(
                    pipe.named_steps["scaler"].transform(explained),
                    columns=X_train.columns,
                    index=explained.index,
                )
            classifier = pipe.named_steps["classifier"]
            explainer = shap.TreeExplainer(classifier)
            shap_values = explainer.shap_values(transformed_explained)
        else:
            predict_fn = lambda arr: pipe.predict_proba(pd.DataFrame(arr, columns=X_train.columns))
            explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = explainer.shap_values(explained, nsamples=100, silent=True)

        fold_importances.append(mean_abs_shap_array(shap_values, X_train.shape[1]))

    scores = np.mean(np.vstack(fold_importances), axis=0)
    ranking = pd.DataFrame(
        {
            "feature": X_train.columns,
            "score": scores,
            "ranking_scope": "mean_across_five_fixed_training_validation_folds",
            "ranking_fold_count": len(cv_splits),
        }
    )
    return ranking.sort_values("score", ascending=False).reset_index(drop=True)

def normalize_multiclass_shap_values(
    shap_values: object,
    n_samples: int,
    n_features: int,
    n_classes: int,
) -> np.ndarray:
    """
    Normalize multiclass SHAP outputs to shape:
    (n_samples, n_features, n_classes).

    Supports older SHAP versions that return one array per class
    and newer SHAP versions that return a 3D ndarray.
    """
    if isinstance(shap_values, list):
        if len(shap_values) != n_classes:
            raise ValueError(
                f"Unexpected SHAP class count: got {len(shap_values)}, "
                f"expected {n_classes}."
            )

        arrays = [
            np.asarray(values, dtype=float)
            for values in shap_values
        ]

        for class_idx, arr in enumerate(arrays):
            if arr.shape != (n_samples, n_features):
                raise ValueError(
                    f"Unexpected SHAP shape for class {class_idx}: "
                    f"{arr.shape}; expected {(n_samples, n_features)}."
                )

        return np.stack(arrays, axis=-1)

    arr = np.asarray(shap_values, dtype=float)

    if arr.ndim == 2:
        if n_classes != 1 or arr.shape != (n_samples, n_features):
            raise ValueError(
                f"Unsupported 2D SHAP output shape {arr.shape} "
                f"for {n_classes} classes."
            )

        return arr[:, :, np.newaxis]

    if arr.ndim != 3:
        raise ValueError(
            f"Unsupported SHAP output shape: {arr.shape}"
        )

    # Newer SHAP:
    # (n_samples, n_features, n_classes)
    if arr.shape == (
        n_samples,
        n_features,
        n_classes,
    ):
        return arr

    # Older/alternative arrangement:
    # (n_classes, n_samples, n_features)
    if arr.shape == (
        n_classes,
        n_samples,
        n_features,
    ):
        return np.transpose(arr, (1, 2, 0))

    # Alternative arrangement:
    # (n_samples, n_classes, n_features)
    if arr.shape == (
        n_samples,
        n_classes,
        n_features,
    ):
        return np.transpose(arr, (0, 2, 1))

    raise ValueError(
        "Could not normalize multiclass SHAP output. "
        f"Got shape {arr.shape}."
    )


def shap_dependence_hlb_oof(
    model_spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    table_dir: Path,
    figure_dir: Path,
) -> pd.DataFrame:
    """
    Generate out-of-fold SHAP dependence data and class-specific
    dependence plots for Surfactant HLB.

    Every training observation is explained only when it belongs to
    the validation fold. StandardScaler and SMOTE are fitted only on
    the corresponding training fold.

    The independent hold-out test set is never used.

    Outputs:
        outputs/tables/shap_dependence_hlb_oof_values.csv

        outputs/figures/shap_dependence_hlb_phase1.png
        outputs/figures/shap_dependence_hlb_phase2.png
        outputs/figures/shap_dependence_hlb_phase3.png
    """

    if not SHAP_AVAILABLE:
        raise ImportError(
            "SHAP is required to generate HLB dependence plots. "
            "Install dependencies using: "
            "pip install -r requirements.txt"
        )

    if "DecisionTree" not in model_spec.name:
        raise ValueError(
            "The HLB dependence analysis is intended for "
            "the Decision Tree configuration."
        )

    hlb_feature = "Surfactant (HLB)"

    if hlb_feature not in X_train.columns:
        raise ValueError(
            f"Required HLB feature not found: {hlb_feature}"
        )

    hlb_feature_idx = X_train.columns.get_loc(
        hlb_feature
    )

    rows: List[dict] = []

    # ==========================================================
    # Out-of-fold SHAP
    # ==========================================================
    for fold_idx, (train_idx, valid_idx) in enumerate(
        cv_splits,
        start=1,
    ):

        X_fold_train = X_train.iloc[
            train_idx
        ].copy()

        y_fold_train = y_train.iloc[
            train_idx
        ].copy()

        X_fold_valid = X_train.iloc[
            valid_idx
        ].copy()

        y_fold_valid = y_train.iloc[
            valid_idx
        ].copy()

        # Build exactly the same model pipeline used in the workflow.
        pipe = model_spec.build(
            y_fold_train
        )

        pipe.fit(
            X_fold_train,
            y_fold_train,
        )

        # ------------------------------------------------------
        # TreeExplainer must receive the same transformed
        # feature space that reaches the fitted Decision Tree.
        # ------------------------------------------------------
        if "scaler" in pipe.named_steps:

            X_valid_model_space = pd.DataFrame(
                pipe.named_steps[
                    "scaler"
                ].transform(
                    X_fold_valid
                ),
                columns=X_train.columns,
                index=X_fold_valid.index,
            )

        else:

            X_valid_model_space = (
                X_fold_valid.copy()
            )

        classifier = pipe.named_steps[
            "classifier"
        ]

        if not isinstance(
            classifier,
            DecisionTreeClassifier,
        ):
            raise TypeError(
                "The selected SHAP dependence model "
                "is not a DecisionTreeClassifier."
            )

        # ------------------------------------------------------
        # SHAP values from validation observations only.
        # ------------------------------------------------------
        explainer = shap.TreeExplainer(
            classifier
        )

        shap_values = explainer.shap_values(
            X_valid_model_space
        )

        classes = np.asarray(
            classifier.classes_
        )

        shap_cube = normalize_multiclass_shap_values(
            shap_values=shap_values,
            n_samples=len(
                X_fold_valid
            ),
            n_features=X_train.shape[1],
            n_classes=len(classes),
        )

        class_to_axis = {
            int(class_label): class_axis
            for class_axis, class_label
            in enumerate(classes)
        }

        missing_classes = [
            phase
            for phase in (1, 2, 3)
            if phase not in class_to_axis
        ]

        if missing_classes:
            raise ValueError(
                f"Fold {fold_idx} classifier is missing "
                f"expected class(es): {missing_classes}"
            )

        # ------------------------------------------------------
        # Save original HLB value + class-specific SHAP value.
        # ------------------------------------------------------
        for local_idx, sample_index in enumerate(
            X_fold_valid.index
        ):

            rows.append(
                {
                    "fold": fold_idx,

                    "sample_index":
                        int(sample_index),

                    "true_phase":
                        int(
                            y_fold_valid.loc[
                                sample_index
                            ]
                        ),

                    "surfactant_hlb":
                        float(
                            X_fold_valid.loc[
                                sample_index,
                                hlb_feature,
                            ]
                        ),

                    "shap_phase_1":
                        float(
                            shap_cube[
                                local_idx,
                                hlb_feature_idx,
                                class_to_axis[1],
                            ]
                        ),

                    "shap_phase_2":
                        float(
                            shap_cube[
                                local_idx,
                                hlb_feature_idx,
                                class_to_axis[2],
                            ]
                        ),

                    "shap_phase_3":
                        float(
                            shap_cube[
                                local_idx,
                                hlb_feature_idx,
                                class_to_axis[3],
                            ]
                        ),
                }
            )

    # ==========================================================
    # Combine all five validation folds.
    # ==========================================================
    dependence_df = (
        pd.DataFrame(rows)
        .sort_values(
            [
                "fold",
                "sample_index",
            ]
        )
        .reset_index(drop=True)
    )

    # Every training observation must appear exactly once.
    if len(dependence_df) != len(X_train):
        raise RuntimeError(
            "OOF SHAP coverage mismatch: "
            f"generated {len(dependence_df)} rows "
            f"for {len(X_train)} training observations."
        )

    if dependence_df[
        "sample_index"
    ].duplicated().any():
        raise RuntimeError(
            "OOF SHAP dependence data contain "
            "duplicate sample indices."
        )

    # ==========================================================
    # SAVE CSV
    # ==========================================================
    dependence_df.to_csv(
        table_dir
        / "shap_dependence_hlb_oof_values.csv",
        index=False,
    )

    from reviewer_revision_analysis import plot_hlb_levels
    plot_hlb_levels(dependence_df, table_dir, figure_dir, dpi=FIGURE_DPI)
    return dependence_df

def plot_feature_ranking(ranking_df: pd.DataFrame, title: str, fig_path: Path) -> None:
    """Plot the top feature ranking."""
    top = ranking_df.head(TOP_K_FEATURES).iloc[::-1]
    plt.figure(figsize=(9, 5.5))
    plt.barh(top["feature"], top["score"], alpha=0.85)
    plt.xlabel("Importance score")
    plt.title(title)
    save_figure(fig_path)


def evaluate_feature_subsets_by_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_rankings: Dict[str, pd.DataFrame],
    specs: List[ModelSpec],
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate every fixed top-k subset on the same five folds.

    Rankings are created before this evaluation. Consequently, these subset
    comparisons are training-only but non-nested and are reported as descriptive
    analyses; they do not select the final full-feature model.
    """
    rows = []
    fold_rows: List[dict] = []
    for ranking_name, ranking_df in feature_rankings.items():
        selected_features = ranking_df["feature"].head(TOP_K_FEATURES).tolist()
        X_subset = X_train[selected_features].copy()
        ranking_scope = str(ranking_df["ranking_scope"].iloc[0])

        for spec in specs:
            pipe = spec.build(y_train)
            cv_results = cross_validate(
                pipe,
                X_subset,
                y_train,
                cv=cv_splits,
                scoring=scoring_dict(),
                return_train_score=False,
                n_jobs=None,
                error_score="raise",
            )
            row = summarize_cv_results(cv_results, spec.name)
            row["feature_method"] = ranking_name
            row["selected_features"] = "; ".join(selected_features)
            row["ranking_scope"] = ranking_scope
            row["evaluation_scope"] = "training_only_non_nested_fixed_5fold"
            rows.append(row)
            fold_rows.extend(
                cv_results_to_fold_rows(
                    cv_results,
                    cv_splits,
                    feature_method=ranking_name,
                    selected_features="; ".join(selected_features),
                    ranking_scope=ranking_scope,
                    evaluation_scope="training_only_non_nested_fixed_5fold",
                    model=spec.name,
                    scaling=spec.uses_scaling,
                    smote=spec.uses_smote,
                )
            )

    summary = pd.DataFrame(rows).sort_values(
        [
            "accuracy_mean",
            "f1_macro_mean",
            "precision_macro_mean",
            "recall_macro_mean",
            "feature_method",
            "model",
        ],
        ascending=[False, False, False, False, True, True],
    ).reset_index(drop=True)
    return summary, pd.DataFrame(fold_rows)


def evaluate_feature_subsets_on_holdout(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_rankings: Dict[str, pd.DataFrame],
    specs: List[ModelSpec],
) -> pd.DataFrame:
    """Evaluate top-k feature subsets on hold-out data for descriptive reporting only."""
    rows = []

    for ranking_name, ranking_df in feature_rankings.items():
        selected_features = ranking_df["feature"].head(TOP_K_FEATURES).tolist()
        X_train_subset = X_train[selected_features].copy()
        X_test_subset = X_test[selected_features].copy()

        for spec in specs:
            pipe = spec.build(y_train)
            start_time = time.time()
            pipe.fit(X_train_subset, y_train)
            training_time = time.time() - start_time
            y_pred = pipe.predict(X_test_subset)

            acc = accuracy_score(y_test, y_pred)
            p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
                y_test,
                y_pred,
                average="macro",
                zero_division=0,
            )

            rows.append(
                {
                    "feature_method": ranking_name,
                    "evaluation_scope": "descriptive_post_hoc_fixed_holdout_top_six; not model selection",
                    "selected_features": "; ".join(selected_features),
                    "model": spec.name,
                    "accuracy": acc,
                    "precision_macro": p_macro,
                    "recall_macro": r_macro,
                    "f1_macro": f1_macro,
                    "training_time_seconds": training_time,
                }
            )

    return pd.DataFrame(rows).sort_values(
        ["feature_method", "accuracy", "f1_macro", "precision_macro", "recall_macro"],
        ascending=[True, False, False, False, False],
    ).reset_index(drop=True)

def smote_in_original_units(
    X_fold: pd.DataFrame,
    y_fold: pd.Series,
    use_scaling: bool,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Reproduce one SMOTE pipeline and return values in original units.

    When ``use_scaling`` is true, StandardScaler is fitted only on the current
    training fold, SMOTE is applied in scaled space, and values are inverse-
    transformed solely for transparent reporting. When it is false, SMOTE is
    applied directly in the original raw feature space, exactly matching the
    requested no-scaling SVM baseline.
    """
    if use_scaling:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_fold)
        X_res_scaled, y_res = make_smote(y_fold).fit_resample(X_scaled, y_fold)
        X_res = pd.DataFrame(
            scaler.inverse_transform(X_res_scaled),
            columns=X_fold.columns,
        )
    else:
        X_res_raw, y_res = make_smote(y_fold).fit_resample(X_fold, y_fold)
        X_res = pd.DataFrame(X_res_raw, columns=X_fold.columns)

    # Preserve the original observations exactly instead of retaining harmless
    # inverse-transform floating-point noise.
    X_res.iloc[: len(X_fold), :] = X_fold.to_numpy()
    X_res = X_res.mask(np.isclose(X_res, 0.0, atol=1e-12), 0.0).round(12)
    X_synthetic = X_res.iloc[len(X_fold) :].reset_index(drop=True)
    return X_res, pd.Series(y_res, name=y_fold.name), X_synthetic


def summarize_smote_fold_distributions(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    table_dir: Path,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Report class distributions and feature ranges produced by fold-specific SMOTE.

    Feature ranges are audited for both SMOTE pipelines used in this workflow:
    raw features -> SMOTE for the matched SVM baseline and StandardScaler ->
    SMOTE for the scaled models. Scaled values are inverse-transformed to the
    original measurement units for interpretation.
    """
    class_rows = []
    feature_rows = []
    smote_configurations = [
        ("no_scaling_then_smote", False),
        ("standard_scaler_then_smote_inverse_transformed", True),
    ]
    for fold_id, (train_idx, _) in enumerate(cv_splits, start=1):
        X_fold = X_train.iloc[train_idx].copy()
        y_fold = y_train.iloc[train_idx].copy()
        before = y_fold.value_counts().sort_index().to_dict()

        X_res_primary, y_res_primary, X_synthetic_primary = smote_in_original_units(
            X_fold,
            y_fold,
            use_scaling=True,
        )
        after = y_res_primary.value_counts().sort_index().to_dict()

        class_rows.append({
            "fold": fold_id,
            "before_phase_1": before.get(1, 0),
            "before_phase_2": before.get(2, 0),
            "before_phase_3": before.get(3, 0),
            "after_phase_1": after.get(1, 0),
            "after_phase_2": after.get(2, 0),
            "after_phase_3": after.get(3, 0),
            "synthetic_samples_added": int(len(X_synthetic_primary)),
        })

        for smote_pipeline, use_scaling in smote_configurations:
            X_res, _, X_synthetic = smote_in_original_units(
                X_fold,
                y_fold,
                use_scaling=use_scaling,
            )
            for feature in FEATURE_COLUMNS:
                original_min = float(X_fold[feature].min())
                original_max = float(X_fold[feature].max())
                post_smote_min = float(X_res[feature].min())
                post_smote_max = float(X_res[feature].max())
                synthetic_min = float(X_synthetic[feature].min())
                synthetic_max = float(X_synthetic[feature].max())
                tolerance = 1e-9 * max(1.0, abs(original_min), abs(original_max))
                below_count = int(
                    (X_synthetic[feature] < original_min - tolerance).sum()
                )
                above_count = int(
                    (X_synthetic[feature] > original_max + tolerance).sum()
                )

                feature_rows.append({
                    "smote_pipeline": smote_pipeline,
                    "scaling_before_smote": use_scaling,
                    "fold": fold_id,
                    "feature": feature,
                    "original_min": original_min,
                    "original_max": original_max,
                    "post_smote_min": post_smote_min,
                    "post_smote_max": post_smote_max,
                    "synthetic_only_min": synthetic_min,
                    "synthetic_only_max": synthetic_max,
                    "synthetic_values_checked": int(len(X_synthetic)),
                    "below_original_fold_min_count": below_count,
                    "above_original_fold_max_count": above_count,
                    "out_of_original_fold_range_count": below_count + above_count,
                })

    fold_df = pd.DataFrame(class_rows)
    feature_fold_df = pd.DataFrame(feature_rows)

    class_summary_rows = []
    for phase in [1, 2, 3]:
        class_summary_rows.append({
            "class": f"Phase {phase}",
            "before_mean": fold_df[f"before_phase_{phase}"].mean(),
            "before_min": fold_df[f"before_phase_{phase}"].min(),
            "before_max": fold_df[f"before_phase_{phase}"].max(),
            "after_mean": fold_df[f"after_phase_{phase}"].mean(),
            "after_min": fold_df[f"after_phase_{phase}"].min(),
            "after_max": fold_df[f"after_phase_{phase}"].max(),
        })
    class_summary_df = pd.DataFrame(class_summary_rows)

    feature_summary_rows = []
    for (smote_pipeline, scaling_before_smote, feature), group in feature_fold_df.groupby(
        ["smote_pipeline", "scaling_before_smote", "feature"],
        sort=False,
    ):
        out_of_range_count = int(group["out_of_original_fold_range_count"].sum())
        feature_summary_rows.append({
            "smote_pipeline": smote_pipeline,
            "scaling_before_smote": bool(scaling_before_smote),
            "feature": feature,
            "original_training_fold_min": float(group["original_min"].min()),
            "original_training_fold_max": float(group["original_max"].max()),
            "post_smote_fold_min": float(group["post_smote_min"].min()),
            "post_smote_fold_max": float(group["post_smote_max"].max()),
            "synthetic_only_min": float(group["synthetic_only_min"].min()),
            "synthetic_only_max": float(group["synthetic_only_max"].max()),
            "synthetic_values_checked": int(group["synthetic_values_checked"].sum()),
            "below_original_fold_min_count": int(group["below_original_fold_min_count"].sum()),
            "above_original_fold_max_count": int(group["above_original_fold_max_count"].sum()),
            "out_of_original_fold_range_count": out_of_range_count,
            "folds_with_out_of_range_values": int(
                (group["out_of_original_fold_range_count"] > 0).sum()
            ),
            "within_original_fold_min_max": bool(out_of_range_count == 0),
        })
    feature_summary_df = pd.DataFrame(feature_summary_rows)

    full_training_rows = []
    for smote_pipeline, use_scaling in smote_configurations:
        X_res_full, _, X_synthetic_full = smote_in_original_units(
            X_train,
            y_train,
            use_scaling=use_scaling,
        )
        for feature in FEATURE_COLUMNS:
            original_min = float(X_train[feature].min())
            original_max = float(X_train[feature].max())
            tolerance = 1e-9 * max(1.0, abs(original_min), abs(original_max))
            below_count = int(
                (X_synthetic_full[feature] < original_min - tolerance).sum()
            )
            above_count = int(
                (X_synthetic_full[feature] > original_max + tolerance).sum()
            )
            full_training_rows.append({
                "smote_pipeline": smote_pipeline,
                "scaling_before_smote": use_scaling,
                "feature": feature,
                "original_training_min": original_min,
                "original_training_max": original_max,
                "post_smote_min": float(X_res_full[feature].min()),
                "post_smote_max": float(X_res_full[feature].max()),
                "synthetic_only_min": float(X_synthetic_full[feature].min()),
                "synthetic_only_max": float(X_synthetic_full[feature].max()),
                "synthetic_values_checked": int(len(X_synthetic_full)),
                "below_original_training_min_count": below_count,
                "above_original_training_max_count": above_count,
                "out_of_original_training_range_count": below_count + above_count,
                "within_original_training_min_max": bool(
                    (below_count + above_count) == 0
                ),
            })
    full_training_range_df = pd.DataFrame(full_training_rows)

    fold_df.to_csv(table_dir / "smote_fold_distributions.csv", index=False)
    class_summary_df.to_csv(
        table_dir / "smote_fold_distribution_summary.csv",
        index=False,
    )
    feature_fold_df.to_csv(
        table_dir / "smote_feature_ranges_5folds.csv",
        index=False,
    )
    feature_summary_df.to_csv(
        table_dir / "smote_feature_range_summary.csv",
        index=False,
    )
    full_training_range_df.to_csv(
        table_dir / "smote_feature_ranges_full_training.csv",
        index=False,
    )
    return (
        fold_df,
        class_summary_df,
        feature_fold_df,
        feature_summary_df,
        full_training_range_df,
    )


def smote_sensitivity_analysis(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    table_dir: Path,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare matched with/without-SMOTE configurations on identical folds.

    The requested primary baseline comparison holds the SVM-linear estimator,
    hyperparameters, lack of scaling, folds, and seed fixed; only SMOTE changes.
    Additional scaled comparisons are retained as descriptive sensitivity
    analyses for the other model families.
    """
    rows = []
    fold_rows: List[dict] = []
    labels = np.array([1, 2, 3])

    base_models = [
        ("SVM-linear", lambda: SVC(kernel="linear", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE)),
        ("SVM-rbf", lambda: SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE)),
        ("SVM-poly", lambda: SVC(kernel="poly", C=1.0, gamma="scale", degree=3, probability=True, random_state=RANDOM_STATE)),
        ("SVM-sigmoid", lambda: SVC(kernel="sigmoid", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE)),
        ("KNN", lambda: KNeighborsClassifier(n_neighbors=5, metric="minkowski", weights="uniform")),
        ("GaussianNB", lambda: GaussianNB(var_smoothing=1e-9)),
        ("DecisionTree", lambda: DecisionTreeClassifier(criterion="gini", max_depth=DECISION_TREE_SELECTED_MAX_DEPTH, min_samples_split=2, random_state=RANDOM_STATE)),
    ]

    configurations = [
        {
            "model": "SVM-linear",
            "estimator_factory": base_models[0][1],
            "use_scaling": False,
            "use_smote": use_smote,
            "analysis_role": "primary_matched_baseline",
        }
        for use_smote in [False, True]
    ]
    configurations.extend(
        {
            "model": model_name,
            "estimator_factory": estimator_factory,
            "use_scaling": True,
            "use_smote": use_smote,
            "analysis_role": "additional_scaled_sensitivity",
        }
        for model_name, estimator_factory in base_models
        for use_smote in [False, True]
    )

    for config in configurations:
        model_name = str(config["model"])
        estimator_factory = config["estimator_factory"]
        use_scaling = bool(config["use_scaling"])
        use_smote = bool(config["use_smote"])
        steps: List[Tuple[str, object]] = []
        if use_scaling:
            steps.append(("scaler", StandardScaler()))
        if use_smote:
            steps.append(("smote", make_smote(y_train)))
        steps.append(("classifier", estimator_factory()))

        pipe = ImbPipeline(steps) if use_smote else Pipeline(steps)

        cv_results = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv_splits,
            scoring=scoring_dict(),
            n_jobs=None,
            error_score="raise",
        )

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        p, r, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", labels=labels, zero_division=0
        )
        recalls = recall_score(
            y_test, y_pred, average=None, labels=labels, zero_division=0
        )

        condition = (
            f"{model_name} ({'with' if use_scaling else 'no'} scaling, "
            f"{'with' if use_smote else 'no'} SMOTE)"
        )
        row = {
            "model": model_name,
            "scaling": use_scaling,
            "smote": use_smote,
            "condition": condition,
            "analysis_role": config["analysis_role"],
            "cv_folds": len(cv_splits),
            "accuracy_cv_mean": float(cv_results["test_accuracy"].mean()),
            "accuracy_cv_std": float(cv_results["test_accuracy"].std(ddof=1)),
            "precision_macro_cv_mean": float(cv_results["test_precision_macro"].mean()),
            "precision_macro_cv_std": float(cv_results["test_precision_macro"].std(ddof=1)),
            "recall_macro_cv_mean": float(cv_results["test_recall_macro"].mean()),
            "recall_macro_cv_std": float(cv_results["test_recall_macro"].std(ddof=1)),
            "f1_macro_cv_mean": float(cv_results["test_f1_macro"].mean()),
            "f1_macro_cv_std": float(cv_results["test_f1_macro"].std(ddof=1)),
            "holdout_accuracy": accuracy_score(y_test, y_pred),
            "holdout_precision_macro": p,
            "holdout_recall_macro": r,
            "holdout_f1_macro": f1,
            "holdout_phase1_recall": recalls[0],
            "holdout_phase2_recall": recalls[1],
            "holdout_phase3_recall": recalls[2],
        }
        rows.append(row)
        fold_rows.extend(
            cv_results_to_fold_rows(
                cv_results,
                cv_splits,
                model=model_name,
                scaling=use_scaling,
                smote=use_smote,
                condition=condition,
                analysis_role=config["analysis_role"],
            )
        )

    out = pd.DataFrame(rows).sort_values(
        ["analysis_role", "model", "scaling", "smote"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)
    fold_df = pd.DataFrame(fold_rows)
    out.to_csv(table_dir / "smote_sensitivity_with_without.csv", index=False)
    fold_df.to_csv(
        table_dir / "smote_sensitivity_with_without_fold_results.csv",
        index=False,
    )

    # Exact baseline requested for the manuscript: no scaling in either row;
    # the only changed factor is whether SMOTE is present.
    primary = (
        out[out["analysis_role"] == "primary_matched_baseline"]
        .copy()
        .sort_values("smote")
        .reset_index(drop=True)
    )
    if len(primary) == 2:
        control = primary.loc[primary["smote"] == False].iloc[0]  # noqa: E712
        for metric in [
            "accuracy_cv_mean",
            "precision_macro_cv_mean",
            "recall_macro_cv_mean",
            "f1_macro_cv_mean",
            "holdout_accuracy",
            "holdout_precision_macro",
            "holdout_recall_macro",
            "holdout_f1_macro",
        ]:
            primary[f"{metric}_difference_vs_no_smote"] = (
                primary[metric] - float(control[metric])
            )
        primary.insert(
            0,
            "comparison_model",
            "SVM-linear; no scaling in either condition",
        )
        primary.to_csv(
            table_dir / "baseline_svm_linear_no_scaling_with_without_smote.csv",
            index=False,
        )
        fold_df[
            fold_df["analysis_role"] == "primary_matched_baseline"
        ].to_csv(
            table_dir
            / "baseline_svm_linear_no_scaling_with_without_smote_fold_results.csv",
            index=False,
        )
    return out, primary


def write_smote_reviewer_snippet(
    smote_sensitivity_df: pd.DataFrame,
    class_summary_df: pd.DataFrame,
    feature_range_summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Write manuscript-ready SMOTE control and feature-range reporting text."""
    primary = smote_sensitivity_df[
        smote_sensitivity_df["analysis_role"] == "primary_matched_baseline"
    ].copy()
    without_smote = primary[primary["smote"] == False].iloc[0]  # noqa: E712
    with_smote = primary[primary["smote"] == True].iloc[0]  # noqa: E712

    before = {
        row["class"]: float(row["before_mean"])
        for _, row in class_summary_df.iterrows()
    }
    after = {
        row["class"]: float(row["after_mean"])
        for _, row in class_summary_df.iterrows()
    }
    checked_samples_by_pipeline = (
        feature_range_summary_df.groupby("smote_pipeline")[
            "synthetic_values_checked"
        ]
        .min()
        .astype(int)
        .to_dict()
    )
    total_synthetic_operations = int(sum(checked_samples_by_pipeline.values()))
    total_feature_values = total_synthetic_operations * len(FEATURE_COLUMNS)
    total_out_of_range = int(
        feature_range_summary_df["out_of_original_fold_range_count"].sum()
    )

    lines = [
        "SMOTE REVIEWER-RESPONSE NUMBERS AND TEXT",
        "========================================",
        "",
        (
            f"Evaluation protocol: one stratified {N_SPLITS}-fold "
            f"cross-validation run ({N_SPLITS} validation results per "
            "configuration) on the training set only; no CV repeats were used."
        ),
        (
            "Average class distribution in the CV training folds before SMOTE: "
            f"{before['Phase 1']:.1f} Phase 1, {before['Phase 2']:.1f} Phase 2, "
            f"and {before['Phase 3']:.1f} Phase 3."
        ),
        (
            "Average class distribution after fold-specific SMOTE: "
            f"{after['Phase 1']:.1f} samples for each class."
        ),
        "",
        "Matched SVM-linear comparison (no scaling in either condition):",
        (
            "Without SMOTE (control baseline): "
            f"CV accuracy = {without_smote['accuracy_cv_mean']:.4f} ± "
            f"{without_smote['accuracy_cv_std']:.4f}; "
            f"CV macro F1 = {without_smote['f1_macro_cv_mean']:.4f} ± "
            f"{without_smote['f1_macro_cv_std']:.4f}; "
            f"hold-out accuracy = {without_smote['holdout_accuracy']:.4f}; "
            f"hold-out macro F1 = {without_smote['holdout_f1_macro']:.4f}."
        ),
        (
            "With SMOTE: "
            f"CV accuracy = {with_smote['accuracy_cv_mean']:.4f} ± "
            f"{with_smote['accuracy_cv_std']:.4f}; "
            f"CV macro F1 = {with_smote['f1_macro_cv_mean']:.4f} ± "
            f"{with_smote['f1_macro_cv_std']:.4f}; "
            f"hold-out accuracy = {with_smote['holdout_accuracy']:.4f}; "
            f"hold-out macro F1 = {with_smote['holdout_f1_macro']:.4f}."
        ),
        "",
        "Feature ranges after fold-specific SMOTE in the two actual SMOTE "
        "spaces (scaled results are inverse-transformed to original units):",
    ]

    for smote_pipeline, pipeline_df in feature_range_summary_df.groupby(
        "smote_pipeline",
        sort=False,
    ):
        lines.append(f"{smote_pipeline}:")
        for _, row in pipeline_df.iterrows():
            lines.append(
                f"- {row['feature']}: post-SMOTE "
                f"{row['post_smote_fold_min']:.6g} to "
                f"{row['post_smote_fold_max']:.6g}; synthetic-only "
                f"{row['synthetic_only_min']:.6g} to "
                f"{row['synthetic_only_max']:.6g}."
            )

    lines.extend([
        "",
        (
            f"Across the {N_SPLITS} CV training folds, the two audited SMOTE "
            f"pipelines generated {total_synthetic_operations} synthetic "
            f"sample-operations in total ({total_feature_values} scalar feature "
            f"values); "
            f"{total_out_of_range} values fell outside the corresponding "
            "original training-fold minimum-maximum range."
        ),
        (
            "Suggested caution: remaining within a univariate minimum-maximum "
            "range does not demonstrate chemical feasibility or preservation of "
            "joint formulation constraints. SMOTE samples are mathematical "
            "interpolations used only for model fitting and were never added to "
            "validation folds or the independent hold-out set."
        ),
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def decision_tree_pruning_sensitivity(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    table_dir: Path,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Save complete fold-level and hold-out results for unrestricted and
    depth-limited Decision Trees.

    Both variants use the same StandardScaler -> SMOTE pipeline, the same five
    folds, and the same random seed. The only Decision Tree hyperparameter
    changed in this comparison is max_depth.
    """
    rows = []
    fold_rows: List[dict] = []
    configs = [
        ("unrestricted_max_depth_None", None),
        ("depth_limited_max_depth_10", 10),
    ]

    for label, depth in configs:
        pipe = ImbPipeline(steps=[
            ("scaler", StandardScaler()),
            ("smote", make_smote(y_train)),
            ("classifier", DecisionTreeClassifier(
                criterion="gini",
                max_depth=depth,
                min_samples_split=2,
                random_state=RANDOM_STATE,
            )),
        ])

        cv_results = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv_splits,
            scoring=scoring_dict(),
            return_train_score=False,
            return_estimator=True,
            error_score="raise",
        )

        current_fold_rows = cv_results_to_fold_rows(
            cv_results,
            cv_splits,
            tree_variant=label,
            scaling=True,
            smote=True,
        )
        for fold_row, fitted_fold_pipeline in zip(
            current_fold_rows,
            cv_results["estimator"],
        ):
            fitted_fold_tree = fitted_fold_pipeline.named_steps["classifier"]
            fitted_fold_tree_object = fitted_fold_tree.tree_
            fold_leaf_indices = np.where(
                fitted_fold_tree_object.children_left
                == fitted_fold_tree_object.children_right
            )[0]
            fold_row["tree_depth"] = int(fitted_fold_tree.get_depth())
            fold_row["n_leaves"] = int(fitted_fold_tree.get_n_leaves())
            fold_row["minimum_leaf_size"] = int(
                fitted_fold_tree_object.n_node_samples[fold_leaf_indices].min()
            )
            fold_rows.append(fold_row)

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )

        clf = pipe.named_steps["classifier"]
        structure_summary = summarize_decision_tree_structure(
            pipe,
            table_dir,
            prefix=f"decision_tree_{label}_full_training",
        ).iloc[0]
        labels = np.sort(pd.concat([y_train, y_test]).unique())
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        pd.DataFrame(
            cm,
            index=[f"Actual_{value}" for value in labels],
            columns=[f"Pred_{value}" for value in labels],
        ).to_csv(
            table_dir / f"decision_tree_{label}_holdout_confusion_matrix.csv"
        )
        pd.DataFrame(
            classification_report(
                y_test,
                y_pred,
                labels=labels,
                output_dict=True,
                zero_division=0,
            )
        ).T.drop(index="accuracy").reset_index().rename(columns={"index": "label"}).to_csv(
            table_dir / f"decision_tree_{label}_holdout_classwise_metrics.csv",
            index=False,
        )
        rows.append({
            "model": label,
            "tree_depth": int(clf.get_depth()),
            "n_leaves": int(clf.get_n_leaves()),
            "minimum_leaf_size": int(structure_summary["minimum_leaf_size"]),
            "cv_accuracy_mean": cv_results["test_accuracy"].mean(),
            "cv_accuracy_std": cv_results["test_accuracy"].std(ddof=1),
            "cv_precision_macro_mean": cv_results["test_precision_macro"].mean(),
            "cv_precision_macro_std": cv_results["test_precision_macro"].std(ddof=1),
            "cv_recall_macro_mean": cv_results["test_recall_macro"].mean(),
            "cv_recall_macro_std": cv_results["test_recall_macro"].std(ddof=1),
            "cv_f1_macro_mean": cv_results["test_f1_macro"].mean(),
            "cv_f1_macro_std": cv_results["test_f1_macro"].std(ddof=1),
            "holdout_accuracy": accuracy_score(y_test, y_pred),
            "holdout_precision_macro": p,
            "holdout_recall_macro": r,
            "holdout_f1_macro": f1,
        })

    out = pd.DataFrame(rows)
    out.to_csv(table_dir / "decision_tree_pruning_sensitivity.csv", index=False)
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(
        table_dir / "decision_tree_pruning_cv_fold_results.csv",
        index=False,
    )
    return out, fold_df

def decision_tree_max_depth_sensitivity(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    table_dir: Path,
    figure_dir: Path,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """
    Evaluate Decision Tree maximum-depth sensitivity using training data only.

    StandardScaler, fold-specific SMOTE, min_samples_split,
    cross-validation folds, and random state are kept fixed.
    Only max_depth is varied.
    """

    rows = []

    for depth in DECISION_TREE_MAX_DEPTH_GRID:

        pipe = ImbPipeline(steps=[
            ("scaler", StandardScaler()),
            ("smote", make_smote(y_train)),
            ("classifier", DecisionTreeClassifier(
                criterion="gini",
                max_depth=depth,
                min_samples_split=2,
                random_state=RANDOM_STATE,
            )),
        ])

        cv_results = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv_splits,
            scoring=scoring_dict(),
            return_train_score=True,
            error_score="raise",
        )

        # Fit only on complete training partition to report
        # the resulting effective tree structure.
        pipe.fit(X_train, y_train)
        clf = pipe.named_steps["classifier"]

        rows.append({
            "max_depth": "None" if depth is None else depth,

            "train_accuracy_mean":
                cv_results["train_accuracy"].mean(),

            "train_accuracy_std":
                cv_results["train_accuracy"].std(ddof=1),

            "validation_accuracy_mean":
                cv_results["test_accuracy"].mean(),

            "validation_accuracy_std":
                cv_results["test_accuracy"].std(ddof=1),

            "validation_precision_macro_mean":
                cv_results["test_precision_macro"].mean(),

            "validation_recall_macro_mean":
                cv_results["test_recall_macro"].mean(),

            "validation_f1_macro_mean":
                cv_results["test_f1_macro"].mean(),

            "validation_f1_macro_std":
                cv_results["test_f1_macro"].std(ddof=1),

            "train_validation_gap":
                cv_results["train_accuracy"].mean()
                - cv_results["test_accuracy"].mean(),

            "full_training_fitted_depth":
                clf.get_depth(),

            "full_training_n_leaves":
                clf.get_n_leaves(),
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        table_dir /
        "decision_tree_max_depth_sensitivity.csv",
        index=False,
    )

    x = np.arange(len(result))

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.errorbar(
        x,
        result["train_accuracy_mean"],
        yerr=result["train_accuracy_std"],
        marker="o",
        capsize=4,
        label="Training accuracy",
    )

    ax.errorbar(
        x,
        result["validation_accuracy_mean"],
        yerr=result["validation_accuracy_std"],
        marker="o",
        capsize=4,
        label="Validation accuracy",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        result["max_depth"].astype(str)
    )

    ax.set_xlabel("Decision Tree max_depth")
    ax.set_ylabel("Accuracy")
    ax.set_title(
        "Decision Tree Maximum-Depth Sensitivity"
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        figure_dir /
        "decision_tree_max_depth_sensitivity.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )

    plt.close(fig)

    return result

def decision_tree_learning_curve_analysis(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    table_dir: Path,
    figure_dir: Path,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """
    Generate the reviewer-requested training-versus-validation
    learning curve for the selected Decision Tree.
    """

    pipe = ImbPipeline(steps=[
        ("scaler", StandardScaler()),
        ("smote", make_smote(y_train)),
        ("classifier", DecisionTreeClassifier(
            criterion="gini",
            max_depth=DECISION_TREE_SELECTED_MAX_DEPTH,
            min_samples_split=2,
            random_state=RANDOM_STATE,
        )),
    ])

    train_sizes, train_scores, validation_scores = learning_curve(
        estimator=pipe,
        X=X_train,
        y=y_train,
        cv=cv_splits,
        scoring="accuracy",
        train_sizes=DECISION_TREE_LEARNING_CURVE_SIZES,
        error_score="raise",
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    result = pd.DataFrame({
        "max_depth": DECISION_TREE_SELECTED_MAX_DEPTH,
        "training_size": train_sizes,

        "training_accuracy_mean":
            train_scores.mean(axis=1),

        "training_accuracy_std":
            train_scores.std(axis=1, ddof=1),

        "validation_accuracy_mean":
            validation_scores.mean(axis=1),

        "validation_accuracy_std":
            validation_scores.std(axis=1, ddof=1),
    })

    result["train_validation_gap"] = (
        result["training_accuracy_mean"]
        - result["validation_accuracy_mean"]
    )

    result.to_csv(
        table_dir /
        "decision_tree_learning_curve.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.errorbar(
        result["training_size"],
        result["training_accuracy_mean"],
        yerr=result["training_accuracy_std"],
        marker="o",
        capsize=4,
        label="Training accuracy",
    )

    ax.errorbar(
        result["training_size"],
        result["validation_accuracy_mean"],
        yerr=result["validation_accuracy_std"],
        marker="o",
        capsize=4,
        label="Validation accuracy",
    )

    ax.set_xlabel("Training set size")
    ax.set_ylabel("Accuracy")

    ax.set_title(
        f"Learning Curve of Decision Tree (max_depth={DECISION_TREE_SELECTED_MAX_DEPTH})"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        figure_dir /
        f"decision_tree_learning_curve_max_depth_{DECISION_TREE_SELECTED_MAX_DEPTH}.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )

    plt.close(fig)

    return result

def summarize_decision_tree_structure(
    fitted_pipeline: object,
    table_dir: Path,
    prefix: str = "selected_decision_tree",
) -> pd.DataFrame:
    """Save fitted Decision Tree structural properties and terminal-node class distributions."""
    if "classifier" not in fitted_pipeline.named_steps:
        raise ValueError("Pipeline does not contain a classifier step.")

    tree_model = fitted_pipeline.named_steps["classifier"]
    if not isinstance(tree_model, DecisionTreeClassifier):
        raise TypeError("Selected classifier is not a DecisionTreeClassifier.")

    tree = tree_model.tree_
    children_left = tree.children_left
    children_right = tree.children_right
    n_node_samples = tree.n_node_samples
    weighted_n_node_samples = tree.weighted_n_node_samples
    values = tree.value.squeeze(axis=1) if tree.value.ndim == 3 else tree.value

    leaf_indices = np.where(children_left == children_right)[0]
    leaf_rows = []
    for node_id in leaf_indices:
        raw_values = np.asarray(values[node_id], dtype=float)
        raw_total = float(raw_values.sum())
        if raw_total <= 0:
            class_proportions = np.zeros_like(raw_values)
        else:
            class_proportions = raw_values / raw_total
        class_counts = (
            class_proportions * float(weighted_n_node_samples[node_id])
        )
        predicted_class = tree_model.classes_[int(np.argmax(class_proportions))]
        leaf_rows.append({
            "node_id": int(node_id),
            "n_node_samples": int(n_node_samples[node_id]),
            "weighted_n_node_samples": float(weighted_n_node_samples[node_id]),
            "predicted_class": int(predicted_class),
            "class1_count": float(class_counts[0]) if len(class_counts) > 0 else np.nan,
            "class2_count": float(class_counts[1]) if len(class_counts) > 1 else np.nan,
            "class3_count": float(class_counts[2]) if len(class_counts) > 2 else np.nan,
            "class1_proportion": float(class_proportions[0]) if len(class_proportions) > 0 else np.nan,
            "class2_proportion": float(class_proportions[1]) if len(class_proportions) > 1 else np.nan,
            "class3_proportion": float(class_proportions[2]) if len(class_proportions) > 2 else np.nan,
        })

    leaf_df = pd.DataFrame(leaf_rows)
    leaf_df.to_csv(table_dir / f"{prefix}_terminal_nodes.csv", index=False)

    summary = pd.DataFrame([{
        "model": prefix,
        "max_depth": int(tree_model.get_depth()),
        "number_of_leaves": int(tree_model.get_n_leaves()),
        "minimum_leaf_size": int(leaf_df["n_node_samples"].min()),
        "maximum_leaf_size": int(leaf_df["n_node_samples"].max()),
    }])
    summary.to_csv(table_dir / f"{prefix}_structure_summary.csv", index=False)
    return summary


def plot_subset_cv_comparison(subset_df: pd.DataFrame, feature_method: str, fig_path: Path) -> None:
    """Plot 5-fold CV accuracy for one top-k feature subset method."""
    tmp = subset_df[subset_df["feature_method"] == feature_method].copy().sort_values("accuracy_mean", ascending=True)
    plt.figure(figsize=(12, 8))
    plt.barh(tmp["model"], tmp["accuracy_mean"], xerr=tmp["accuracy_std"], alpha=0.85)
    plt.xlabel("Mean accuracy (training-only stratified 5-fold CV)")
    plt.ylabel("Model")
    plt.title(f"Descriptive non-nested training CV\nTop-{TOP_K_FEATURES} subset: {feature_method}")
    save_figure(fig_path)


def plot_subset_holdout_comparison(subset_holdout_df: pd.DataFrame, feature_method: str, fig_path: Path) -> None:
    """Plot hold-out accuracy for one top-k feature subset method."""
    tmp = subset_holdout_df[subset_holdout_df["feature_method"] == feature_method].copy().sort_values("accuracy", ascending=True)
    plt.figure(figsize=(12, 8))
    plt.barh(tmp["model"], tmp["accuracy"], alpha=0.85)
    plt.xlabel("Hold-out accuracy")
    plt.ylabel("Model")
    plt.title(f"Descriptive post hoc holdout: top-{TOP_K_FEATURES} from {feature_method}")
    save_figure(fig_path)


def build_manuscript_snippets(
    stats: dict,
    cv_summary: pd.DataFrame,
    holdout_summary: pd.DataFrame,
    ranking_map: Dict[str, pd.DataFrame],
    cm_df: pd.DataFrame,
    classwise: pd.DataFrame,
    out_path: Path,
) -> None:
    """Write manuscript-ready numbers and reviewer-response text."""
    best_cv = cv_summary.iloc[0]
    holdout = holdout_summary.iloc[0]

    def top_features(name: str) -> str:
        return ", ".join(ranking_map[name]["feature"].head(TOP_K_FEATURES).tolist())

    lines = [
        "MANUSCRIPT-READY NUMBERS AND TEXT",
        "=================================",
        "",
        f"Cleaned dataset size: {stats['n_rows_after_cleaning']} samples.",
        f"Cleaned class distribution: {stats['class_distribution_cleaned']}.",
        f"Train-test split: stratified 80:20 with random_state={RANDOM_STATE}.",
        (
            f"Model selection: one stratified {N_SPLITS}-fold cross-validation "
            f"run on the training set only ({N_SPLITS} validation results per "
            "configuration; no CV repeats)."
        ),
        "No categorical encoding was used because all seven input variables are numerical.",
        "Scaling and SMOTE were applied only inside training pipelines and cross-validation folds.",
        (
            "The original fixed holdout was excluded from primary feature ranking, SHAP "
            "backgrounds, model selection, cross-validation and preprocessing fitting. "
            "Alternative holdout comparisons were descriptive post hoc outputs. The separate "
            "50-seed split sensitivity re-partitions all cleaned records and never feeds model selection."
        ),
        (
            "Feature-subset comparisons were training-only but non-nested and "
            "were not used to select the final full-feature model."
        ),
        (
            "Mutual Information was computed once on the complete training set; "
            "LinearSVC-L1/L2 were computed once on the complete training set "
            "after training-set-only scaling; only SHAP was averaged across "
            "the same five fixed folds. Every resulting fixed subset was then "
            "compared on those same five folds."
        ),
        "",
        f"Best model selected by training-only 5-fold CV: {best_cv['model']}.",
        (
            "Stratified 5-fold CV for the selected model: "
            f"accuracy = {best_cv['accuracy_mean']:.4f} ± {best_cv['accuracy_std']:.4f}; "
            f"precision = {best_cv['precision_macro_mean']:.4f} ± {best_cv['precision_macro_std']:.4f}; "
            f"recall = {best_cv['recall_macro_mean']:.4f} ± {best_cv['recall_macro_std']:.4f}; "
            f"F1-score = {best_cv['f1_macro_mean']:.4f} ± {best_cv['f1_macro_std']:.4f}."
        ),
        (
            "Final hold-out evaluation of the pre-selected model: "
            f"accuracy = {holdout['accuracy']:.4f}; "
            f"precision = {holdout['precision_macro']:.4f}; "
            f"recall = {holdout['recall_macro']:.4f}; "
            f"F1-score = {holdout['f1_macro']:.4f}."
        ),
        "",
        "Top feature rankings:",
        f"Mutual Information: {top_features('Mutual Information')}",
        f"LinearSVC-L1: {top_features('LinearSVC-L1')}",
        f"LinearSVC-L2: {top_features('LinearSVC-L2')}",
    ]

    for name in ranking_map:
        if name.startswith("SHAP"):
            lines.append(f"{name}: {top_features(name)}")

    lines.extend(
        [
            "",
            "Hold-out confusion matrix counts:",
            cm_df.to_string(),
            "",
            "Class-wise hold-out metrics:",
            classwise.to_string(index=False),
            "",
            "Suggested reviewer-response sentence:",
            (
                "The revised reproducibility package provides a manuscript-specific implementation. "
                "It contains the exact dataset, source code, fixed random seed, environment file, "
                "and generated output tables and figures. The script uses only the seven numerical formulation variables "
                "described in the manuscript, applies SMOTE and scaling only within training pipelines, computes feature "
                "importance using training data only, and keeps the hold-out test set outside model selection; "
                "any additional hold-out comparisons are labelled descriptive post hoc analyses."
            ),
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_package_versions(json_dir: Path) -> None:
    """Write package versions used for reproducibility."""
    import platform
    import sklearn
    import imblearn
    import matplotlib
    from importlib.metadata import version

    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "imbalanced_learn": imblearn.__version__,
        "matplotlib": matplotlib.__version__,
        "shap_available": SHAP_AVAILABLE,
    }

    if SHAP_AVAILABLE:
        versions["shap"] = shap.__version__
    versions["pinned_dependencies"] = {
        line.split("==")[0]: version(line.split("==")[0])
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }

    (json_dir / "package_versions.json").write_text(
        json.dumps(versions, indent=2),
        encoding="utf-8",
    )


def build_json_summary(
    stats: dict,
    cv_summary: pd.DataFrame,
    holdout_summary: pd.DataFrame,
    holdout_all_df: pd.DataFrame,
    ranking_map: Dict[str, pd.DataFrame],
    subset_cv_df: pd.DataFrame,
    subset_holdout_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Write a machine-readable JSON summary of the full workflow."""
    max_cv_accuracy = subset_cv_df["accuracy_mean"].max()
    best_subset_cv_rows = subset_cv_df[
        np.isclose(subset_cv_df["accuracy_mean"], max_cv_accuracy)
    ].to_dict(orient="records")

    best_subset_holdout_rows = []
    if len(subset_holdout_df):
        max_holdout_accuracy = subset_holdout_df["accuracy"].max()
        best_subset_holdout_rows = subset_holdout_df[
            np.isclose(subset_holdout_df["accuracy"], max_holdout_accuracy)
        ].to_dict(orient="records")

    data = {
        "workflow": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv": (
                f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, "
                f"random_state={RANDOM_STATE}); no repeats"
            ),
            "top_k_features": TOP_K_FEATURES,
            "figure_dpi": FIGURE_DPI,
            "grid_search_used": False,
            "decision_tree_targeted_sensitivity_analysis": True,
            "decision_tree_max_depth_values_tested": [
                "3", "5", "7", "10", "None"
            ],
            "decision_tree_selected_max_depth": DECISION_TREE_SELECTED_MAX_DEPTH,
            "categorical_encoding_used": False,
            "smote_scope": "inside training pipelines and cross-validation folds only",
            "holdout_usage": (
                "final selected-model evaluation plus clearly labelled "
                "descriptive post hoc comparisons; never used for feature "
                "ranking or model selection"
            ),
        },
        "dataset_summary": stats,
        "best_model_training_only_cv": cv_summary.iloc[0].to_dict(),
        "selected_model_holdout_test": holdout_summary.iloc[0].to_dict(),
        "holdout_all_models": holdout_all_df.to_dict(orient="records"),
        "top_features": {
            name: df["feature"].head(TOP_K_FEATURES).tolist()
            for name, df in ranking_map.items()
        },
        "feature_ranking_protocol": {
            name: str(df["ranking_scope"].iloc[0])
            for name, df in ranking_map.items()
        },
        "best_feature_subset_cv_row":
            subset_cv_df.loc[subset_cv_df["accuracy_mean"].idxmax()].to_dict(),
        "best_feature_subset_cv_rows_including_ties": best_subset_cv_rows,
        "best_feature_subset_holdout_rows_including_ties": best_subset_holdout_rows,
    }
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_protocol_summary(out_path: Path) -> None:
    """Write a transparent protocol summary for the repository."""
    protocol = textwrap.dedent(
        f"""
        Reproducible workflow summary
        =============================
        Random state: {RANDOM_STATE}
        Dataset: manuscript-specific dataset with seven numerical formulation variables and target column '{TARGET_COLUMN}'
        Train-test split: stratified 80:20
        Model selection: one stratified {N_SPLITS}-fold CV run on training data only; no CV repeats
        Model configurations: fixed scikit-learn hyperparameters; no exhaustive grid search was used. A targeted Decision Tree max_depth sensitivity analysis was performed for values {DECISION_TREE_MAX_DEPTH_GRID}.
        Categorical encoding: not used
        Scaling: fitted only within training pipelines/folds
        SMOTE: applied only inside training pipelines/folds, never before splitting
        Mutual Information: computed once on the complete training set
        LinearSVC-L1/L2: computed once on the complete training set after training-set-only scaling
        SHAP: averaged across the same five fixed training/validation folds
        Feature-subset evaluation: descriptive, training-only, and non-nested; not used to select the final full-feature model
        SHAP: backgrounds from CV training folds; explained instances from their validation folds, all inside the original training partition
        Hold-out test: used only after model selection for final evaluation and clearly labelled descriptive post hoc comparisons
        Supplementary classifiers: original training partition only; class weighting, ensembles, shallow and majority baselines, potential ablation and partial mass normalization
        Proxy-group sensitivity: 10 repeats of 5 folds, seeds 1-10; exact descriptor tuples, not verified batches
        Separate 50-seed split sensitivity: re-partitions the full cleaned dataset; descriptive, not used for model selection
        Chemical evidence: recorded visual categories; no verified thermodynamic labels, observer agreement, full composition or external experiments
        Figure resolution: {FIGURE_DPI} dpi
        """
    ).strip()
    out_path.write_text(protocol + "\n", encoding="utf-8")


def write_run_metadata(
    json_dir: Path,
    stats: dict,
    split_summary: dict,
    selected_model_name: str,
) -> None:
    metadata = {
        "raw_dataset_path": stats["dataset_path"],
        "cleaned_dataset_output": str(json_dir.parent / "tables/cleaned_dataset_used_for_modeling.csv"),
        "target_column": TARGET_COLUMN,
        "feature_columns": FEATURE_COLUMNS,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "n_splits": N_SPLITS,
        "cv_repeats": 0,
        "supplementary_proxy_group_cv_repeats": 10,
        "supplementary_proxy_group_validation_folds": 50,
        "cv_validation_results_per_configuration": N_SPLITS,
        "top_k_features": TOP_K_FEATURES,
        "smote_k_neighbors": SMOTE_K_NEIGHBORS,
        "figure_dpi": FIGURE_DPI,
        "selected_model": selected_model_name,
        "train_test_split_summary": split_summary,
        "workflow_order": [
            "data cleaning and duplicate removal",
            "stratified 80:20 train-test split",
            "one fixed stratified 5-fold CV partition on training set",
            "training-fold SMOTE distribution and marginal-range audits",
            "separate fixed-configuration 50-seed split sensitivity; never feeds selection",
            "nine original configurations on fixed training folds with pipeline-specific scaling and SMOTE",
            "original model selected only from training-only CV metrics",
            "descriptive post hoc holdout comparison of original configurations",
            "selected-model fitting on full training set, fixed holdout evaluation and bootstrap",
            "descriptive SMOTE and tree-pruning comparisons, then training-only depth and learning-curve analyses",
            "Mutual Information and scaled LinearSVC rankings on complete training partition",
            "SHAP rankings and HLB OOF attribution on the five fixed training/validation folds",
            "non-nested descriptive top-six CV and post hoc holdout comparisons",
            "reviewer classifier and proxy-group comparisons restricted to original training partition",
            "exact intervals and illustrative prior reweighting of selected fixed-holdout predictions",
            "publication outputs, document synchronization and artifact verification"
        ],
        "separate_robustness_analysis": (
            "50-seed stratified train-test sensitivity analysis requested by "
            "the reviewer; separate from and not used in 5-fold model selection"
        ),
        "feature_ranking_protocol": {
            "mutual_information": "once_on_complete_training_set",
            "linearsvc_l1_l2": (
                "once_on_complete_training_set_after_training_set_only_scaling"
            ),
            "shap": "mean_across_the_same_five_fixed_folds",
            "subset_evaluation": (
                "same_five_fixed_folds; training-only; non-nested; descriptive"
            ),
        },
        "holdout_policy": (
            "The original fixed holdout is excluded from primary scaling fitting, SMOTE, "
            "feature selection, SHAP background, model selection, or "
            "cross-validation. Any additional hold-out comparison is "
            "descriptive post hoc only. The separate 50-seed split sensitivity re-partitions all cleaned records and is not used for selection."
        ),
    }

    (json_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


def write_model_configurations(specs: List[ModelSpec], json_dir: Path, y_reference: pd.Series) -> None:
    configs = []
    for spec in specs:
        estimator = spec.estimator_factory(y_reference)
        configs.append({
            "model": spec.name,
            "uses_scaling": spec.uses_scaling,
            "uses_smote": spec.uses_smote,
            "classifier": estimator.__class__.__name__,
            "hyperparameters": estimator.get_params(deep=False),
        })

    (json_dir / "model_configurations.json").write_text(
        json.dumps(configs, indent=2, default=str),
        encoding="utf-8",
    )


def write_readme_template(out_path: Path) -> None:
    """Copy the current revision-aligned project guide."""
    out_path.write_text((REPO_ROOT / "README.md").read_text(encoding="utf-8"), encoding="utf-8")


def write_requirements_template(out_path: Path) -> None:
    """Write the exact package versions used for the validated workflow."""
    out_path.write_text((REPO_ROOT / "requirements.txt").read_text(encoding="utf-8"), encoding="utf-8")

def write_data_dictionary(output_dir: Path) -> None:
    rows = [
        {
            "variable_name": "Oil (mPa.s)",
            "unit": "mPa.s",
            "type": "numerical feature",
            "description": "Oil viscosity descriptor",
            "used_in_model": True,
        },
        {
            "variable_name": "Oil Amount (g)",
            "unit": "g",
            "type": "numerical feature",
            "description": "Oil amount in formulation",
            "used_in_model": True,
        },
        {
            "variable_name": "Surfactant (HLB)",
            "unit": "dimensionless",
            "type": "numerical feature",
            "description": "Hydrophilic-lipophilic balance descriptor",
            "used_in_model": True,
        },
        {
            "variable_name": "Surfactant Amount (g)",
            "unit": "g",
            "type": "numerical feature",
            "description": "Surfactant amount in formulation",
            "used_in_model": True,
        },
        {
            "variable_name": "Water-phase potential (V)",
            "unit": "V",
            "type": "numerical feature",
            "description": "Recorded water-phase potential descriptor; measurement protocol and timing unavailable",
            "used_in_model": True,
        },
        {
            "variable_name": "Water Phase Amount (g)",
            "unit": "g",
            "type": "numerical feature",
            "description": "Water phase amount in formulation",
            "used_in_model": True,
        },
        {
            "variable_name": "Co-Surfactant (Ratio)",
            "unit": "ratio",
            "type": "numerical feature",
            "description": "Co-surfactant ratio in formulation",
            "used_in_model": True,
        },
        {
            "variable_name": "phase",
            "unit": "class label",
            "type": "target",
            "description": "Visually assigned formulation-state label",
            "used_in_model": True,
        },
    ]

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "data_dictionary.csv", index=False)


def write_run_script(out_path: Path) -> None:
    """Write a simple shell script for reproducing all outputs."""
    out_path.write_text((REPO_ROOT / "run.sh").read_text(encoding="utf-8"), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproducible microemulsion phase-class prediction workflow")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data/raw_dataset.csv", help="Path to raw_dataset.csv")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs", help="Output directory")
    parser.add_argument(
        "--write-repo-templates",
        action="store_true",
        help="Write README_template.md, requirements.txt, and run.sh into the output directory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(RANDOM_STATE)
    dirs = ensure_output_dirs(args.output)
    completion_path = dirs["logs"] / "run_completion_log.txt"
    completion_path.unlink(missing_ok=True)
    print("Starting full workflow: original analysis and reviewer revision analyses.", flush=True)
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP is required. Install requirements.txt before running the workflow.")
    write_package_versions(dirs["json"])

    df_clean, X, y, stats = load_dataset(args.data, TARGET_COLUMN)
    df_clean.to_csv(dirs["tables"] / "cleaned_dataset_used_for_modeling.csv", index=False)
    # Derived files belong to the output, never beside a caller-supplied source.

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    cv_splits = make_fixed_cv_splits(X_train, y_train)

    (
        smote_fold_df,
        smote_fold_summary_df,
        smote_feature_fold_df,
        smote_feature_summary_df,
        smote_feature_full_training_df,
    ) = summarize_smote_fold_distributions(
        X_train,
        y_train,
        dirs["tables"],
        cv_splits,
    )

    split_summary = {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "train_class_distribution": {str(k): int(v) for k, v in y_train.value_counts().sort_index().to_dict().items()},
        "test_class_distribution": {str(k): int(v) for k, v in y_test.value_counts().sort_index().to_dict().items()},
    }
    (dirs["json"] / "train_test_split_summary.json").write_text(
        json.dumps(split_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    multi_seed_raw_df, multi_seed_summary_df = multi_seed_train_test_sensitivity(
        X, y, dirs["tables"]
    )

    specs = get_model_specs()
    write_model_configurations(specs, dirs["json"], y_train)
    cv_summary, cv_fold_df = evaluate_models_by_cv(
        X_train,
        y_train,
        specs,
        cv_splits,
        dirs["tables"],
    )
    cv_summary.to_csv(dirs["tables"] / "cv_model_summary_training_only.csv", index=False)
    metric_winners = []
    for label, column in [("accuracy", "accuracy_mean"), ("macro_f1", "f1_macro_mean"),
                          ("balanced_accuracy", "recall_macro_mean")]:
        winner = cv_summary.sort_values(column, ascending=False, kind="stable").iloc[0]
        metric_winners.append({"selection_metric": label, "highest_mean_model": winner["model"],
                               "highest_mean_value": winner[column],
                               "scope": "original_nine_configurations_training_only"})
    pd.DataFrame(metric_winners).to_csv(dirs["tables"] / "original_model_selection_metric_sensitivity.csv", index=False)
    print("Original nine-model training CV finished.", flush=True)
    cv_fold_df.to_csv(
        dirs["tables"] / "cv_model_fold_results_training_only.csv",
        index=False,
    )
    plot_model_comparison(cv_summary, dirs["figures"] / "cv_all_feature_model_comparison.png")

    best_model_name = str(cv_summary.iloc[0]["model"])
    best_spec = next(spec for spec in specs if spec.name == best_model_name)

    holdout_all_df = evaluate_all_models_on_holdout(
        specs,
        X_train,
        X_test,
        y_train,
        y_test,
        dirs["figures"],
        dirs["tables"],
    )

    selected_model, holdout_summary, classwise, cm_df, y_pred_holdout = evaluate_final_model_on_holdout(
        best_spec,
        X_train,
        X_test,
        y_train,
        y_test,
        dirs["figures"],
        dirs["tables"],
    )

    if "DecisionTree" in best_model_name:
        tree_structure_df = summarize_decision_tree_structure(
            selected_model,
            dirs["tables"],
            prefix="selected_decision_tree",
        )

    bootstrap_ci_df = bootstrap_holdout_ci(y_test, y_pred_holdout, dirs["tables"])

    smote_sensitivity_df, baseline_svm_df = smote_sensitivity_analysis(
        X_train,
        X_test,
        y_train,
        y_test,
        dirs["tables"],
        cv_splits,
    )
    write_smote_reviewer_snippet(
        smote_sensitivity_df,
        smote_fold_summary_df,
        smote_feature_summary_df,
        dirs["snippets"] / "smote_reviewer_response_5fold.txt",
    )

    dt_pruning_df, dt_pruning_fold_df = decision_tree_pruning_sensitivity(
        X_train,
        X_test,
        y_train,
        y_test,
        dirs["tables"],
        cv_splits,
    )

    dt_depth_sensitivity_df = (
        decision_tree_max_depth_sensitivity(
            X_train,
            y_train,
            dirs["tables"],
            dirs["figures"],
            cv_splits,
        )
    )

    dt_learning_curve_df = (
        decision_tree_learning_curve_analysis(
            X_train,
            y_train,
            dirs["tables"],
            dirs["figures"],
            cv_splits,
        )
    )

    mi_df = mi_ranking(X_train, y_train)
    l1_df = linear_svc_ranking(X_train, y_train, "l1")
    l2_df = linear_svc_ranking(X_train, y_train, "l2")

    ranking_map: Dict[str, pd.DataFrame] = {
        "Mutual Information": mi_df,
        "LinearSVC-L1": l1_df,
        "LinearSVC-L2": l2_df,
    }

    top3_model_names = cv_summary.head(3)["model"].tolist()
    top3_specs = [next(spec for spec in specs if spec.name == model_name) for model_name in top3_model_names]

    for rank, spec in enumerate(top3_specs, start=1):
        print(f"SHAP ranking {rank}/3: {spec.name}", flush=True)
        shap_result = shap_ranking(
            spec,
            X_train,
            y_train,
            cv_splits,
        )

        if shap_result is not None:
            ranking_map[
                f"SHAP Rank {rank} ({spec.name})"
            ] = shap_result
    # Reviewer-requested SHAP dependence analysis
    # Surfactant HLB using Decision Tree.
    # Uses only out-of-fold validation observations
    # from the training partition.
    # The independent hold-out test set is not used.
    decision_tree_spec_for_dependence = next(
        spec
        for spec in specs
        if spec.name
        == "DecisionTree + scaling + SMOTE"
    )

    shap_dependence_hlb_df = (
        shap_dependence_hlb_oof(
            decision_tree_spec_for_dependence,
            X_train,
            y_train,
            cv_splits,
            dirs["tables"],
            dirs["figures"],
        )
    )

    for name, ranking_df in ranking_map.items():
        file_safe = safe_filename(name)
        ranking_df.to_csv(dirs["tables"] / f"feature_importance_{file_safe}.csv", index=False)
        plot_feature_ranking(
            ranking_df,
            f"Top-{TOP_K_FEATURES} feature importance: {name}",
            dirs["figures"] / f"feature_importance_{file_safe}.png",
        )

    subset_cv_df, subset_cv_fold_df = evaluate_feature_subsets_by_cv(
        X_train,
        y_train,
        ranking_map,
        specs,
        cv_splits,
    )
    subset_cv_df.to_csv(dirs["tables"] / "feature_subset_model_comparison_training_only.csv", index=False)
    subset_cv_fold_df.to_csv(
        dirs["tables"] / "feature_subset_model_fold_results_training_only.csv",
        index=False,
    )

    for method in subset_cv_df["feature_method"].dropna().unique():
        plot_subset_cv_comparison(
            subset_cv_df,
            method,
            dirs["figures"] / f"subset_cv_comparison_{safe_filename(method)}.png",
        )

    subset_holdout_df = evaluate_feature_subsets_on_holdout(X_train, X_test, y_train, y_test, ranking_map, specs)
    subset_holdout_df.to_csv(dirs["tables"] / "feature_subset_model_comparison_holdout.csv", index=False)

    for method in subset_holdout_df["feature_method"].dropna().unique():
        plot_subset_holdout_comparison(
            subset_holdout_df,
            method,
            dirs["figures"] / f"subset_holdout_comparison_{safe_filename(method)}.png",
        )

    build_manuscript_snippets(
        stats,
        cv_summary,
        holdout_summary,
        ranking_map,
        cm_df,
        classwise,
        dirs["snippets"] / "manuscript_ready_numbers_and_response_text.txt",
    )

    build_json_summary(
        stats,
        cv_summary,
        holdout_summary,
        holdout_all_df,
        ranking_map,
        subset_cv_df,
        subset_holdout_df,
        dirs["json"] / "manuscript_summary.json",
    )

    write_protocol_summary(dirs["base"] / "protocol_summary.txt")

    from reviewer_revision_analysis import run_revision_analyses
    print("Starting supplementary reviewer analyses on the original training partition.", flush=True)
    run_revision_analyses(
        X, y, X_train, X_test, y_train, y_test, y_pred_holdout,
        cv_splits, ranking_map, shap_dependence_hlb_df, dirs,
    )
    from revision_claim_audit import audit_claims
    claim_audit = audit_claims(dirs["base"])
    from publication_outputs import build_publication_outputs
    build_publication_outputs(dirs["base"])

    if args.write_repo_templates:
        write_readme_template(dirs["base"] / "README_template.md")
        write_requirements_template(dirs["base"] / "requirements.txt")
        write_run_script(dirs["base"] / "run.sh")

    write_run_metadata(dirs["json"], stats, split_summary, best_model_name)
    write_data_dictionary(dirs["base"])

    import subprocess
    document_names = ["JADS_1703_Revised_Manuscript_Clean.docx", "JADS_1703_Revised_Manuscript_Highlighted.docx", "JADS_1703_Response_to_Reviewers.docx"]
    document_sources_available = all((REPO_ROOT.parent / name).exists() for name in document_names)
    existing_submission_available = all((dirs["base"] / "submission" / name).exists() for name in document_names)
    if document_sources_available or existing_submission_available:
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts/build_submission_package.py"), "--output", str(dirs["base"])], check=True)
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts/comprehensive_audit.py"), "--output", str(dirs["base"])], check=True)

    completion_log = textwrap.dedent(
        f"""
        Finished successfully.
        Dataset: {args.data}
        Output directory: {args.output}
        Selected model: {best_model_name}
        Figure DPI: {FIGURE_DPI}
        SHAP available: {SHAP_AVAILABLE}
        Numeric claims matching manuscript: {claim_audit['matching_claims']}/{claim_audit['checked_numeric_claims']}
        Numeric claims requiring reconciliation: {claim_audit['mismatching_claims']}
        """
    ).strip()
    from revision_claim_audit import write_manifest
    write_manifest(dirs["base"], args.data)
    from importlib.util import module_from_spec, spec_from_file_location
    verifier_spec = spec_from_file_location("verify_generated_outputs", REPO_ROOT / "scripts/verify_outputs.py")
    verifier = module_from_spec(verifier_spec)
    verifier_spec.loader.exec_module(verifier)
    verifier.verify(dirs["base"])
    completion_path.write_text(completion_log + "\n", encoding="utf-8")
    print(completion_log, flush=True)
    print("Saved predictions, partitions, manuscript claims, and artifact hashes verified.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
