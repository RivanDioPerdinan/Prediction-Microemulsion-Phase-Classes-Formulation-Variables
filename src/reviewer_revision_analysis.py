"""Training-only reviewer analyses, with explicit provenance and claim checks.

The nine original configurations and their holdout are never reselected here.
Proxy groups describe equal descriptor tuples, not verified experimental batches.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy.stats import binomtest, rankdata, spearmanr, tiecorrect
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
LABELS = [1, 2, 3]
POTENTIAL = "Water-phase potential (V)"
MASSES = ["Oil Amount (g)", "Surfactant Amount (g)", "Water Phase Amount (g)"]
PROXY_COLUMNS = ["Oil (mPa.s)", "Surfactant (HLB)", "Co-Surfactant (Ratio)"]
METRICS = ["accuracy", "f1_macro", "balanced_accuracy", "phase3_recall"]


class PartialMassNormalizer(TransformerMixin, BaseEstimator):
    """Normalize recorded masses by their subtotal, never full mixture mass."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        out = X.copy()
        subtotal = out[MASSES].sum(axis=1)
        if (subtotal <= 0).any() or (out[MASSES] < 0).any().any():
            raise ValueError("Partial mass normalization requires nonnegative masses and positive subtotals.")
        out[MASSES] = out[MASSES].div(subtotal, axis=0)
        return out


@dataclass(frozen=True)
class RevisionSpec:
    name: str
    classifier: Callable
    scaling: bool = False
    smote: bool = False
    omit_potential: bool = False
    normalize_masses: bool = False

    def columns(self, X):
        return X.drop(columns=[POTENTIAL]) if self.omit_potential else X

    def build(self, y):
        steps = []
        if self.normalize_masses:
            steps.append(("partial_mass_normalization", PartialMassNormalizer()))
        if self.scaling:
            steps.append(("scaler", StandardScaler()))
        if self.smote:
            count = int(pd.Series(y).value_counts().min())
            if count < 2:
                raise ValueError("SMOTE requires at least two training observations in every class.")
            steps.append(("smote", SMOTE(random_state=SEED, k_neighbors=min(3, count - 1))))
        steps.append(("classifier", self.classifier()))
        return Pipeline(steps)


def revision_specs():
    tree = lambda: DecisionTreeClassifier(max_depth=10, random_state=SEED)
    weighted = lambda: DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=SEED)
    shallow = lambda: DecisionTreeClassifier(max_depth=3, random_state=SEED)
    return [
        RevisionSpec("DT raw", tree),
        RevisionSpec("DT scaling", tree, scaling=True),
        RevisionSpec("DT SMOTE", tree, smote=True),
        RevisionSpec("DT scaling+SMOTE", tree, scaling=True, smote=True),
        RevisionSpec("DT class weighting", weighted),
        RevisionSpec("DT shallow", shallow),
        RevisionSpec("Random forest", lambda: RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight="balanced", random_state=SEED, n_jobs=1)),
        RevisionSpec("Gradient boosting", lambda: GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1, random_state=SEED)),
        RevisionSpec("Logistic L2", lambda: LogisticRegression(
            C=1.0, penalty="l2", class_weight="balanced", max_iter=5000, random_state=SEED), scaling=True),
        RevisionSpec("Majority baseline", lambda: DummyClassifier(strategy="most_frequent")),
        RevisionSpec("DT omit potential", tree, scaling=True, smote=True, omit_potential=True),
        RevisionSpec("DT normalized masses", tree, scaling=True, smote=True, normalize_masses=True),
    ]


def metric_values(y, predicted):
    recalls = recall_score(y, predicted, labels=LABELS, average=None, zero_division=0)
    return {"accuracy": accuracy_score(y, predicted),
            "f1_macro": f1_score(y, predicted, labels=LABELS, average="macro", zero_division=0),
            "balanced_accuracy": float(recalls.mean()), "phase3_recall": float(recalls[2])}


def evaluate_splits(X, y, specs, splits, scope, groups=None):
    rows, assignments, predictions = [], [], []
    for repeat, seed, fold, train, valid in splits:
        if set(train) & set(valid) or set(np.unique(y.iloc[train])) != set(LABELS):
            raise ValueError("Invalid training/validation split or missing training class.")
        if set(np.unique(y.iloc[valid])) != set(LABELS):
            raise ValueError("Every revision validation fold must contain all three classes.")
        if groups is not None and set(groups.iloc[train]) & set(groups.iloc[valid]):
            raise ValueError("Proxy group leakage detected.")
        for position in valid:
            assignments.append({"scope": scope, "repeat": repeat, "seed": seed, "fold": fold,
                                "sample_index": int(X.index[position]), "true_phase": int(y.iloc[position]),
                                "proxy_group": int(groups.iloc[position]) if groups is not None else None})
        for spec in specs:
            values = spec.columns(X)
            pipe = spec.build(y.iloc[train])
            pipe.fit(values.iloc[train], y.iloc[train])
            predicted = pipe.predict(values.iloc[valid])
            rows.append({"configuration": spec.name, "scope": scope, "repeat": repeat,
                         "seed": seed, "fold": fold, "train_size": len(train),
                         "validation_size": len(valid), **metric_values(y.iloc[valid], predicted)})
            predictions.extend({"configuration": spec.name, "repeat": repeat, "seed": seed,
                                "fold": fold, "sample_index": int(X.index[position]),
                                "true_phase": int(y.iloc[position]), "predicted_phase": int(prediction)}
                               for position, prediction in zip(valid, predicted))
    return pd.DataFrame(rows), pd.DataFrame(assignments), pd.DataFrame(predictions)


def summarize_folds(folds):
    summary = folds.groupby("configuration", sort=False)[METRICS].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in summary.columns]
    summary["n_validation_folds"] = folds.groupby("configuration", sort=False).size().to_numpy()
    summary["scope"] = folds["scope"].iloc[0]
    return summary


def proxy_groups(X):
    """Exact tuples, factorized in first-appearance order on the cleaned data.

    ID ordering is part of the seeded split protocol. Relabeling groups can
    change shuffled partitions despite leaving the grouping relation intact.
    """
    keys = pd.MultiIndex.from_frame(X[PROXY_COLUMNS])
    codes, _ = pd.factorize(keys, sort=False)
    return pd.Series(codes, index=X.index, name="proxy_group")


def group_splits_18_compatible(X, y, groups, seed, n_splits=5):
    """Use the corrected 1.8 group-shuffle mapping in the original environment.

    sklearn 1.4.2 shuffles group class counts without remapping sample group IDs.
    sklearn 1.8.0 corrects that mapping. Relabeling groups before using the public
    unshuffled splitter gives the same corrected partitions without changing the
    original estimators or requiring two environments. No outcomes are tuned.

    Upstream algorithm: https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/model_selection/_split.py
    """
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    permutation = np.random.RandomState(seed).permutation(len(np.unique(inverse)))
    inverse_permutation = np.empty_like(permutation)
    inverse_permutation[permutation] = np.arange(len(permutation))
    shuffled_groups = inverse_permutation[inverse]
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=False)
    return list(cv.split(X, y, shuffled_groups))


def holdout_uncertainty_and_priors(y_test, predicted, tables):
    cm = confusion_matrix(y_test, predicted, labels=LABELS)
    rows = []
    for i, phase in enumerate(LABELS):
        tp, support = int(cm[i, i]), int(cm[i].sum())
        fp, fn = int(cm[:, i].sum() - tp), support - tp
        interval = binomtest(tp, support).proportion_ci(confidence_level=0.95, method="exact")
        rows.append({"phase": phase, "true_positive": tp, "false_positive": fp,
                     "false_negative": fn, "true_negative": int(cm.sum() - tp - fp - fn),
                     "support": support, "predicted_positive": tp + fp,
                     "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / support,
                     "recall_exact_ci95_low": interval.low, "recall_exact_ci95_high": interval.high,
                     "interval_method": "Clopper-Pearson; class-conditional binomial assumption"})
    exact = pd.DataFrame(rows)
    exact.to_csv(tables / "holdout_classwise_exact_intervals.csv", index=False)
    priors = [("observed_holdout", cm.sum(axis=1) / cm.sum()),
              ("equal_class_priors", np.array([1 / 3] * 3)),
              ("phase3_prior_50_percent", np.array([0.25, 0.25, 0.50]))]
    sensitivity = pd.DataFrame([
        {"scenario": name, **{f"phase{p}_prior": prior[i] for i, p in enumerate(LABELS)},
         "expected_accuracy": float(prior @ exact["recall"].to_numpy()),
         "assumption": "fixed class-conditional recall; illustrative prior shift, no new observations"}
        for name, prior in priors])
    sensitivity.to_csv(tables / "class_prior_sensitivity.csv", index=False)
    return exact, sensitivity


def ranking_agreement(ranking_map, tables):
    scores = pd.concat({name: frame.set_index("feature")["score"] for name, frame in ranking_map.items()}, axis=1)
    if scores.isna().any().any() or scores.shape != (7, 6):
        raise ValueError("Rank agreement requires all seven features from the six original ranking methods.")
    ranks = scores.rank(ascending=False, method="average")
    correlation = ranks.corr(method="spearman")
    ranks.to_csv(tables / "feature_rank_matrix.csv", index_label="feature")
    correlation.to_csv(tables / "feature_rank_spearman.csv", index_label="method")
    n, m = ranks.shape
    centered_sums = ranks.sum(axis=1) - m * (n + 1) / 2
    # The standard Kendall W denominator corrected for tied ranks per method.
    tie_sum = sum((1 - tiecorrect(ranks[c].to_numpy())) * (n ** 3 - n) for c in ranks)
    denominator = m ** 2 * (n ** 3 - n) - m * tie_sum
    w = float(12 * np.square(centered_sums).sum() / denominator)
    pairwise = correlation.to_numpy()[np.triu_indices(m, 1)]
    result = {"n_features": n, "n_methods": m, "spearman_min": float(pairwise.min()),
              "spearman_max": float(pairwise.max()), "kendall_w": w,
              "interpretation": "descriptive agreement of correlated methods, not independent evidence"}
    return result


def composition_analysis(X, X_train, y_train, tables):
    ranges = X.agg(["min", "max", "nunique"]).T.rename(columns={"nunique": "n_unique"})
    ranges.to_csv(tables / "predictor_observed_ranges.csv", index_label="feature")
    X.corr(method="spearman").to_csv(tables / "predictor_spearman_correlations.csv", index_label="feature")
    normalized = PartialMassNormalizer().fit_transform(X_train)
    from sklearn.feature_selection import mutual_info_classif
    original_scores = mutual_info_classif(X_train, y_train, random_state=SEED)
    normalized_scores = mutual_info_classif(normalized, y_train, random_state=SEED)
    original_rank = rankdata(-original_scores, method="average")
    normalized_rank = rankdata(-normalized_scores, method="average")
    frame = pd.DataFrame({"feature": X_train.columns, "original_mi": original_scores,
                          "normalized_mi": normalized_scores, "original_rank": original_rank,
                          "normalized_rank": normalized_rank})
    frame.to_csv(tables / "composition_mi_rank_sensitivity.csv", index=False)
    normalized.to_csv(tables / "training_partial_mass_normalized.csv", index_label="sample_index")
    return {"mi_rank_spearman": float(spearmanr(original_rank, normalized_rank).statistic),
            "partial_fraction_row_sum_min": float(normalized[MASSES].sum(axis=1).min()),
            "partial_fraction_row_sum_max": float(normalized[MASSES].sum(axis=1).max()),
            "full_mass_fractions_available": False}


def plot_hlb_levels(dependence, tables, figures, dpi=600):
    """Categorical positions with OOF observations, counts, means and sample SD."""
    levels = sorted(dependence.surfactant_hlb.unique())
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True)
    rows = []
    rng = np.random.default_rng(SEED)
    def draw_phase(ax, phase, collect=False):
        column = f"shap_phase_{phase}"
        for position, level in enumerate(levels):
            values = dependence.loc[dependence.surfactant_hlb == level, column].to_numpy()
            n = len(values)
            mean, sd = float(values.mean()), float(values.std(ddof=1)) if n > 1 else np.nan
            if collect:
                rows.append({"phase": phase, "surfactant_hlb": level, "n": n, "shap_mean": mean, "shap_sample_sd": sd})
            ax.scatter(position + rng.uniform(-0.13, 0.13, n), values, s=13, alpha=0.35, color="#4c78a8")
            ax.errorbar(position, mean, yerr=sd if n > 1 else None, fmt="o", color="#b44231", capsize=3)
        ax.axhline(0, color="grey", linewidth=0.7)
        ax.set_title(f"Phase {phase}")
        counts = [int((dependence.surfactant_hlb == level).sum()) for level in levels]
        ax.set_xticks(range(len(levels)), [f"{v:g}\n(n={n})" for v, n in zip(levels, counts)], fontsize=8)
        ax.set_xlabel("Observed surfactant HLB level (discrete positions)")
        ax.set_ylabel("Out-of-fold SHAP contribution")
    for phase, ax in zip(LABELS, axes):
        draw_phase(ax, phase, collect=True)
    fig.suptitle("HLB attribution: observations and mean ± sample SD (dispersion)")
    fig.tight_layout()
    fig.savefig(figures / "figure5_hlb_discrete_oof.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    for phase in LABELS:
        single, ax = plt.subplots(figsize=(9, 5))
        draw_phase(ax, phase)
        ax.set_title(f"Phase {phase}: OOF observations and mean ± sample SD")
        single.tight_layout()
        single.savefig(figures / f"shap_dependence_hlb_phase{phase}.png", dpi=dpi, bbox_inches="tight")
        plt.close(single)
    pd.DataFrame(rows).to_csv(tables / "shap_hlb_level_summary.csv", index=False)


def run_revision_analyses(X, y, X_train, X_test, y_train, y_test, predicted,
                          cv_splits, ranking_map, dependence, dirs):
    tables = dirs["tables"]
    specs = revision_specs()
    fixed = [(1, SEED, fold, tr, va) for fold, (tr, va) in enumerate(cv_splits, 1)]
    folds, assignments, predictions = evaluate_splits(X_train, y_train, specs, fixed, "original_training_stratified_5fold")
    summary = summarize_folds(folds)
    folds.to_csv(tables / "reviewer_training_cv_fold_results.csv", index=False)
    summary.to_csv(tables / "reviewer_table7_training_cv.csv", index=False)
    assignments.to_csv(tables / "reviewer_training_cv_assignments.csv", index=False)
    predictions.to_csv(tables / "reviewer_training_cv_predictions.csv", index=False)
    print("Reviewer analyses: fixed training folds finished.", flush=True)

    groups_all = proxy_groups(X)
    groups = groups_all.loc[X_train.index]
    grouped_splits = []
    for seed in range(1, 11):
        grouped_splits.extend((seed, seed, fold, tr, va)
                              for fold, (tr, va) in enumerate(group_splits_18_compatible(X_train, y_train, groups, seed), 1))
    names = {"DT scaling+SMOTE", "DT class weighting", "DT shallow", "Random forest",
             "Gradient boosting", "Logistic L2", "Majority baseline", "DT omit potential"}
    group_folds, group_assignments, group_predictions = evaluate_splits(
        X_train, y_train, [s for s in specs if s.name in names], grouped_splits,
        "original_training_proxy_group_10x5fold", groups)
    group_folds["rank_macro_f1"] = group_folds.groupby(["repeat", "fold"])["f1_macro"].rank(ascending=False, method="average")
    group_summary = summarize_folds(group_folds)
    ranks = group_folds.groupby("configuration", sort=False)["rank_macro_f1"].agg(["mean", "std", "min", "max"])
    ranks.to_csv(tables / "reviewer_group_model_rank_variability.csv")
    group_folds.to_csv(tables / "reviewer_group_cv_fold_results.csv", index=False)
    group_summary.to_csv(tables / "reviewer_table8_proxy_group_cv.csv", index=False)
    group_assignments.to_csv(tables / "reviewer_group_cv_assignments.csv", index=False)
    group_predictions.to_csv(tables / "reviewer_group_cv_predictions.csv", index=False)
    pd.DataFrame({"sample_index": X.index, "proxy_group": groups_all,
                  "partition": np.where(X.index.isin(X_train.index), "training", "fixed_holdout")}).to_csv(
                      tables / "proxy_group_membership.csv", index=False)
    exact, priors = holdout_uncertainty_and_priors(y_test, predicted, tables)
    agreement = ranking_agreement(ranking_map, tables)
    composition = composition_analysis(X, X_train, y_train, tables)
    metadata = {"supplementary_resampling": "imbalanced-learn SMOTE; original pinned environment",
                "manuscript_method_difference": "Standard imbalanced-learn reproduces Table 7; corrected sklearn 1.8 group shuffling is reproduced through public unshuffled 1.4.2 splitter and seeded group-ID permutation.",
                "proxy_split_algorithm": "StratifiedGroupKFold 1.8.0 compatible corrected group mapping",
                "supplementary_models_use_fixed_holdout": False,
                "proxy_definition": PROXY_COLUMNS, "proxy_groups_cleaned": int(groups_all.nunique()),
                "proxy_id_order": "first appearance in the complete cleaned dataset before splitting; pd.factorize(sort=False)",
                "proxy_groups_training": int(groups.nunique()),
                "proxy_groups_crossing_original_split": len(set(groups) & set(groups_all.loc[X_test.index])),
                "proxy_validation_seeds": list(range(1, 11)), "proxy_validation_folds": len(grouped_splits),
                "ranking_agreement": agreement, "composition": composition,
                "parameters": {s.name: {"scaling": s.scaling, "smote": s.smote,
                                          "omit_potential": s.omit_potential, "partial_mass_normalization": s.normalize_masses,
                                          "classifier": s.classifier().get_params()} for s in specs}}
    (dirs["json"] / "reviewer_analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_reviewer_text(summary, group_summary, metadata, dirs)
    return summary, group_summary, metadata


def write_reviewer_text(summary, group_summary, metadata, dirs):
    root = Path(__file__).resolve().parents[1]
    coverage = pd.read_csv(root / "reference/reviewer_coverage.csv")
    coverage.to_csv(dirs["tables"] / "reviewer_comment_coverage.csv", index=False)
    lines = ["Reproduced reviewer analyses", "", "Training-only five-fold results (mean +/- sample SD):"]
    for row in summary.itertuples():
        lines.append(f"{row.configuration}: macro F1 {row.f1_macro_mean:.4f} +/- {row.f1_macro_std:.4f}; balanced accuracy {row.balanced_accuracy_mean:.4f}; Phase 3 recall {row.phase3_recall_mean:.4f}")
    lines += ["", "Repeated proxy-group sensitivity (50 training validation folds):"]
    for row in group_summary.itertuples():
        lines.append(f"{row.configuration}: macro F1 {row.f1_macro_mean:.4f} +/- {row.f1_macro_std:.4f}")
    lines += ["", "Experimental evidence unavailable:",
              "Exact visual boundaries, blinding, preparation/equilibration metadata, repeated assessments, and rater agreement cannot be reconstructed.",
              "Thermodynamic confirmation, verified batch identifiers, full component masses and prospective/external experiments are unavailable.",
              "Proxy grouping is sensitivity analysis; marginal ranges are not a validated joint domain. Synthetic points are not experimental formulations.",
              "The original internal holdout has been examined and is not a pristine test for new classifiers."]
    (dirs["snippets"] / "reviewer_results_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    methods = (
        "Software/method paragraph to reconcile Sections 3.6-3.7 with this unified source code:\n\n"
        "All reviewer-requested analyses were reproduced in the same pinned Python 3.12 environment as the original workflow "
        "(NumPy 2.0.2, pandas 2.2.2, scikit-learn 1.4.2, imbalanced-learn 0.13.0, SciPy 1.13.0, Matplotlib 3.8.4, SHAP 0.50.0). "
        "SMOTE used the original imbalanced-learn implementation, with at most three neighbors and random_state=42. "
        "For repeated proxy-group validation, the corrected group-shuffling mapping in scikit-learn 1.8.0 was reproduced using "
        "seeded group-ID remapping followed by the public unshuffled StratifiedGroupKFold splitter in scikit-learn 1.4.2. "
        "Exact (oil viscosity, HLB, co-surfactant ratio) tuples were assigned group IDs in first-appearance order in the cleaned dataset before partitioning. "
        "Seeds 1-10 and five folds per seed were fixed in advance. "
        "All supplementary classifiers were evaluated only on the original 164-record training partition; no replacement model was selected using the examined holdout.\n\n"
        "This paragraph replaces the supplied revision's description of separate supplementary software versions and a custom interpolator. "
        "The aligned submission copies in outputs/submission contain the reconciled methods. The numeric audit records whether the reported results are preserved. "
        "Original Word input files are retained unchanged.\n"
    )
    (dirs["snippets"] / "methods_software_reconciliation.txt").write_text(methods, encoding="utf-8")
