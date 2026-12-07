"""Regenerate presentation artifacts from saved results without refitting models."""
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import reproducible_microemulsion_workflow as workflow
from publication_outputs import build_publication_outputs


def refresh(output):
    tables, figures = output/"tables", output/"figures"
    models=pd.read_csv(tables/"holdout_all_model_summary.csv")
    workflow.plot_holdout_all_model_comparison(models,figures/"holdout_all_model_comparison.png")
    workflow.plot_holdout_all_model_comparison_with_table(models,figures/"holdout_all_model_comparison_with_table.png")
    subset=pd.read_csv(tables/"feature_subset_model_comparison_training_only.csv")
    for method in subset.feature_method.unique():
        workflow.plot_subset_cv_comparison(subset,method,figures/f"subset_cv_comparison_{workflow.safe_filename(method)}.png")
    cm=pd.read_csv(tables/"holdout_selected_model_confusion_matrix_counts.csv",index_col=0).to_numpy()
    plt.figure(figsize=(7,5))
    plt.imshow(cm,interpolation="nearest")
    plt.title("Selected original model: fixed internal holdout")
    plt.xticks(np.arange(3),[1,2,3]); plt.yticks(np.arange(3),[1,2,3])
    plt.xlabel("Predicted recorded class"); plt.ylabel("Actual recorded class")
    plt.colorbar(label="Count")
    for i in range(3):
        for j in range(3):
            plt.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]<cm.max()/2 else "black")
    workflow.save_figure(figures/"holdout_selected_model_confusion_matrix.png")
    build_publication_outputs(output)
    print("Presentation regenerated from saved results; no classifiers refitted.")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--output",type=Path,default=ROOT/"outputs")
    refresh(parser.parse_args().output)
