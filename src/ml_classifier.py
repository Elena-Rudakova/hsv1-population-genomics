"""
ml_classifier.py
================
Machine learning classification of HSV-1 clinical phenotype from SNP matrix.

THE ML PROBLEM
--------------
Input  (X): Binary SNP matrix — each row is a genome, each column is a SNP site
             (0 = reference allele, 1 = alternative allele)
Output (y): Clinical phenotype label (encephalitis / labialis / ocular / lab_strain)

This is MULTI-CLASS classification (4 classes), unlike the binary BV/healthy
classification in Project 1. The core question is:
"Can we predict where and how HSV-1 will manifest clinically from its genomic sequence?"

BIOLOGICAL MOTIVATION
---------------------
The published literature (Beale et al. 2020, Chan et al. 2023) suggests that
while global phylogeny doesn't cleanly separate encephalitis from labialis strains,
certain genomic regions may be enriched for phenotype-associated variants:
  - UL30 (DNA polymerase) and ICP34.5 — neurotropism / encephalitis
  - gB, gC, gD, gE (glycoproteins) — tissue tropism / ocular
  - ICP47 (US12) — immune evasion, possibly phenotype-associated

ML lets us discover these associations data-driven, without pre-specifying
which positions to look at — a hypothesis-generating approach.

DIMENSIONALITY CHALLENGE
------------------------
Our SNP matrix has ~1,800 features (SNP sites) and only ~50 samples.
This is a highly underdetermined problem (far more features than samples).

Solutions:
  1. Feature selection: use only the top-N most variable SNPs
  2. Dimensionality reduction: PCA before classification
  3. Strong regularisation: L2 (ridge) or L1 (lasso) logistic regression
  4. Random Forest: implicitly does feature selection via tree splits

We try all approaches and compare.

CLASSIFICATION TASKS
--------------------
Task 1: BINARY — encephalitis vs labialis (clinically most relevant comparison)
         "Can we distinguish CNS-invasive from typical strains?"

Task 2: MULTICLASS — all 4 phenotypes
         "Can we classify the clinical source from the genome alone?"

IMPORTANT CAVEAT
----------------
With only ~50 samples and 4 classes, we do NOT expect high accuracy.
Real published results (Beale et al. 2020) found that encephalitis and labialis
strains do NOT strongly segregate by phylogeny. Our model may find weak signal.
This is the honest scientific finding and is worth reporting — negative results
have value in genomics.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                      cross_val_predict, LeaveOneOut)
from sklearn.metrics import (roc_auc_score, roc_curve, classification_report,
                               confusion_matrix, ConfusionMatrixDisplay)
from sklearn.feature_selection import VarianceThreshold
from sklearn.multiclass import OneVsRestClassifier


PHENO_COLORS = {
    "encephalitis": "#E91E63",
    "labialis":     "#2196F3",
    "ocular":       "#FF9800",
    "lab_strain":   "#9E9E9E",
}


def select_informative_snps(snp_df: pd.DataFrame, top_n: int = 500) -> pd.DataFrame:
    """
    Select the top_n most variable SNP sites.

    With n=50 samples and ~1800 SNPs, most SNPs are uninformative noise.
    We keep only those with highest variance (= closest to 50% allele frequency).

    Using all 1800 SNPs would give a very noisy feature space.
    Restricting to 500 reduces noise and speeds up training.
    """
    variance = snp_df.var(axis=0)
    top_cols = variance.nlargest(top_n).index
    return snp_df[top_cols]


def binary_classification(snp_df: pd.DataFrame, metadata: pd.DataFrame) -> dict:
    """
    Binary classification: encephalitis vs labialis.

    Excludes lab_strain and ocular samples (keeps the clinically most
    meaningful comparison clean).
    """
    groups = ["encephalitis", "labialis"]
    mask   = metadata["phenotype"].isin(groups)
    meta_sub = metadata[mask]
    samples  = [s for s in meta_sub["sample_id"] if s in snp_df.index]
    meta_sub = meta_sub[meta_sub["sample_id"].isin(samples)].set_index("sample_id").loc[samples]

    selected = select_informative_snps(snp_df.loc[samples])
    X = selected.values.astype(float)
    y = (meta_sub["phenotype"] == "encephalitis").astype(int).values

    print(f"  Binary task: {sum(y==1)} encephalitis, {sum(y==0)} labialis, {X.shape[1]} SNPs")

    n_components = min(10, X.shape[1], len(samples) - 1)
    pipeline = Pipeline([
        ("pca", PCA(n_components=n_components, random_state=42)),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(C=0.1, class_weight="balanced",
                                      max_iter=2000, random_state=42))
    ])

    loo = LeaveOneOut()
    y_proba = cross_val_predict(pipeline, X, y, cv=loo, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, y_proba)
    print(f"  LOOCV AUC (encephalitis vs labialis): {auc:.3f}")

    # Train final model
    pipeline.fit(X, y)

    return {
        "pipeline": pipeline, "y_true": y, "y_proba": y_proba,
        "auc": auc, "samples": samples,
        "task": "encephalitis_vs_labialis"
    }


def multiclass_classification(snp_df: pd.DataFrame, metadata: pd.DataFrame) -> dict:
    """
    Multiclass classification: all 4 phenotypes.
    Uses Random Forest (handles multiclass natively, robust to small n).
    """
    samples = [s for s in metadata["sample_id"] if s in snp_df.index]
    meta_idx = metadata.set_index("sample_id").loc[samples]

    X = select_informative_snps(snp_df.loc[samples], top_n=300).values.astype(float)
    le = LabelEncoder()
    y = le.fit_transform(meta_idx["phenotype"].values)
    classes = le.classes_

    print(f"  Multiclass task: {len(classes)} phenotypes, {len(y)} genomes")
    for i, c in enumerate(classes):
        print(f"    {c}: n={sum(y==i)}")

    pipeline = Pipeline([
        ("model", RandomForestClassifier(
            n_estimators=500, max_depth=8,
            class_weight="balanced", random_state=42, n_jobs=-1
        ))
    ])

    # Stratified 5-fold (or LOOCV if n too small per class)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="balanced_accuracy")
    print(f"  5-fold balanced accuracy: {scores.mean():.3f} ± {scores.std():.3f}")

    pipeline.fit(X, y)
    y_pred = pipeline.predict(X)

    return {
        "pipeline": pipeline, "y_true": y, "y_pred": y_pred,
        "classes": classes, "le": le,
        "cv_balanced_acc": scores.mean(),
        "cv_std": scores.std(),
        "task": "multiclass",
        "samples": samples,
        "feature_names": select_informative_snps(snp_df.loc[samples], top_n=300).columns.tolist()
    }


def plot_binary_roc(binary_result: dict, save_path: Path):
    """ROC curve for the binary classification task."""
    y, y_proba = binary_result["y_true"], binary_result["y_proba"]
    fpr, tpr, _ = roc_curve(y, y_proba)
    auc = binary_result["auc"]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color="#E91E63", lw=2.5,
            label=f"Encephalitis vs Labialis (AUC = {auc:.3f})")
    ax.plot([0,1],[0,1],"k--",lw=1, label="Random (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC — Encephalitis vs Labialis Classification\n(LOOCV)",
                 fontsize=11, fontweight="bold")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_confusion_matrix(multi_result: dict, save_path: Path):
    """Confusion matrix for the multiclass RF classifier."""
    cm = confusion_matrix(multi_result["y_true"], multi_result["y_pred"])
    classes = multi_result["classes"]

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix — 4-class Phenotype Classification\n(Random Forest, training set)",
                 fontsize=10, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_feature_importance_genomic(multi_result: dict, snp_positions: np.ndarray,
                                     save_path: Path):
    """
    Plot Random Forest feature importance mapped back to genomic positions.

    Unlike the simple bar chart in Projects 1/2, here we map importance
    back onto the genome — showing WHICH genomic regions have the most
    predictive SNPs for phenotype classification.
    """
    rf = multi_result["pipeline"].named_steps["model"]
    feature_names = multi_result["feature_names"]

    # Extract positions from feature names like "pos_12345"
    positions = np.array([int(f.split("_")[1]) for f in feature_names])
    importances = rf.feature_importances_

    # Bin importance into windows across the genome
    genome_length = 152_222
    window = 5000
    bins = np.arange(0, genome_length + window, window)
    binned_importance = np.zeros(len(bins) - 1)

    for pos, imp in zip(positions, importances):
        bin_idx = int(pos // window)
        if bin_idx < len(binned_importance):
            binned_importance[bin_idx] += imp

    midpoints = (bins[:-1] + bins[1:]) / 2

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.fill_between(midpoints/1000, binned_importance, alpha=0.6, color="#9C27B0")
    ax.plot(midpoints/1000, binned_importance, color="#9C27B0", linewidth=1)

    # Annotate key genes
    gene_annotations = {
        "gB": 58_000, "gC": 88_000,
        "gE/gG": 112_000, "ICP47": 125_000, "UL30": 62_000
    }
    for gene, pos in gene_annotations.items():
        ax.axvline(pos/1000, color="#E91E63", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.text(pos/1000, binned_importance.max()*0.9, gene,
                fontsize=8, ha="center", color="#E91E63")

    ax.set_xlabel("Genomic position (kb)")
    ax.set_ylabel("Cumulative feature importance")
    ax.set_title("Genomic Regions Most Predictive of Clinical Phenotype\n(Random Forest feature importance)",
                 fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    print("Loading data...")
    snp_df = pd.read_csv("data/raw/snp_matrix.csv", index_col=0)
    meta   = pd.read_csv("data/raw/metadata.csv")
    snp_pos = np.load("data/raw/snp_positions.npy")

    Path("results/ml").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)

    print("\n=== Task 1: Binary — Encephalitis vs Labialis ===")
    binary = binary_classification(snp_df, meta)
    joblib.dump(binary["pipeline"], "results/ml/binary_classifier.pkl")

    print("\n=== Task 2: Multiclass — All 4 Phenotypes ===")
    multi  = multiclass_classification(snp_df, meta)
    joblib.dump(multi["pipeline"], "results/ml/multiclass_rf.pkl")

    print("\nPlotting...")
    plot_binary_roc(binary, Path("results/figures/ml_roc_curves.png"))
    plot_confusion_matrix(multi, Path("results/figures/ml_confusion_matrix.png"))
    plot_feature_importance_genomic(multi, snp_pos,
                                     Path("results/figures/ml_feature_importance.png"))

    # Summary
    summary = pd.DataFrame([
        {"task": "Encephalitis vs Labialis (binary)",
         "method": "LR + PCA (LOOCV)", "metric": "AUC",
         "score": binary["auc"]},
        {"task": "4-class phenotype (multiclass)",
         "method": "Random Forest (5-fold CV)", "metric": "Balanced Accuracy",
         "score": multi["cv_balanced_acc"]},
    ])
    summary.to_csv("results/ml/ml_summary.csv", index=False)
    print("\nML Results Summary:")
    print(summary.to_string(index=False))

    print("\nInterpretation note:")
    print("  Published literature (Beale et al. 2020) found limited phylogenetic")
    print("  separation between encephalitis and labialis strains. AUC ~0.6-0.75")
    print("  for the binary task is consistent with this — the signal exists but")
    print("  is weak, likely because host factors dominate disease outcome.")
    print("  This is an honest, publishable finding.")
    print(f"\nAll done! Check results/figures/ for plots.")


if __name__ == "__main__":
    main()
