import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, r2_score
from scipy.stats import f_oneway
import matplotlib.cm as cm
import ast
from scipy.stats import f_oneway

METHODS = [
    "ChemBERTa-MLM", "MoLFormer", "SciBERT_uncased", "SciBERT_cased",
    "ModernBERT", "CheModernBERT", "Matryoshka-chembed"
]

def _melt_for_anova(series: pd.Series, methods: list):
    """Helper to prepare a row of the results DataFrame for statistical tests."""
    wide = pd.DataFrame({m: series[m] for m in methods})
    return wide.melt(var_name="method", value_name=series.name or "score")

def _anova_pval(long_df: pd.DataFrame):
    """Calculates the ANOVA p-value from a long-format DataFrame."""
    value_col = long_df.columns[1] # Get the name of the score column
    groups = [g[value_col].values for _, g in long_df.groupby("method")]
    groups = [g for g in groups if len(g) > 1]
    if len(groups) < 2:
        return 1.0 # Cannot perform ANOVA
    return f_oneway(*groups)[1]

def plot_advanced_errorbar_grid(results_df: pd.DataFrame, output_path: str, metric_name: str):
    """
    Creates and saves a grid of error bar plots for each task, including ANOVA.
    """
    methods = results_df.columns.tolist()
    assays = results_df.index.tolist()

    print(f"\nGenerating advanced error bar grid plot to '{output_path}'...")

    cmap = cm.get_cmap("plasma_r")
    best_c = cmap(0.90)
    worst_c = cmap(0.10)
    other_c = "lightgray"

    n = len(assays)
    ncols = 1 if n <= 4 else 2
    nrows = (n + ncols - 1) // ncols
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4 * nrows), squeeze=False)
    axes = axes.flatten()

    for ax, assay in zip(axes, assays):
        row_series = results_df.loc[assay]
        row_series.name = metric_name

        long_df = _melt_for_anova(row_series, methods)
        grouped = long_df.groupby("method")
        
        value_col = long_df.columns[1]
        means = grouped[value_col].mean()
        stds = grouped[value_col].std()
        
        best_method = means.idxmax()
        worst_method = means.idxmin()
        pval = _anova_pval(long_df)

        for i, method in enumerate(methods):
            x, err = means.get(method, 0), stds.get(method, 0)
            color = best_c if method == best_method else worst_c if method == worst_method else other_c
            ax.errorbar(x, i, xerr=err, fmt="o", color=color, capsize=4, markersize=6, markeredgewidth=1.5)

        ax.axvline(means.mean(), color="gray", linestyle="--", linewidth=1)
        ax.axvline(means[best_method], color=best_c, linestyle="--", linewidth=1)

        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods)
        ax.invert_yaxis()
        ax.set_xlabel(f"Mean {metric_name}")
        ax.set_title(f"{assay} (ANOVA p={pval:.3f})")
        ax.grid(False)

    for ax in axes[len(assays):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    print(f"Saved advanced error bar plot to {output_path}")
    plt.close()

