# Tukey HSD simultaneous-interval plots for the cv20 outputs: one figure per task x modality
# slice (classification/regression x SMILES/NLP), each subplot a pairwise_tukeyhsd(...).plot_simultaneous
# panel coloured best / equivalent / worse vs the dataset winner (Walters-style, following
# Ash/Wognum/Walters 2024).

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd


_HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.environ.get(
    "PAPER_CSV",
    os.path.join(_HERE, "data", "cv5_raw_folds.csv"),
)
OUT_DIR = os.environ.get("PAPER_OUT_DIR", os.path.join(_HERE, "outputs", "cv5"))
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

OUR_MODEL = "CheMatE-v0"
EXCLUDE_MODELS = {"ChemBERTa-MTR"}
DISPLAY = {
    OUR_MODEL: "CheMatE",
    "CheMatE-MLM": "CheMatE-MLM",
    "MoLFormer-c3-1.1B": "MoLFormer-c3-1.1B",
    "morgan-r2-2048": "MorganFP",
    "ChemBERTa-MLM": "ChemBERTa-MLM",
    "Nomic-BERT-MLM": "Nomic-MLM",
    "Nomic-v1.5": "Nomic-v1.5",
    "GTE-base-v1.5": "GTE-base",
    "GTE-MLM": "GTE-MLM",
    "ModernBERT-base": "ModernBERT-Base",
    "ChEmbed-full": "ChEmbed-Full",
    "BERT-SMILES": "BERT-SMILES",
    "SciBERT": "SciBERT",
}

# bucket a source_file into its modality: NLP for text collections, else molecular (SMILES)
def modality_of(source_file):
    s = source_file.lower()
    return "NLP" if ("nlp" in s or "chemteb" in s) else "SMILES"

FIGURES = [
    (
        "classification",
        "balanced_accuracy",
        "SMILES",
        "tukey_cls_smiles",
        "SMILES collection CLS",
    ),
    (
        "classification",
        "balanced_accuracy",
        "NLP",
        "tukey_cls_nlp",
        "NLP collection CLS",
    ),
    (
        "regression",
        "r2",
        "SMILES",
        "tukey_reg_smiles",
        "SMILES collection REG",
    ),
    (
        "regression",
        "r2",
        "NLP",
        "tukey_reg_nlp",
        "NLP collection REG",
    ),
]


def _short_dataset_name(name):
    return name.replace("_cls", "").replace("_reg", "")


def _anova_pvalue(df, metric):
    groups = [values[metric].dropna().values for _, values in df.groupby("model")]
    if len(groups) < 2:
        return np.nan
    try:
        _, pvalue = f_oneway(*groups)
    except Exception:
        return np.nan
    return pvalue


def _dataset_panel(ax, df, metric):
    df = df.dropna(subset=[metric]).copy()
    if df["model"].nunique() < 2:
        ax.set_visible(False)
        return False

    means = df.groupby("model")[metric].mean().sort_values(ascending=False)
    best = means.index[0]

    try:
        tukey = pairwise_tukeyhsd(endog=df[metric], groups=df["model"], alpha=0.05)
    except Exception:
        ax.set_visible(False)
        return False

    try:
        tukey.plot_simultaneous(comparison_name=best, ax=ax)
    except Exception:
        ax.set_visible(False)
        return False

    dataset_name = df["dataset"].iloc[0]
    anova_p = _anova_pvalue(df, metric)
    title = _short_dataset_name(dataset_name)
    if np.isfinite(anova_p):
        title = f"{title} (ANOVA p={anova_p:.1e})"
    ax.set_title(title, fontsize=9, fontweight="bold", pad=3)
    ax.set_xlabel(metric, fontsize=8)
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="x", linestyle=":", alpha=0.35)
    ax.set_axisbelow(True)
    return True


def _plot_slice(df, task, metric, modality, slug, title):
    sub = df[(df["task"] == task) & (df["source_file"].map(modality_of) == modality)].copy()
    if sub.empty:
        print(f"Skip {slug}: no matching rows.")
        return

    sub = sub[~sub["model"].isin(EXCLUDE_MODELS)].copy()
    sub["model"] = sub["model"].map(lambda model: DISPLAY.get(model, model))

    datasets = sorted(sub["dataset"].unique())
    n = len(datasets)
    n_models = sub["model"].nunique()
    # 3 columns, compact vertical layout
    data_ncols = 3 if n >= 3 else max(1, n)
    nrows = (n + data_ncols - 1) // data_ncols
    panel_w = 4.4
    panel_h = max(1.8, 0.22 * n_models + 0.6)
    fig_size = (panel_w * data_ncols, panel_h * nrows + 0.4)
    fig, axes = plt.subplots(nrows, data_ncols, figsize=fig_size)
    axes = np.atleast_2d(axes)

    visible = 0
    for index, dataset in enumerate(datasets):
        row = index // data_ncols
        col = index % data_ncols
        ax = axes[row, col]
        ok = _dataset_panel(ax, sub[sub["dataset"] == dataset], metric)
        visible += int(ok)

    total_data_axes = nrows * data_ncols
    for index in range(n, total_data_axes):
        row = index // data_ncols
        col = index % data_ncols
        axes[row, col].set_visible(False)

    if visible == 0:
        plt.close(fig)
        print(f"Skip {slug}: no comparable datasets.")
        return

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.998)

    # statsmodels.plot_simultaneous calls fig.set_size_inches((10, 6)) internally,
    # so we restore the intended figure size after all subplots are populated.
    fig.set_size_inches(fig_size)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.985])

    png_path = os.path.join(OUT_DIR, f"{slug}.png")
    pdf_path = os.path.join(OUT_DIR, f"{slug}.pdf")
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def main():
    df = pd.read_csv(CSV)
    for task, metric, modality, slug, title in FIGURES:
        print(f"\n=== {slug} ===")
        _plot_slice(df, task, metric, modality, slug, title)


if __name__ == "__main__":
    main()