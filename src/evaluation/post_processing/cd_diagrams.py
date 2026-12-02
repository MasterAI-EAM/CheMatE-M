"""
Critical Difference diagrams via Friedman omnibus + Nemenyi post-hoc.
Follows Demšar (2006), "Statistical Comparisons of Classifiers over Multiple Data Sets", JMLR.

Produces two CD diagrams per task:
  - Variant A: all datasets, excluding models that can't run on text/materials datasets
  - Variant B: all models, restricted to the molecular subset where every model has scores

Inputs:  CSV with columns: task, dataset, model, fold, <metric>
Outputs: PNG + PDF CD diagrams, XLSX with ranks and Nemenyi p-values

Dependencies: pandas, numpy, matplotlib, scipy, scikit-posthocs
    pip install scikit-posthocs
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, wilcoxon
import scikit_posthocs as sp
from itertools import combinations

import os
# ======== CONFIG ========
_HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.environ.get(
    "PAPER_CSV",
    os.path.join(_HERE, "data", "cv5_raw_folds.csv"),
)
OUT_DIR = os.environ.get("PAPER_OUT_DIR", os.path.join(_HERE, "outputs", "cv5"))
os.makedirs(OUT_DIR, exist_ok=True)
# Models that can't be run on text/non-SMILES datasets (i.e. missing on some datasets)
SMILES_ONLY = {"morgan-r2-2048", "chemeleon"}
OUR_MODEL = "CheMatE_v0_matryoshka_filtered_ep_1"
EXCLUDE_FROM_PLOTS = {"ChemBERTa-MTR"}
ALPHA = 0.05
DISPLAY = {
    OUR_MODEL: "CheMatE",
    "MoLFormer-c3-1.1B": "MoLFormer-c3-1.1B",
    "no-smiles-lr5e4-ep1": "x25 ep1",
    "no-smiles-lr5e4-ep5": "x25 ep5",
    "no-smiles-lr5e4-ep10": "x25 ep10",
    "morgan-r2-2048": "MorganFP",
    "chemeleon": "CheMeleon",
    "ChemBERTa-MLM": "ChemBERTa-MLM",
    "ChemBERTa-MTR": "ChemBERTa-MTR",
    "Nomic-BERT-MLM": "Nomic-MLM",
    "Nomic-v1.5": "Nomic-v1.5",
    "GTE-base-v1.5": "GTE-base",
    "GTE-MLM": "GTE-MLM",
    "ModernBERT-base": "ModernBERT-Base",
    "ChEmbed-full": "ChEmbed-Full",
    "BERT-SMILES": "BERT-SMILES",
    "SciBERT": "SciBERT",
}
CLASSIFICATION_SMILES_SOURCES = {
    "classification_smiles_gpt_challenge.csv",
    "classification_smiles_moleculenet.csv",
    "classification_smiles_polaris_tdc.csv",
}
CLASSIFICATION_NLP_SOURCES = {
    "classification_chemteb.csv",
    "classification_nlp_biomedical.csv",
    "classification_nlp_gpt_challenge.csv",
    "classification_nlp_scientific.csv",
}
REGRESSION_SMILES_SOURCES = {
    "regression_gpt_challenge.csv",
    "regression_moleculenet.csv",
    "regression_polaris_certified.csv",
    "regression_polaris_tdc.csv",
}
REGRESSION_NLP_SOURCES = {
    "regression_nlp_gpt_challenge.csv",
    "regression_nlp_materials.csv",
}
# Metrics per task (higher is better)
TASKS = [
    ("classification", "balanced_accuracy", "Classification (balanced accuracy)", "cd_cls"),
    ("regression",     "r2",                "Regression (R²)",                    "cd_reg"),
]
# ========================


def _pastelize(color, blend=0.45):
    r, g, b, a = color
    return (
        r + (1.0 - r) * blend,
        g + (1.0 - g) * blend,
        b + (1.0 - b) * blend,
        a,
    )


def _maximal_cliques(adj_df, alpha=ALPHA):
    nodes = list(adj_df.index)
    adj = {a: {b: (a == b) or adj_df.loc[a, b] > alpha for b in nodes} for a in nodes}
    cliques = []
    for size in range(len(nodes), 1, -1):
        for combo in combinations(nodes, size):
            if all(adj[a][b] for a, b in combinations(combo, 2)):
                clique = set(combo)
                if not any(clique.issubset(existing) for existing in cliques):
                    cliques.append(clique)
    return cliques


def _assign_slots(cliques, y_by_model):
    intervals = [(min(y_by_model[m] for m in c), max(y_by_model[m] for m in c), c) for c in cliques]
    intervals.sort(key=lambda iv: (iv[0], iv[1]))
    slots = []
    result = []
    for y_lo, y_hi, clique in intervals:
        placed = False
        for idx, end in enumerate(slots):
            if y_lo > end:
                slots[idx] = y_hi
                result.append((idx, y_lo, y_hi, clique))
                placed = True
                break
        if not placed:
            slots.append(y_hi)
            result.append((len(slots) - 1, y_lo, y_hi, clique))
    return result


def run_cd(pivot, title, ax):
    """Compute ranks + Friedman + Nemenyi and draw a bar-style Demsar panel on `ax`."""
    ranks = pivot.rank(axis=1, ascending=False, method="min")  # rank 1 = best, rank per dataset
    avg_ranks = ranks.mean().sort_values() # mean rank for each model across models
    if pivot.shape[1] == 2: # only if we wanna do Wilcoxon for 2 models instead of Friedman+Nemenyi
        left, right = pivot.columns
        stat, pval = wilcoxon(pivot[left].values, pivot[right].values, zero_method="wilcox")
        nemenyi = pd.DataFrame(
            [[1.0, pval], [pval, 1.0]],
            index=pivot.columns,
            columns=pivot.columns,
        )
        subtitle = f"{title} | paired Wilcoxon p={pval:.3g}"
    else: # this is the demsar case with 3+ models, do Friedman + Nemenyi
        _, pval = friedmanchisquare(*[pivot[m].values for m in pivot.columns]) # omnibus Friedman test to get p-value for null hypothesis of equal performance across all models
        nemenyi = sp.posthoc_nemenyi_friedman(pivot.values) # pairwise Nemenyi post-hoc test to get p-values for each pair of models
        nemenyi.index = nemenyi.columns = pivot.columns # make sure the order matches avg_ranks for later plotting
        subtitle = title

    models = list(avg_ranks.index)
    n_models = len(models)
    y_pos = np.arange(n_models)[::-1]
    y_by_model = dict(zip(models, y_pos))
    cmap_vals = np.linspace(0.08, 0.72, max(n_models, 2))
    colors = [_pastelize(plt.cm.plasma(v)) for v in cmap_vals]

    bars = ax.barh(y_pos, avg_ranks.values - 1.0, left=1.0, color=colors, edgecolor="white", height=0.72)
    for model, bar in zip(models, bars):
        if model == OUR_MODEL:
            bar.set_edgecolor("black")
            bar.set_linewidth(1.0)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([DISPLAY.get(model, model) for model in models], fontsize=15)
    for model, tick in zip(models, ax.get_yticklabels()):
        if model == OUR_MODEL:
            tick.set_fontweight("bold")
    ax.set_xlabel("Mean rank", fontsize=15)
    ax.set_title(subtitle, fontsize=16, pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.35)
    ax.set_axisbelow(True)

    cliques = [clique for clique in _maximal_cliques(nemenyi) if len(clique) >= 2]
    placed = _assign_slots(cliques, y_by_model)
    max_rank = avg_ranks.max()
    slot_w = 0.1 * (max_rank - 1.0) if max_rank > 1.0 else 0.1
    n_slots = (max(p[0] for p in placed) + 1) if placed else 0
    left_margin = 1.0 - (n_slots + 1) * slot_w if n_slots else 0.75
    ax.set_xlim(left_margin, max(max_rank * 1.04, 2.0))

    for slot, y_lo, y_hi, clique in placed:
        x = left_margin + (slot + 0.5) * slot_w
        ax.plot([x, x], [y_lo, y_hi], color="0.25", lw=0.9, solid_capstyle="round") # vertical line for the clique
        for model in clique:
            y = y_by_model[model]
            ax.plot([x, x + slot_w * 0.25], [y, y], color="0.25", lw=0.9) # horizontal tick from clique line to the right

    ax.axvline(1, color="black", lw=0.5)
    xticks = np.arange(1, int(np.ceil(max_rank)) + 1)
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(int(tick)) for tick in xticks], fontsize=14)

    inside_pad = 0.12 * (max_rank - 1.0) / 10 if max_rank > 1.0 else 0.05
    for model, bar, rank_value in zip(models, bars, avg_ranks.values):
        tip = bar.get_x() + bar.get_width()
        y = bar.get_y() + bar.get_height() / 2
        ax.text(
            tip - inside_pad,
            y,
            f"{rank_value:.1f}",
            va="center",
            ha="right",
            fontsize=12,
            fontweight="bold",
            color="black",
        )

    return avg_ranks, nemenyi, pval


def _panel_pivot(df, task, metric, sources):
    sub = df[(df["task"] == task) & (df["source_file"].isin(sources))].copy()
    if sub.empty:
        return None
    summary = sub.groupby(["dataset", "model"])[metric].mean().reset_index()
    pivot = summary.pivot(index="dataset", columns="model", values=metric)
    pivot = pivot.drop(columns=[model for model in EXCLUDE_FROM_PLOTS if model in pivot.columns])
    pivot = pivot.dropna(axis=1)
    if pivot.shape[0] < 2 or pivot.shape[1] < 2:
        return None
    return pivot


def _modality_pivot(df, modality_sources):
    """Pool classification + regression rows for a modality.

    Each row's score is balanced_accuracy (cls) or r2 (reg). Ranks are computed
    per (dataset, task), so the metric is never compared across rows — only ranks
    are averaged, which is metric-free.
    """
    sub = df[df["source_file"].isin(modality_sources)].copy()
    if sub.empty:
        return None
    sub["score"] = np.nan
    if "balanced_accuracy" in sub.columns:
        cls_mask = sub["task"] == "classification"
        sub.loc[cls_mask, "score"] = sub.loc[cls_mask, "balanced_accuracy"]
    if "r2" in sub.columns:
        reg_mask = sub["task"] == "regression"
        sub.loc[reg_mask, "score"] = sub.loc[reg_mask, "r2"]
    sub = sub.dropna(subset=["score"])
    if sub.empty:
        return None
    summary = sub.groupby(["dataset", "task", "model"])["score"].mean().reset_index()
    summary["panel_row"] = summary["dataset"] + " [" + summary["task"].str[:3] + "]"
    pivot = summary.pivot(index="panel_row", columns="model", values="score")
    pivot = pivot.drop(columns=[model for model in EXCLUDE_FROM_PLOTS if model in pivot.columns])
    pivot = pivot.dropna(axis=1)
    if pivot.shape[0] < 2 or pivot.shape[1] < 2:
        return None
    return pivot


def export_split_panels(df):
    rank_records = []

    has_classification = not df[df["task"] == "classification"].empty
    has_regression = not df[df["task"] == "regression"].empty

    if has_classification and has_regression:
        panel_specs = [
            ("classification", "balanced_accuracy", "Cls: SMILES", CLASSIFICATION_SMILES_SOURCES),
            ("classification", "balanced_accuracy", "Cls: NLP", CLASSIFICATION_NLP_SOURCES),
            ("regression", "r2", "Reg: SMILES", REGRESSION_SMILES_SOURCES),
            ("regression", "r2", "Reg: NLP", REGRESSION_NLP_SOURCES),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))
        axes = axes.flatten()
        save_prefix = os.path.join(OUT_DIR, "cd_split_2x2")
        title = "Workshop split Demsar ranks by modality"
    elif has_regression:
        panel_specs = [
            ("regression", "r2", "Reg: SMILES", REGRESSION_SMILES_SOURCES),
            ("regression", "r2", "Reg: NLP", REGRESSION_NLP_SOURCES),
        ]
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
        save_prefix = os.path.join(OUT_DIR, "cd_split_1x2")
        title = "Regression split Demsar ranks by modality"
    else:
        return

    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    for ax, (task, metric, panel_title, sources) in zip(axes, panel_specs):
        pivot = _panel_pivot(df, task, metric, sources)
        if pivot is None:
            ax.set_visible(False)
            continue
        avg_ranks, _, pval = run_cd(pivot, f"{panel_title} ({pivot.shape[0]})", ax)
        for model, avg_rank in avg_ranks.items():
            rank_records.append({
                "panel": panel_title,
                "task": task,
                "model": DISPLAY.get(model, model),
                "avg_rank": avg_rank,
                "friedman_p": pval,
            })

    if len(axes) > len(panel_specs):
        for ax in axes[len(panel_specs):]:
            ax.set_visible(False)

    fig.tight_layout()
    fig.savefig(f"{save_prefix}.png", dpi=180, bbox_inches="tight")
    fig.savefig(f"{save_prefix}.pdf", bbox_inches="tight")
    plt.close(fig)

    if rank_records:
        pd.DataFrame(rank_records).to_csv(f"{save_prefix}_ranks.csv", index=False)


def export_modality_panels(df):
    """1x2 CD diagram pooling cls+reg per modality (SMILES vs NLP).

    Boosts statistical power vs the 2x2 split by grouping all datasets of a
    modality into one panel. Ranks are computed per (dataset, task) so mixing
    metrics is safe — only ranks (not raw scores) are averaged across rows.
    """
    rank_records = []
    smiles_sources = CLASSIFICATION_SMILES_SOURCES | REGRESSION_SMILES_SOURCES
    nlp_sources = CLASSIFICATION_NLP_SOURCES | REGRESSION_NLP_SOURCES

    panel_specs = [
        ("SMILES", smiles_sources),
        ("NLP", nlp_sources),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    save_prefix = os.path.join(OUT_DIR, "cd_split_1x2_modality")

    for ax, (modality, sources) in zip(axes, panel_specs):
        pivot = _modality_pivot(df, sources)
        if pivot is None:
            ax.set_visible(False)
            continue
        avg_ranks, _, pval = run_cd(pivot, f"{modality} ({pivot.shape[0]})", ax)
        for model, avg_rank in avg_ranks.items():
            rank_records.append({
                "panel": modality,
                "model": DISPLAY.get(model, model),
                "avg_rank": avg_rank,
                "friedman_p": pval,
            })

    fig.tight_layout()
    fig.savefig(f"{save_prefix}.png", dpi=180, bbox_inches="tight")
    fig.savefig(f"{save_prefix}.pdf", bbox_inches="tight")
    plt.close(fig)

    if rank_records:
        pd.DataFrame(rank_records).to_csv(f"{save_prefix}_ranks.csv", index=False)


def analyze_task(df, task, metric, fig_title, out_name):
    sub = df[df["task"] == task].copy()
    # Mean over CV folds
    summary = sub.groupby(["dataset", "model"])[metric].mean().reset_index()
    pivot_full = summary.pivot(index="dataset", columns="model", values=metric)
    pivot_full = pivot_full.drop(columns=[model for model in EXCLUDE_FROM_PLOTS if model in pivot_full.columns])

    # Variant A: drop models with any missing datasets (keep all datasets)
    non_smiles_models = [m for m in pivot_full.columns if m not in SMILES_ONLY]
    pivot_A = pivot_full[non_smiles_models].dropna()

    # Variant B: keep all models, drop datasets where any model is missing
    pivot_B = pivot_full.dropna()

    print(f"\n=== {task.upper()} / {metric} ===")
    print(f"Variant A: {pivot_A.shape[0]} datasets × {pivot_A.shape[1]} models")
    print(f"Variant B: {pivot_B.shape[0]} datasets × {pivot_B.shape[1]} models")

    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))
    avgA, nemA, pA = run_cd(
        pivot_A,
        f"{fig_title} — All {pivot_A.shape[0]} datasets "
        f"(excl. {', '.join(sorted(SMILES_ONLY))})",
        axes[0])
    avgB, nemB, pB = run_cd(
        pivot_B,
        f"{fig_title} — Molecular subset ({pivot_B.shape[0]} datasets), all models",
        axes[1])
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{out_name}.png", dpi=180, bbox_inches="tight")
    plt.savefig(f"{OUT_DIR}/{out_name}.pdf", bbox_inches="tight")
    plt.close()

    print("\nVariant A avg ranks (lower = better):")
    for m, r in avgA.items(): print(f"  {m:45s} {r:.3f}")
    print("\nVariant B avg ranks:")
    for m, r in avgB.items(): print(f"  {m:45s} {r:.3f}")

    return {"A": (pivot_A, avgA, nemA, pA),
            "B": (pivot_B, avgB, nemB, pB)}


def main():
    df = pd.read_csv(CSV)
    results = {}
    for task, metric, title, out_name in TASKS:
        if df[df["task"] == task].empty:
            print(f"Skip {task}: no rows in CSV.")
            continue
        results[task] = analyze_task(df, task, metric, title, out_name)

    if "source_file" in df.columns:
        export_split_panels(df)
        export_modality_panels(df)

    # Save all numeric results
    with pd.ExcelWriter(f"{OUT_DIR}/ranking_results.xlsx") as w:
        for task, res in results.items():
            tag = task[:3]
            for variant, (pivot, avg, nem, p) in res.items():
                shown_avg = avg.rename(index=lambda m: DISPLAY.get(m, m))
                shown_avg.rename("avg_rank").to_frame().to_excel(
                    w, sheet_name=f"{tag}_{variant}_ranks")
                shown_nem = nem.copy()
                shown_nem.index = [DISPLAY.get(m, m) for m in shown_nem.index]
                shown_nem.columns = [DISPLAY.get(m, m) for m in shown_nem.columns]
                shown_nem.to_excel(w, sheet_name=f"{tag}_{variant}_nemenyi")
                shown_pivot = pivot.copy()
                shown_pivot.columns = [DISPLAY.get(m, m) for m in shown_pivot.columns]
                shown_pivot.to_excel(w, sheet_name=f"{tag}_{variant}_scores")
    print(f"\nSaved: ranking_results.xlsx")


if __name__ == "__main__":
    main()
