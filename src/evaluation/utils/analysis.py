import os
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import f_oneway, wilcoxon
from statsmodels.stats.multicomp import pairwise_tukeyhsd

warnings.filterwarnings("ignore")

HIGHER_IS_BETTER = {
    "balanced_accuracy": True, "accuracy": True,
    "f1": True, "f1_macro": True, "f1_weighted": True,
    "auroc": True, "auroc_ovr": True,
    "r2": True,
    "rmse": False, "mae": False, "mse": False,
    "recall@1": True, "recall@5": True, "recall@10": True,
    "mrr@10": True, "ndcg@10": True,
}

REGRESSION_GROUPS = {
    "SMILES MoleculeNet Regression": [
        "ESOL", "FreeSolv", "Lipophilicity",
        "QM9 (alpha)", "QM9 (mu)", "QM9 (A)", "QM9 (B)", "QM9 (C)",
        "QM9 (Homo)", "QM9 (Lumo)", "QM9 (HL Gap)", "QM9 (r2)",
        "QM9 (zpve)", "QM9 (u0)", "QM9 (u298)", "QM9 (h298)",
        "QM9 (g298)", "QM9 (CV)", "QM9 (u0 atom)", "QM9 (u298 atom)",
        "QM9 (h298 atom)", "QM9 (g298 atom)",
    ],
    "SMILES GPT Challenge Regression": [
        "MP tryg.", "MP Molecules", "Dyn. Visc.", "Free E. cyclo",
        "Monomer Densities", "Monomer Rgyr", "Monomer Tg", "Monomer Ecoh",
    ],
    "Polaris TDC Regression": [
        "Caco2 Permeability", "Clearance Hepatocyte", "Clearance Microsome",
        "Half-Life", "VDss (Volume of Distribution)",
        "Lipophilicity (AZ)", "PPBR (AZ)", "LD50 (Zhu)",
    ],
    "Polaris Certified": [
        "ASAP ADMET - HLM", "ASAP ADMET - KSOL", "ASAP ADMET - LogD",
        "ASAP ADMET - MDR1-MDCKII", "ASAP ADMET - MLM",
        "ASAP Potency - MERS-CoV Mpro", "ASAP Potency - SARS-CoV-2 Mpro",
        "Biogen ADME - HLM CLint", "Biogen ADME - RLM CLint",
        "Biogen ADME - MDR1-MDCK ER", "Biogen ADME - Solubility",
        "PKIS2 - EGFR", "PKIS2 - KIT", "PKIS2 - RET", "PKIS2 - LOK", "PKIS2 - SLK",
    ],
    "Polaris Extra": [
        "Biogen ADME - HPPB",
        "Biogen ADME - RPPB",
    ],
    "Polaris MoleculeACE": [
        "CHEMBL1862_Ki", "CHEMBL1871_Ki", "CHEMBL2034_Ki", "CHEMBL2047_EC50",
        "CHEMBL204_Ki", "CHEMBL2147_Ki", "CHEMBL214_Ki", "CHEMBL218_EC50",
        "CHEMBL219_Ki", "CHEMBL228_Ki", "CHEMBL231_Ki", "CHEMBL233_Ki",
        "CHEMBL234_Ki", "CHEMBL235_EC50","CHEMBL236_Ki", "CHEMBL237_EC50",
        "CHEMBL237_Ki", "CHEMBL238_Ki", "CHEMBL239_EC50","CHEMBL244_Ki",
        "CHEMBL262_Ki", "CHEMBL264_Ki", "CHEMBL2835_Ki", "CHEMBL287_Ki",
        "CHEMBL2971_Ki", "CHEMBL3979_EC50","CHEMBL4005_Ki","CHEMBL4203_Ki",
        "CHEMBL4616_EC50","CHEMBL4792_Ki",
    ],
    "NLP GPT Challenge Regression": [
        "Prop. Mg Alloy", "Carbondioxide Adsorption",
        "Carbondioxide Adsorption Biomass derived", "MOFs LCD (Å)",
        "MOFs Pore Volume (cm3-g)", "Gasification Biomass",
        "H2 Storage Cap. Heat Formation", "Photocat. CO2",
        "Stability Gas Sensors", "Thermal Desalination",
        "Thermal Desalination 2", "Yield of Catalytic Isomerization",
    ],
    "NLP Materials Science Regression": [
        "TextEdge Band Gap (eV)", "TextEdge Volume (log A3)", "AFLOW Band Gap (eV)",
    ],
}

RETRIEVAL_GROUPS = {
    "SMILES Retrieval": [
        "SmallCoconutRetrieval",
        "ChEBI-20 desc→SMILES",
        "ChEBI-20 SMILES→desc",
    ],
    "NLP Retrieval": [
        "ChemRxivRetrieval",
        "ChemHotpotQARetrieval",
        "ChemNQRetrieval",
        "SciFact",
    ],
}

CLASSIFICATION_GROUPS = {
    "SMILES MoleculeNet": [
        "BACE", "Clintox FDA", "Clintox CT", "HIV",
        "Hepatobiliary disorders", "Endocrine disorders",
        "Metabolism and nutrition disorders",
        "Musculoskeletal and connective tissue disorders",
        "Eye disorders", "Vascular disorders", "Gastrointestinal disorders",
        "Skin and subcutaneous tissue disorders",
        "General disorders and administration site conditions",
        "Infections and infestations", "Investigations",
        "Renal and urinary disorders",
        "Reproductive system and breast disorders",
        "Respiratory, thoracic and mediastinal disorders",
        "Nervous system disorders", "Cardiac disorders",
        "Blood and lymphatic system disorders", "Psychiatric disorders",
        "Neoplasms benign, malignant and unspecified (incl cysts and polyps)",
        "Injury, poisoning and procedural complications",
        "Ear and labyrinth disorders",
        "Congenital, familial and genetic disorders",
        "Immune system disorders",
        "Pregnancy, puerperium and perinatal conditions",
        "Social circumstances", "Surgical and medical procedures",
        "Product issues",
    ],
    "SMILES GPT Challenge": [
        "E. Coh. (Monomer)", "Tg (Monomer)", "R_gyr (Monomer)",
        "Densities (Monomer)", "Visc. Density", "BBBP",
        "Synthesability", "Cycloadd. Energy", "Free Energy Cleavage",
    ],
    "Polaris TDC Classification": [
        "CYP2C9 Inhibition", "CYP3A4 Inhibition", "hERG Cardiotoxicity",
        "CYP2D6 Substrate", "CYP2C9 Substrate", "CYP3A4 Substrate",
        "DILI", "Ames Mutagenicity", "Bioavailability (Ma)", "PGP (Broccatelli)",
        "HIA (Oral Absorption)", "BBB Penetration", "CYP2D6 Inhibition",
    ],
    "NLP GPT Challenge Classification": [
        "Struct. of NP", "Prop. Mg Alloy",
        "Carbondioxide Adsorption", "CO2 ads. of Bio-Adsorbents",
        "Gas Uptake MOFs", "Gas Diffusion MOFs",
        "H2 Storage Cap.", "Stability Gas Sensors",
        "Success of MOF Synthesis",
        "Thermal Desalination 2", "Thermal Desalination",
        "Gasification Biomass",
        "Wiki Easy (10)", "Wiki Medium (5)", "Wiki Easy (5)",
        "Products Nuclear Fission", "Salts & Semicond. (2)",
        "Biolum. & Neurochem. (2)", "Comput. & Spectro. (2)",
        "Crystallo. & Chromato. (2)", "Greenhouse & Enantiopure (2)",
        "Wiki Special (2)", "Biolum. & Luminescence (2)",
    ],
    "NLP Scientific Classification": [
        "ADE Corpus", "ArXiv Categories", "GAD Gene-Disease",
        "Hallmarks of Cancer", "Health Fact", "SciCite Citation Intent",
        "SciRepEval Field of Study",
    ],
    "NLP Biomedical Classification": [
        "PubMedQA",
    ],
    "ChemTEB Classification": [
        "WikipediaChemFields",
    ],
}


def load_results(csv_files):
    frames = []
    for path in csv_files:
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, on_bad_lines="skip")
        frames.append(df)
    if not frames:
        raise ValueError("No CSV files found")
    df = pd.concat(frames, ignore_index=True)
    df["model"] = df["model"].replace({"ModernBERT": "ModernBERT-base"})
    return df.drop_duplicates(subset=["dataset", "model", "fold"], keep="last")


def summarize(df, metric, models=None, datasets=None):
    work = df.copy()
    if models is not None:
        work = work[work["model"].isin(models)]
    if datasets is not None:
        work = work[work["dataset"].isin(datasets)]
    summary = (
        work.groupby(["dataset", "model"])[metric]
        .agg(mean="mean", std="std", median="median", count="count")
        .reset_index()
    )
    higher = HIGHER_IS_BETTER.get(metric, True)
    summary["rank"] = summary.groupby("dataset")["mean"].rank(ascending=not higher, method="min")
    return summary.sort_values(["dataset", "rank"]).reset_index(drop=True)


def overall_ranking(summary):
    return (
        summary.groupby("model")
        .agg(mean=("mean", "mean"), std=("mean", "std"),
             mean_rank=("rank", "mean"), n_datasets=("dataset", "nunique"))
        .reset_index()
        .sort_values("mean_rank")
    )


def _palette(models):
    cmap = plt.cm.plasma
    pos = np.linspace(0.0, 0.80, max(len(models), 2))
    colors = ["#{:02x}{:02x}{:02x}".format(int(c[0]*255), int(c[1]*255), int(c[2]*255))
              for c in (cmap(p) for p in pos)]
    return {m: colors[i % len(colors)] for i, m in enumerate(models)}


def winrate(df, metric, groups, models=None):
    summary = summarize(df, metric)
    ds_to_group = {ds: g for g, dss in groups.items() for ds in dss}
    summary["group"] = summary["dataset"].map(ds_to_group)
    summary = summary[summary["group"].notna()]
    winners = summary[summary["rank"] == 1]
    wins = winners.groupby(["group", "model"]).size().reset_index(name="wins")
    total = summary.groupby("group")["dataset"].nunique().reset_index(name="total")
    merged = wins.merge(total, on="group")
    merged["winrate"] = (merged["wins"] / merged["total"] * 100).round(1)
    col_order = models if models is not None else list(summary["model"].unique())
    return (
        merged.pivot(index="group", columns="model", values="winrate")
        .reindex(index=list(groups.keys()), columns=col_order)
        .fillna(0.0)
    )


def statistical_winrate(df, metric, groups, models=None, alpha=0.05, min_folds=3):
    work = df.copy()
    ds_to_group = {ds: g for g, dss in groups.items() for ds in dss}
    work["group"] = work["dataset"].map(ds_to_group)
    work = work[work["group"].notna()]
    all_models = models if models is not None else list(work["model"].unique())
    all_groups = list(groups.keys())
    higher = HIGHER_IS_BETTER.get(metric, True)

    records = []
    for (group, dataset), gdf in work.groupby(["group", "dataset"]):
        folds = {}
        for model, mdf in gdf.groupby("model"):
            s = mdf.set_index("fold")[metric].dropna()
            if len(s) >= min_folds:
                folds[model] = s
        for ma, mb in combinations(list(folds.keys()), 2):
            common = folds[ma].index.intersection(folds[mb].index)
            if len(common) < min_folds:
                continue
            sa, sb = folds[ma][common].values, folds[mb][common].values
            if np.all(sa == sb):
                records += [(group, dataset, ma, mb, False, 1.0),
                            (group, dataset, mb, ma, False, 1.0)]
                continue
            try:
                _, p_ab = wilcoxon(sa, sb, alternative="greater")
                _, p_ba = wilcoxon(sb, sa, alternative="greater")
            except ValueError:
                p_ab = p_ba = 1.0
            a_wins = p_ab < alpha and (sa.mean() > sb.mean() if higher else sa.mean() < sb.mean())
            b_wins = p_ba < alpha and (sb.mean() > sa.mean() if higher else sb.mean() < sa.mean())
            records += [(group, dataset, ma, mb, a_wins, p_ab),
                        (group, dataset, mb, ma, b_wins, p_ba)]

    if not records:
        return pd.DataFrame(0.0, index=all_groups, columns=all_models), pd.DataFrame()

    details = pd.DataFrame(records, columns=["group", "dataset", "model_a", "model_b", "a_wins", "p_value"])
    agg = (
        details.groupby(["group", "model_a"])
        .agg(wins=("a_wins", "sum"), total=("a_wins", "count"))
        .reset_index()
    )
    agg["stat_winrate"] = (agg["wins"] / agg["total"] * 100).round(1)
    pivot = (
        agg.pivot(index="group", columns="model_a", values="stat_winrate")
        .reindex(index=all_groups, columns=all_models)
        .fillna(0.0)
    )
    return pivot, details


def statistical_absolute_win_count(df, metric, groups, models=None, alpha=0.05, min_folds=3):
    """Absolute Wilcoxon win count per group.

    A model wins a dataset only if it has the best mean on that dataset and is
    significantly better than at least one other model under paired Wilcoxon.
    This is the Wilcoxon analogue of `tukey_absolute_winrate`, but returns raw
    counts instead of percentages.
    """
    work = df.copy()
    ds_to_group = {ds: g for g, dss in groups.items() for ds in dss}
    work["group"] = work["dataset"].map(ds_to_group)
    work = work[work["group"].notna()]
    all_models = models if models is not None else list(work["model"].unique())
    all_groups = list(groups.keys())
    higher = HIGHER_IS_BETTER.get(metric, True)

    wins = {g: {m: 0 for m in all_models} for g in all_groups}
    totals = {g: 0 for g in all_groups}

    for (group, dataset), gdf in work.groupby(["group", "dataset"]):
        folds = {}
        for model, mdf in gdf.groupby("model"):
            s = mdf.set_index("fold")[metric].dropna()
            if len(s) >= min_folds:
                folds[model] = s
        if len(folds) < 2:
            continue

        means = {model: series.mean() for model, series in folds.items()}
        best = max(means, key=means.get) if higher else min(means, key=means.get)
        best_series = folds[best]
        best_beats = False

        for other, other_series in folds.items():
            if other == best:
                continue
            common = best_series.index.intersection(other_series.index)
            if len(common) < min_folds:
                continue
            sa = best_series[common].values
            sb = other_series[common].values
            if np.all(sa == sb):
                continue
            try:
                _, p_value = wilcoxon(sa, sb, alternative="greater")
            except ValueError:
                p_value = 1.0
            best_is_better = sa.mean() > sb.mean() if higher else sa.mean() < sb.mean()
            if p_value < alpha and best_is_better:
                best_beats = True
                break

        totals[group] += 1
        if best_beats:
            wins[group][best] += 1

    records = []
    for group in all_groups:
        total = totals[group]
        for model in all_models:
            win_count = wins[group].get(model, 0)
            records.append({
                "group": group,
                "model": model,
                "wins": win_count,
                "total": total,
                "winrate": round(win_count / total * 100, 1) if total > 0 else 0.0,
            })

    details = pd.DataFrame(records)
    pivot = (
        details.pivot(index="group", columns="model", values="wins")
        .reindex(index=all_groups, columns=all_models)
        .fillna(0)
        .astype(int)
    )
    return pivot, details


def plot_ranking(summary, metric, title, save_path):
    ranking = overall_ranking(summary)
    palette = _palette(list(ranking["model"]))
    fig, ax = plt.subplots(figsize=(9, max(4, len(ranking) * 0.5)))
    bars = ax.barh(ranking["model"], ranking["mean_rank"],
                   color=[palette[m] for m in ranking["model"]], alpha=0.85, edgecolor="white")
    for bar, (_, row) in zip(bars, ranking.iterrows()):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                f"mean={row['mean']:.3f} rank={row['mean_rank']:.1f}", va="center", fontsize=8)
    ax.set_xlabel("Mean rank (lower is better)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_heatmap(summary, metric, title, save_path):
    pivot = summary.pivot(index="dataset", columns="model", values="mean").round(4)
    cmap = "RdYlGn" if HIGHER_IS_BETTER.get(metric, True) else "RdYlGn_r"
    fig, ax = plt.subplots(figsize=(14, max(6, len(pivot) * 0.4)))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap=cmap, ax=ax,
                linewidths=0.5, cbar_kws={"label": metric})
    ax.set_title(title, fontsize=12, pad=12)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_winrate_heatmap(pivot, title, save_path):
    cmap = LinearSegmentedColormap.from_list("plasma_clipped", plt.cm.plasma(np.linspace(0.0, 0.80, 256)))
    fig, ax = plt.subplots(figsize=(14, max(3, len(pivot) * 0.8)))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap=cmap, vmin=0, vmax=100, ax=ax,
                linewidths=0.5, linecolor="white")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_count_heatmap(pivot, title, save_path):
    cmap = LinearSegmentedColormap.from_list("plasma_clipped", plt.cm.plasma(np.linspace(0.0, 0.80, 256)))
    vmax = max(float(np.nanmax(pivot.values)) if pivot.size else 0.0, 1.0)
    fig, ax = plt.subplots(figsize=(14, max(3, len(pivot) * 0.8)))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap=cmap, vmin=0, vmax=vmax, ax=ax,
                linewidths=0.5, linecolor="white")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def tukey_winrate(df, metric, groups, models=None, alpha=0.05):
    """Tukey HSD win-rate (as in the CheMeleon paper, arxiv 2506.15792).

    Per dataset: run Tukey HSD on fold-level scores.
    A model is a "winner" if it achieves the best mean OR is statistically
    indistinguishable from the best (not significantly worse, Tukey HSD α=0.05).
    Win rate = % of datasets where the model is a winner, aggregated per group.
    """

    higher = HIGHER_IS_BETTER.get(metric, True)
    ds_to_group = {ds: g for g, dss in groups.items() for ds in dss}
    all_models = models if models is not None else list(df["model"].unique())
    all_groups = list(groups.keys())

    wins = {g: {m: 0 for m in all_models} for g in all_groups}
    totals = {g: 0 for g in all_groups}

    for dataset, ddf in df.groupby("dataset"):
        group = ds_to_group.get(dataset)
        if group is None:
            continue
        ddf = ddf.dropna(subset=[metric])
        present = [m for m in all_models if m in ddf["model"].values]
        if len(present) < 2:
            continue
        fold_scores = ddf[ddf["model"].isin(present)].copy()
        if fold_scores[metric].isna().all():
            continue

        try:
            result = pairwise_tukeyhsd(endog=fold_scores[metric],
                                       groups=fold_scores["model"], alpha=alpha)
        except Exception:
            continue

        means = fold_scores.groupby("model")[metric].mean()
        best = means.idxmax() if higher else means.idxmin()

        # find models significantly worse than best
        tbl = result.summary().data
        headers = tbl[0]
        g1_i, g2_i, rej_i = headers.index("group1"), headers.index("group2"), headers.index("reject")
        sig_worse = set()
        for row in tbl[1:]:
            ma, mb, rejected = row[g1_i], row[g2_i], row[rej_i]
            if not rejected:
                continue
            if ma == best:
                sig_worse.add(mb)
            elif mb == best:
                sig_worse.add(ma)

        # winners = best + all not significantly worse
        totals[group] += 1
        for m in present:
            if m not in sig_worse:
                wins[group][m] += 1

    records = []
    for group in all_groups:
        total = totals[group]
        for m in all_models:
            w = wins[group].get(m, 0)
            records.append({"group": group, "model": m,
                            "winrate": round(w / total * 100, 1) if total > 0 else 0.0})

    pivot = (pd.DataFrame(records)
             .pivot(index="group", columns="model", values="winrate")
             .reindex(index=all_groups, columns=all_models)
             .fillna(0.0))
    return pivot


def tukey_pairwise_winrate(df, metric, groups, models=None, alpha=0.05):
    """Per-group pairwise Tukey HSD win-rate matrices.

    For each group, returns a (n_models x n_models) DataFrame where
    cell (A, B) = % of datasets in that group where A is significantly
    better than B (Tukey HSD, α=0.05). Diagonal = NaN.
    """

    higher = HIGHER_IS_BETTER.get(metric, True)
    ds_to_group = {ds: g for g, dss in groups.items() for ds in dss}
    all_models = models if models is not None else list(df["model"].unique())

    # wins[group][A][B] = number of datasets where A significantly beats B
    group_wins = {g: pd.DataFrame(0, index=all_models, columns=all_models, dtype=float)
                    for g in groups}
    group_totals = {g: 0 for g in groups}

    for dataset, ddf in df.groupby("dataset"):
        group = ds_to_group.get(dataset)
        if group is None:
            continue
        ddf = ddf.dropna(subset=[metric])
        present = [m for m in all_models if m in ddf["model"].values]
        if len(present) < 2:
            continue
        fold_scores = ddf[ddf["model"].isin(present)].copy()
        if fold_scores[metric].isna().all():
            continue

        try:
            result = pairwise_tukeyhsd(endog=fold_scores[metric],
                                       groups=fold_scores["model"], alpha=alpha)
        except Exception:
            continue

        means = fold_scores.groupby("model")[metric].mean()
        tbl = result.summary().data
        headers = tbl[0]
        g1_i, g2_i, rej_i = headers.index("group1"), headers.index("group2"), headers.index("reject")

        group_totals[group] += 1
        for row in tbl[1:]:
            ma, mb, rejected = row[g1_i], row[g2_i], row[rej_i]
            if not rejected or ma not in all_models or mb not in all_models:
                continue
            mean_a, mean_b = means.get(ma, 0), means.get(mb, 0)
            if (higher and mean_a > mean_b) or (not higher and mean_a < mean_b):
                group_wins[group].loc[ma, mb] += 1
            else:
                group_wins[group].loc[mb, ma] += 1

    result_matrices = {}
    for group in groups:
        total = group_totals[group]
        if total == 0:
            result_matrices[group] = pd.DataFrame(np.nan, index=all_models, columns=all_models)
            continue
        mat = (group_wins[group] / total * 100).round(1).copy()
        for index in range(len(mat.index)):
            mat.iat[index, index] = np.nan
        result_matrices[group] = mat

    return result_matrices


def plot_tukey_pairwise_heatmaps(matrices, title, save_path):
    """One pairwise win-rate heatmap per group. Cell (A,B) = % datasets A beats B."""
    cmap = LinearSegmentedColormap.from_list("plasma_clipped", plt.cm.plasma(np.linspace(0.0, 0.80, 256)))
    groups = [g for g, mat in matrices.items() if not mat.isna().all().all()]
    n = len(groups)
    if n == 0:
        return

    n_models = len(next(iter(matrices.values())))
    fig, axes = plt.subplots(1, n, figsize=(n_models * 1.2 * n, max(5, n_models * 0.9)))
    if n == 1:
        axes = [axes]

    for ax, group in zip(axes, groups):
        mat = matrices[group]
        mask = np.eye(len(mat), dtype=bool)
        sns.heatmap(mat, annot=True, fmt=".1f", cmap=cmap, vmin=0, vmax=100,
                    ax=ax, linewidths=0.5, linecolor="white",
                    mask=mask, cbar=False)
        ax.set_title(group, fontsize=10, fontweight="bold")
        ax.set_xlabel("Loses to →", fontsize=8)
        ax.set_ylabel("← Beats", fontsize=8)
        ax.tick_params(axis="x", rotation=40, labelsize=8)
        ax.tick_params(axis="y", rotation=0, labelsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_tukey_winrate_heatmap(pivot, title, save_path):
    """Win-rate heatmap using Tukey HSD definition of winner (best + statistically equivalent)."""
    cmap = LinearSegmentedColormap.from_list("plasma_clipped", plt.cm.plasma(np.linspace(0.0, 0.80, 256)))
    fig, ax = plt.subplots(figsize=(14, max(3, len(pivot) * 0.8)))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap=cmap, vmin=0, vmax=100, ax=ax,
                linewidths=0.5, linecolor="white")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def tukey_absolute_winrate(df, metric, groups, models=None, alpha=0.05):
    """Walters-style absolute win-rate: a model wins a dataset only if it is
    significantly better (Tukey HSD reject=True) than **at least one** other
    model AND has the highest mean on that dataset.

    This is stricter than `tukey_winrate` (which counts equivalence as a win)
    and stricter than the raw `winrate` (which ignores statistical significance).
    Ties at the top that are statistically equivalent are NOT counted as wins.
    """

    higher = HIGHER_IS_BETTER.get(metric, True)
    ds_to_group = {ds: g for g, dss in groups.items() for ds in dss}
    all_models = models if models is not None else list(df["model"].unique())
    all_groups = list(groups.keys())

    wins = {g: {m: 0 for m in all_models} for g in all_groups}
    totals = {g: 0 for g in all_groups}

    for dataset, ddf in df.groupby("dataset"):
        group = ds_to_group.get(dataset)
        if group is None:
            continue
        ddf = ddf.dropna(subset=[metric])
        present = [m for m in all_models if m in ddf["model"].values]
        if len(present) < 2:
            continue
        fold_scores = ddf[ddf["model"].isin(present)].copy()
        if fold_scores[metric].isna().all():
            continue

        try:
            result = pairwise_tukeyhsd(
                endog=fold_scores[metric], groups=fold_scores["model"], alpha=alpha
            )
        except Exception:
            continue

        means = fold_scores.groupby("model")[metric].mean()
        best = means.idxmax() if higher else means.idxmin()

        # parse which pairs are significantly different
        tbl = result.summary().data
        headers = tbl[0]
        g1_i, g2_i, rej_i = (
            headers.index("group1"), headers.index("group2"), headers.index("reject")
        )

        # models that best significantly beats (reject=True + best has better mean)
        best_beats = set()
        for row in tbl[1:]:
            ma, mb, rejected = row[g1_i], row[g2_i], row[rej_i]
            if not rejected:
                continue
            mean_a, mean_b = means.get(ma, np.nan), means.get(mb, np.nan)
            if (higher and mean_a > mean_b) or (not higher and mean_a < mean_b):
                if ma == best:
                    best_beats.add(mb)
            else:
                if mb == best:
                    best_beats.add(ma)

        totals[group] += 1
        # win only if best and beats at least one other significantly
        if best_beats:
            wins[group][best] += 1

    records = []
    for group in all_groups:
        total = totals[group]
        for m in all_models:
            w = wins[group].get(m, 0)
            records.append({
                "group": group, "model": m,
                "winrate": round(w / total * 100, 1) if total > 0 else 0.0,
            })

    pivot = (
        pd.DataFrame(records)
        .pivot(index="group", columns="model", values="winrate")
        .reindex(index=all_groups, columns=all_models)
        .fillna(0.0)
    )
    return pivot


def tukey_leaderboard(df, metric, models=None, alpha=0.05):
    """Per-model counts across all datasets in `df`, using the
    Ash/Wognum/Walters (2024) "in best-performing group" protocol.

    For each dataset: first run a one-way ANOVA on fold-level scores.
    If the omnibus test is not significant, all present models are treated
    as belonging to the best-performing group. Otherwise run Tukey HSD;
    a model is counted as "in the best group" if it has the highest mean
    OR is not significantly worse than the best (Tukey adj. p > alpha).
    A model is counted as "best" only when it has the highest mean.

    Returns a DataFrame indexed by model with columns:
        n_datasets, n_best, n_in_best_group, pct_best, pct_in_best_group.
    """

    higher = HIGHER_IS_BETTER.get(metric, True)
    all_models = models if models is not None else list(df["model"].unique())

    n_datasets = {m: 0 for m in all_models}
    n_best = {m: 0 for m in all_models}
    n_in_best = {m: 0 for m in all_models}

    for _, ddf in df.groupby("dataset"):
        ddf = ddf.dropna(subset=[metric])
        present = [m for m in all_models if m in ddf["model"].values]
        if len(present) < 2:
            continue
        fold_scores = ddf[ddf["model"].isin(present)].copy()
        if fold_scores[metric].isna().all():
            continue

        means = fold_scores.groupby("model")[metric].mean()
        best = means.idxmax() if higher else means.idxmin()

        anova_groups = [
            fold_scores.loc[fold_scores["model"] == model, metric].dropna().values
            for model in present
        ]
        try:
            _, anova_p = f_oneway(*anova_groups)
        except Exception:
            anova_p = np.nan

        sig_worse = set()
        if np.isfinite(anova_p) and anova_p <= alpha:
            try:
                result = pairwise_tukeyhsd(
                    endog=fold_scores[metric], groups=fold_scores["model"], alpha=alpha
                )
            except Exception:
                result = None

            if result is not None:
                tbl = result.summary().data
                headers = tbl[0]
                g1_i, g2_i, rej_i = (
                    headers.index("group1"), headers.index("group2"), headers.index("reject")
                )
                for row in tbl[1:]:
                    ma, mb, rejected = row[g1_i], row[g2_i], row[rej_i]
                    if not rejected:
                        continue
                    if ma == best:
                        sig_worse.add(mb)
                    elif mb == best:
                        sig_worse.add(ma)

        for m in present:
            n_datasets[m] += 1
            if m == best:
                n_best[m] += 1
            if m not in sig_worse:
                n_in_best[m] += 1

    rows = []
    for m in all_models:
        n = n_datasets[m]
        rows.append({
            "model": m,
            "n_datasets": n,
            "n_best": n_best[m],
            "n_in_best_group": n_in_best[m],
            "pct_best": round(100 * n_best[m] / n, 1) if n else 0.0,
            "pct_in_best_group": round(100 * n_in_best[m] / n, 1) if n else 0.0,
        })
    return (pd.DataFrame(rows)
            .set_index("model")
            .sort_values("pct_in_best_group", ascending=False))


def plot_tukey_simultaneous(df, metric, groups, models=None, title="", save_dir=None, alpha=0.05):
    """Walters-style plot_simultaneous: one subplot per dataset, grouped into
    per-group figures. Best model → blue, statistically equivalent → grey,
    significantly worse → red. Dashed verticals mark the best model's CI.
    """

    if save_dir is None:
        return

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    higher = HIGHER_IS_BETTER.get(metric, True)
    ds_to_group = {ds: g for g, dss in groups.items() for ds in dss}
    all_models = models if models is not None else list(df["model"].unique())

    for group_name, group_datasets in groups.items():
        group_df = df[df["dataset"].isin(group_datasets)].copy()
        datasets = [d for d in group_datasets if d in group_df["dataset"].values]
        if not datasets:
            continue

        n = len(datasets)
        ncols = min(3, n)
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4 * nrows))
        axes_flat = np.array(axes).flatten() if n > 1 else [axes]
        visible_panels = 0

        for ax_idx, dataset in enumerate(datasets):
            ax = axes_flat[ax_idx]
            ddf = group_df[group_df["dataset"] == dataset].dropna(subset=[metric])
            present = [m for m in all_models if m in ddf["model"].values]
            if len(present) < 2:
                ax.set_visible(False)
                continue

            fold_scores = ddf[ddf["model"].isin(present)].copy()

            try:
                result = pairwise_tukeyhsd(
                    endog=fold_scores[metric],
                    groups=fold_scores["model"],
                    alpha=alpha,
                )
            except Exception:
                ax.set_visible(False)
                continue

            means = fold_scores.groupby("model")[metric].mean()
            best = means.idxmax() if higher else means.idxmin()

            try:
                result.plot_simultaneous(comparison_name=best, ax=ax)
            except Exception:
                ax.set_visible(False)
                continue
            ax.set_title(dataset, fontsize=9, fontweight="bold")
            ax.set_xlabel(metric, fontsize=8)
            ax.tick_params(axis="y", labelsize=7)
            visible_panels += 1

        # hide any unused subplots
        for ax_idx in range(len(datasets), len(axes_flat)):
            axes_flat[ax_idx].set_visible(False)

        if visible_panels == 0:
            plt.close(fig)
            print(f" Skipping Tukey simultaneous for {group_name}: no datasets with >=2 comparable models")
            continue

        group_safe = group_name.replace(" ", "_").replace("/", "_")
        fig.suptitle(
            f"{title} — {group_name}\n(blue=best, grey=equivalent, red=sig. worse, α={alpha})",
            fontsize=11, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0.02, 1, 0.95])
        out_path = save_dir / f"tukey_simultaneous_{group_safe}.png"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f" Saved {out_path}")


def plot_paired(df, metric, groups, models, title, save_path):
    """Per-group paired plot (pingouin): each dataset is a subject, models are conditions."""
    try:
        from pingouin import plot_paired as pg_plot_paired
    except ImportError:
        print(" pingouin not installed, skipping paired plot")
        return

    ds_to_group = {ds: g for g, dss in groups.items() for ds in dss}
    per_ds = (df.groupby(["dataset", "model"])[metric]
              .mean().reset_index())
    per_ds["group"] = per_ds["dataset"].map(ds_to_group)
    per_ds = per_ds[per_ds["group"].notna()]

    group_names = [g for g in groups if g in per_ds["group"].values]
    n_groups = len(group_names)
    if n_groups == 0:
        return

    fig, axes = plt.subplots(1, n_groups, figsize=(5 * n_groups, 5))
    if n_groups == 1:
        axes = [axes]

    for ax, group_name in zip(axes, group_names):
        gdf = per_ds[per_ds["group"] == group_name].dropna(subset=[metric])
        plot_models = [m for m in (models or list(gdf["model"].unique())) if m in gdf["model"].values]
        # keep only datasets that have all models present (required by plot_paired)
        gdf = gdf[gdf["model"].isin(plot_models)]
        complete = gdf.groupby("dataset")["model"].nunique()
        gdf = gdf[gdf["dataset"].isin(complete[complete == len(plot_models)].index)]

        if len(plot_models) < 2 or gdf["dataset"].nunique() < 2:
            ax.set_visible(False)
            continue

        try:
            pg_plot_paired(data=gdf, dv=metric, within="model",
                           subject="dataset", order=plot_models, ax=ax)
            ax.set_title(group_name, fontsize=10, fontweight="bold")
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelsize=8, rotation=30)
        except Exception as e:
            ax.set_visible(False)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_analysis(csv_files, output_dir, metric, tag, groups, models=None):
    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots" / tag
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(csv_files)

    # assign unknown datasets to a dedicated group so they are visible without
    # silently polluting an existing benchmark group
    known = {ds for dss in groups.values() for ds in dss}
    unknown = sorted(set(df["dataset"].unique()) - known)
    if unknown:
        extra_group = "Other / Unmapped"
        groups = {**groups, extra_group: unknown}

    # Keep all datasets present in the collection, even when a regression
    # benchmark has non-positive r2 for every model.

    summary = summarize(df, metric)
    ranking = overall_ranking(summary)

    summary.to_csv(output_dir / f"{tag}_summary.csv", index=False)
    ranking.to_csv(output_dir / f"{tag}_ranking.csv", index=False)
    summary.pivot(index="dataset", columns="model", values="mean").round(4).to_csv(
        output_dir / f"{tag}_pivot.csv")

    plot_ranking(summary, metric, f"Model ranking - {tag} ({metric})", plots_dir / "ranking.png")
    plot_heatmap(summary, metric, f"Performance heatmap - {tag}", plots_dir / "heatmap.png")

    # count actual datasets present in data per group
    ds_to_group = {ds: g for g, dss in groups.items() for ds in dss}
    actual_counts = (
        df[df["dataset"].map(ds_to_group).notna()]
        .groupby(df["dataset"].map(ds_to_group))["dataset"]
        .nunique()
    )
    def _label_with_counts(pivot):
        pivot.index = [f"{g} ({actual_counts.get(g, 0)})" for g in pivot.index]
        return pivot

    wr = winrate(df, metric, groups, models=models)
    wr.to_csv(output_dir / f"{tag}_winrate.csv")
    plot_winrate_heatmap(_label_with_counts(wr.copy()), f"Win-rate (%) - {tag} ({metric})", plots_dir / "winrate.png")

    stat_wr, stat_details = statistical_winrate(df, metric, groups, models=models)
    stat_wr.to_csv(output_dir / f"{tag}_stat_winrate.csv")
    if not stat_details.empty:
        stat_details.to_csv(output_dir / f"{tag}_stat_winrate_details.csv", index=False)
    plot_winrate_heatmap(_label_with_counts(stat_wr.copy()), f"Statistical win-rate (%) - {tag} (Wilcoxon p<0.05)",
                         plots_dir / "stat_winrate.png")

    stat_abs_counts, stat_abs_details = statistical_absolute_win_count(df, metric, groups, models=models)
    stat_abs_counts.to_csv(output_dir / f"{tag}_stat_absolute_win_count.csv")
    stat_abs_details.to_csv(output_dir / f"{tag}_stat_absolute_win_count_details.csv", index=False)
    plot_count_heatmap(
        _label_with_counts(stat_abs_counts.copy()),
        f"Statistical absolute win count - {tag} ({metric}, Wilcoxon p<0.05)\n"
        "(wins only if best and significantly better than at least one other model)",
        plots_dir / "stat_absolute_win_count.png",
    )

    tukey_wr = tukey_winrate(df, metric, groups, models=models)
    tukey_wr.to_csv(output_dir / f"{tag}_tukey_winrate.csv")
    plot_tukey_winrate_heatmap(_label_with_counts(tukey_wr.copy()),
                               f"Tukey HSD win-rate (%) - {tag} ({metric}, α=0.05)",
                               plots_dir / "tukey_winrate.png")

    tukey_pw = tukey_pairwise_winrate(df, metric, groups, models=models)
    for group, mat in tukey_pw.items():
        group_safe = group.replace(" ", "_").replace("/", "_")
        mat.to_csv(output_dir / f"{tag}_tukey_pairwise_{group_safe}.csv")
    plot_tukey_pairwise_heatmaps(tukey_pw,
                                 f"Pairwise Tukey HSD win-rate (%) - {tag} ({metric}, α=0.05)",
                                 plots_dir / "tukey_pairwise.png")

    tukey_abs_wr = tukey_absolute_winrate(df, metric, groups, models=models)
    tukey_abs_wr.to_csv(output_dir / f"{tag}_tukey_absolute_winrate.csv")
    plot_tukey_winrate_heatmap(
        _label_with_counts(tukey_abs_wr.copy()),
        f"Tukey absolute win-rate (%) - {tag} ({metric}, α=0.05)\n"
        "(wins only if significantly better than ≥1 other model)",
        plots_dir / "tukey_absolute_winrate.png",
    )

    plot_tukey_simultaneous(
        df, metric, groups, models=models,
        title=f"Tukey HSD CI - {tag} ({metric})",
        save_dir=plots_dir / "tukey_simultaneous",
        alpha=0.05,
    )

    plot_paired(df, metric, groups, models,
                f"Paired comparison - {tag} ({metric})",
                plots_dir / "paired.png")

    print(f"\nRanking ({metric}):")
    print(ranking.to_string(index=False))

    return df, summary, ranking

