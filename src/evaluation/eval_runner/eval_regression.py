import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from utils.embedder import make_extractor, is_smiles_only
from utils.loaders import load_regression
from utils.analysis import run_analysis, REGRESSION_GROUPS


def _completed_pairs(path, n_folds):
    """Return {(dataset, model)} pairs that already have all folds written."""
    if not os.path.exists(path):
        return set()
    existing = pd.read_csv(path)
    required = {"dataset", "model", "fold", "r2"}
    if not required.issubset(existing.columns):
        return set()
    fold_counts = (
        existing.dropna(subset=["fold", "r2"])
        .groupby(["dataset", "model"])["fold"]
        .nunique()
    )
    return {(ds, m) for (ds, m), n in fold_counts.items() if n >= n_folds}


def ridge_metrics(X_train, y_train, X_test, y_test):
    reg = Ridge(alpha=1.0, random_state=42)
    reg.fit(X_train, y_train)
    pred = reg.predict(X_test)
    return {
        "r2": r2_score(y_test, pred),
        "mse": mean_squared_error(y_test, pred),
        "rmse": np.sqrt(mean_squared_error(y_test, pred)),
        "mae": mean_absolute_error(y_test, pred),
    }


def append_csv(records, path):
    pd.DataFrame(records).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def _select_groups(all_datasets, groups):
    """Select requested groups and support the synthetic NLP combined group.

    nlp_all = nlp + nlp_scientific
    """
    if not groups:
        return all_datasets

    selected = {}
    for g in groups:
        if g == "nlp_all":
            merged = {}
            for src in ("nlp_gpt_challenge", "nlp_scientific"):
                if src in all_datasets:
                    merged.update(all_datasets[src])
            selected[g] = merged
        elif g in all_datasets:
            selected[g] = all_datasets[g]
    return selected


def run_dataset(ds_name, df, text_col, label_col, model_name, model_path, out_file, cfg, device):
    df = df.dropna(subset=[text_col, label_col]).copy()
    texts = df[text_col].tolist()
    labels = pd.to_numeric(df[label_col], errors="coerce").values
    mask = ~np.isnan(labels)
    texts = [t for t, v in zip(texts, mask) if v]
    labels = labels[mask]

    n_folds = cfg["eval"]["n_folds"]
    if len(labels) < n_folds * 2:
        print(f" skipping: only {len(labels)} samples")
        return

    extractor = make_extractor(model_path, device=device)
    X = extractor.embed(texts, batch_size=cfg["eval"]["batch_size"], max_length=cfg["eval"]["max_length"])
    del extractor
    torch.cuda.empty_cache()

    records = []
    for fold, (train_idx, test_idx) in enumerate(KFold(n_splits=n_folds, shuffle=True, random_state=42).split(X)):
        m = ridge_metrics(X[train_idx], labels[train_idx], X[test_idx], labels[test_idx])
        records.append({"dataset": ds_name, "model": model_name, "fold": fold + 1,
                        "num_samples": len(labels), **m})

    append_csv(records, out_file)
    print(f" r2={np.mean([r['r2'] for r in records]):.4f} "
          f"mae={np.mean([r['mae'] for r in records]):.4f}")


def main(config_path, groups=None, test=False):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = cfg["eval"].get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    models = cfg["models"]
    metric = cfg["metrics"].get("regression", "r2")
    n_folds = 2 if test else cfg["eval"]["n_folds"]

    text_cols = {
        "moleculenet": "SMILES",
        "gpt_challenge": "SMILES",
        "polaris_certified": "SMILES",
        "polaris_extra": "SMILES",
        "polaris_moleculeace": "SMILES",
        "polaris_tdc": "SMILES",
        "nlp_gpt_challenge": "text",
        "nlp_scientific": "text",
        "nlp_materials": "text",
        "nlp_all": "text",
    }

    print("Loading datasets...")
    all_datasets = load_regression(cfg)
    all_datasets = _select_groups(all_datasets, groups)

    csv_files = []
    for group_name, datasets in all_datasets.items():
        out_file = str(csv_dir / f"regression_{group_name}.csv")
        text_col = text_cols.get(group_name, "SMILES")

        done = _completed_pairs(out_file, n_folds)

        if test:
            datasets = dict(list(datasets.items())[:1])

        print(f"\n{group_name} ({len(datasets)} datasets, {n_folds} folds)")
        for ds_name, (df, label_col) in datasets.items():
            print(f" {ds_name}")
            for model_name, model_path in models.items():
                if (ds_name, model_name) in done:
                    print(f" {model_name} [skipped — already done]")
                    continue
                if is_smiles_only(model_path) and group_name in ("nlp_gpt_challenge", "nlp_scientific", "nlp_materials", "nlp_all"):
                    print(f" {model_name} [NaN — SMILES-only model, not applicable to NLP group]")
                    nan_records = [{"dataset": ds_name, "model": model_name, "fold": f + 1,
                                    "num_samples": 0, "r2": float("nan"), "mse": float("nan"),
                                    "rmse": float("nan"), "mae": float("nan")} for f in range(n_folds)]
                    append_csv(nan_records, out_file)
                    continue
                print(f" {model_name}")
                cfg_run = {**cfg, "eval": {**cfg["eval"], "n_folds": n_folds}}
                try:
                    run_dataset(ds_name, df, text_col, label_col, model_name, model_path,
                                out_file, cfg_run, device)
                except Exception as exc:
                    print(f" failed: {exc}")
                    continue

        csv_files.append(out_file)

    print("\nRunning analysis and generating plots...")
    run_analysis(csv_files, output_dir, metric, tag="regression", groups=REGRESSION_GROUPS, models=list(models.keys()))
    print(f"\nDone. Results in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="config.yaml")
    parser.add_argument("--groups", nargs="*",
                        choices=["moleculenet", "gpt_challenge",
                                 "polaris_certified", "polaris_extra", "polaris_moleculeace", "polaris_tdc",
                                 "nlp_gpt_challenge", "nlp_scientific", "nlp_materials", "nlp_all"],
                        help="run only these dataset groups")
    parser.add_argument("--test", action="store_true",
                        help="quick smoke test: 1 dataset per group, 2 folds")
    args = parser.parse_args()
    main(args.config, groups=args.groups, test=args.test)
