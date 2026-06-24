import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from utils.embedder import make_extractor, is_smiles_only
from utils.loaders import load_classification
from utils.analysis import run_analysis, CLASSIFICATION_GROUPS


CLASSIFICATION_RESULT_COLUMNS = [
    "dataset", "model", "fold", "num_samples",
    "accuracy", "balanced_accuracy", "num_classes",
    "f1", "auroc", "f1_macro", "f1_weighted", "auroc_ovr",
]


def _completed_pairs(path, n_folds):
    """Return {(dataset, model)} pairs that already have all folds written."""
    if not os.path.exists(path):
        return set()
    existing = pd.read_csv(path)
    required = {"dataset", "model", "fold", "balanced_accuracy"}
    if not required.issubset(existing.columns):
        return set()
    fold_counts = (
        existing.dropna(subset=["fold", "balanced_accuracy"])
        .groupby(["dataset", "model"])["fold"]
        .nunique()
    )
    return {(ds, m) for (ds, m), n in fold_counts.items() if n >= n_folds}


def logistic_metrics(X_train, y_train, X_test, y_test):
    n_classes = len(np.unique(y_train))
    clf = LogisticRegression(
        max_iter=500, random_state=42, class_weight="balanced",
        solver="lbfgs",
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "num_classes": n_classes,
    }
    if n_classes == 2:
        metrics["f1"] = f1_score(y_test, pred, average="binary")
        try:
            metrics["auroc"] = roc_auc_score(y_test, proba[:, 1])
        except ValueError:
            metrics["auroc"] = float("nan")
    else:
        metrics["f1_macro"] = f1_score(y_test, pred, average="macro")
        metrics["f1_weighted"] = f1_score(y_test, pred, average="weighted")
        try:
            metrics["auroc_ovr"] = roc_auc_score(y_test, proba, multi_class="ovr", average="macro")
        except ValueError:
            metrics["auroc_ovr"] = float("nan")

    return metrics


def append_csv(records, path):
    out = pd.DataFrame(records).reindex(columns=CLASSIFICATION_RESULT_COLUMNS)
    out.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def run_dataset(ds_name, df, text_col, label_col, model_name, model_path, out_file, cfg, device):
    df = df.dropna(subset=[text_col, label_col]).copy()
    texts = df[text_col].tolist()
    labels = df[label_col].values.astype(int)

    n_folds = cfg["eval"]["n_folds"]
    if len(labels) < n_folds * 2:
        print(f" skipping: only {len(labels)} samples")
        return
    class_counts = pd.Series(labels).value_counts()
    if class_counts.min() < n_folds:
        print(f" skipping: smallest class has {class_counts.min()} samples (< {n_folds} folds)")
        return

    extractor = make_extractor(model_path, device=device)
    X = extractor.embed(texts, batch_size=cfg["eval"]["batch_size"], max_length=cfg["eval"]["max_length"])
    del extractor
    torch.cuda.empty_cache()

    records = []
    for fold, (train_idx, test_idx) in enumerate(
        StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42).split(X, labels)
    ):
        m = logistic_metrics(X[train_idx], labels[train_idx], X[test_idx], labels[test_idx])
        records.append({"dataset": ds_name, "model": model_name, "fold": fold + 1,
                        "num_samples": len(labels), **m})

    append_csv(records, out_file)
    print(f" acc={np.mean([r['accuracy'] for r in records]):.4f} "
          f"bac={np.mean([r['balanced_accuracy'] for r in records]):.4f}")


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
    metric = cfg["metrics"].get("classification", "balanced_accuracy")
    n_folds = 2 if test else cfg["eval"]["n_folds"]

    text_cols = {
        "smiles_moleculenet": "SMILES",
        "smiles_gpt_challenge": "SMILES",
        "smiles_polaris_tdc": "SMILES",
        "nlp_gpt_challenge": "text",
        "nlp_scientific": "text",
        "nlp_biomedical": "text",
        "chemteb": "text",
    }
    nlp_groups = {"nlp_gpt_challenge", "nlp_scientific", "nlp_biomedical", "chemteb"}

    print("Loading and filtering datasets...")
    all_datasets = load_classification(cfg)

    if groups:
        all_datasets = {k: v for k, v in all_datasets.items() if k in groups}

    csv_files = []
    for group_name, datasets in all_datasets.items():
        out_file = str(csv_dir / f"classification_{group_name}.csv")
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
                if is_smiles_only(model_path) and group_name in nlp_groups:
                    print(f" {model_name} [NaN — SMILES-only model, not applicable to NLP group]")
                    nan_records = [{"dataset": ds_name, "model": model_name, "fold": f + 1,
                                    "num_samples": 0, "accuracy": float("nan"),
                                    "balanced_accuracy": float("nan"), "num_classes": float("nan")} for f in range(n_folds)]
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
    run_analysis(csv_files, output_dir, metric, tag="classification", groups=CLASSIFICATION_GROUPS, models=list(models.keys()))
    print(f"\nDone. Results in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="config.yaml")
    parser.add_argument("--groups", nargs="*",
                        choices=["smiles_moleculenet", "smiles_gpt_challenge", "nlp_gpt_challenge",
                                 "smiles_polaris_tdc", "smiles_tox21", "nlp_scientific",
                                 "nlp_biomedical", "chemteb"],
                        help="run only these dataset groups")
    parser.add_argument("--test", action="store_true",
                        help="quick smoke test: 1 dataset per group, 2 folds")
    args = parser.parse_args()
    main(args.config, groups=args.groups, test=args.test)
