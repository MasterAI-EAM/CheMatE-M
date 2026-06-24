import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contrastive_training.models.contrastive_model import ContrastiveEncoder
from utils.loaders import load_regression
from utils.analysis import run_analysis, REGRESSION_GROUPS


def ridge_metrics(x_train, y_train, x_test, y_test):
    reg = Ridge(alpha=1.0, random_state=42)
    reg.fit(x_train, y_train)
    pred = reg.predict(x_test)
    return {
        "r2": r2_score(y_test, pred),
        "mse": mean_squared_error(y_test, pred),
        "rmse": np.sqrt(mean_squared_error(y_test, pred)),
        "mae": mean_absolute_error(y_test, pred),
    }


def append_csv(records, path):
    pd.DataFrame(records).to_csv(path, mode="a", header=not path.exists(), index=False)


def load_checkpoint_encoder(ckpt_dir: Path, device: str):
    meta = json.loads((ckpt_dir / "meta.json").read_text())
    args = meta["args"]

    encoder = ContrastiveEncoder(
        model_name=args["model_path"],
        pooling=args["pooling"],
        projection_dim=args["projection_dim"],
        max_seq_length=args["max_seq_length"],
        dtype=torch.bfloat16,
    )
    state = torch.load(ckpt_dir / "model.pt", map_location="cpu")
    encoder.load_state_dict(state, strict=False)

    # ModernBERT enables torch.compile by default; disable it for inference here
    # because this environment lacks the headers needed by Triton codegen.
    if hasattr(encoder.backbone, "config") and hasattr(encoder.backbone.config, "reference_compile"):
        encoder.backbone.config.reference_compile = False

    encoder = encoder.to(device)
    encoder.eval()
    return encoder, args


def embed_texts(encoder, texts, batch_size: int, max_length: int, device: str):
    embeddings = []
    with torch.no_grad():
        for index in range(0, len(texts), batch_size):
            batch = texts[index:index + batch_size]
            tokens = encoder.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            batch_embeddings = encoder.encode(tokens["input_ids"], tokens["attention_mask"]).float()
            embeddings.append(batch_embeddings.cpu().numpy())
    return np.vstack(embeddings)


def select_groups(all_datasets, groups):
    if not groups:
        return all_datasets
    return {group: all_datasets[group] for group in groups if group in all_datasets}


def run_dataset(ds_name, df, text_col, label_col, model_name, encoder, out_file, n_folds, batch_size, max_length, device):
    df = df.dropna(subset=[text_col, label_col]).copy()
    texts = df[text_col].astype(str).tolist()
    labels = pd.to_numeric(df[label_col], errors="coerce").values
    mask = ~np.isnan(labels)
    texts = [text for text, keep in zip(texts, mask) if keep]
    labels = labels[mask]

    if len(labels) < n_folds * 2:
        print(f" skipping: only {len(labels)} samples")
        return

    x_all = embed_texts(encoder, texts, batch_size=batch_size, max_length=max_length, device=device)

    records = []
    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(x_all), start=1):
        metrics = ridge_metrics(x_all[train_idx], labels[train_idx], x_all[test_idx], labels[test_idx])
        records.append({
            "dataset": ds_name,
            "model": model_name,
            "fold": fold,
            "num_samples": len(labels),
            **metrics,
        })

    append_csv(records, out_file)
    print(
        f" r2={np.mean([record['r2'] for record in records]):.4f} "
        f"mae={np.mean([record['mae'] for record in records]):.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Run regression benchmark for a raw contrastive checkpoint")
    parser.add_argument("checkpoint_dir", help="Path to checkpoint directory containing model.pt and meta.json")
    parser.add_argument("--model-name", default="CheMatE-1epoch-step1000")
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parent.parent / "data"))
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent.parent / "results" / "contrastive_ckpt_regression"))
    parser.add_argument("--groups", nargs="*", choices=[
        "moleculenet", "gpt_challenge", "polaris_certified", "polaris_extra",
        "polaris_moleculeace", "polaris_tdc", "nlp_gpt_challenge", "nlp_scientific", "nlp_materials"
    ])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--skip-analysis", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    encoder, train_args = load_checkpoint_encoder(ckpt_dir, device)
    max_length = args.max_length or train_args["max_seq_length"]

    cfg = {
        "paths": {"cleaned_data_dir": args.data_dir, "output_dir": str(output_dir)},
        "exclude_datasets": [
            "Stability Gas Sensors",
            "Success of MOF Synthesis",
            "Thermal Desalination",
        ],
    }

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
    }

    print("Loading regression datasets...")
    all_datasets = select_groups(load_regression(cfg), args.groups)
    csv_files = []

    for group_name, datasets in all_datasets.items():
        out_file = csv_dir / f"regression_{group_name}.csv"
        text_col = text_cols.get(group_name, "SMILES")
        print(f"\n{group_name} ({len(datasets)} datasets, {args.n_folds} folds)")
        for ds_name, (df, label_col) in datasets.items():
            print(f" {ds_name}")
            run_dataset(
                ds_name=ds_name,
                df=df,
                text_col=text_col,
                label_col=label_col,
                model_name=args.model_name,
                encoder=encoder,
                out_file=out_file,
                n_folds=args.n_folds,
                batch_size=args.batch_size,
                max_length=max_length,
                device=device,
            )
        csv_files.append(str(out_file))

    if args.skip_analysis:
        print("Skipping analysis as requested.")
    else:
        print("\nRunning analysis...")
        run_analysis(
            csv_files,
            output_dir,
            metric="r2",
            tag="regression",
            groups=REGRESSION_GROUPS,
            models=[args.model_name],
        )
    print(f"Done. Results in {output_dir}")


if __name__ == "__main__":
    main()