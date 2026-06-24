import pandas as pd
from pathlib import Path


def _load_group(dir_path, exclude=(), include=None):
    out = {}
    for f in sorted(Path(dir_path).glob("*.parquet")):
        if include is not None: # explicit whitelist: take only these, ignore exclude/balance
            if f.stem not in include:
                continue
        elif f.stem in exclude:
            continue
        df = pd.read_parquet(f)
        out[f.stem] = (df, "label")
    return out


def is_balanced(df, label_col):
    counts = df[label_col].value_counts()
    n = len(counts)
    if n < 2:
        return False
    if n == 2:
        return counts.max() / counts.min() <= 2.0 and counts.min() / len(df) >= 0.30
    cv = counts.std() / counts.mean()
    return cv <= 0.50 and counts.min() / len(df) >= 0.03


def load_regression(cfg):
    base = Path(cfg["paths"]["cleaned_data_dir"]) / "regression"
    if not base.exists():
        raise RuntimeError(f"Cleaned data not found at {base}. See the README for the expected data/ layout.")
    exclude = set(cfg.get("exclude_datasets", []))
    include = set(cfg.get("evaluated_datasets", [])) or None # if set, use exactly these
    groups = {
        "moleculenet": _load_group(base / "moleculenet", exclude, include),
        "gpt_challenge": _load_group(base / "gpt_challenge", exclude, include),
        "polaris_certified": _load_group(base / "polaris_certified", exclude, include),
        "nlp_gpt_challenge": _load_group(base / "nlp_gpt_challenge", exclude, include),
    }
    # Optional groups only included if the directory exists
    for opt in ("polaris_tdc", "nlp_scientific", "nlp_materials",
                "polaris_extra", "polaris_moleculeace"):
        if (base / opt).exists():
            groups[opt] = _load_group(base / opt, exclude, include)
    return groups


def load_classification(cfg):
    base = Path(cfg["paths"]["cleaned_data_dir"]) / "classification"
    if not base.exists():
        raise RuntimeError(f"Cleaned data not found at {base}. See the README for the expected data/ layout.")
    exclude = set(cfg.get("exclude_datasets", []))
    include = set(cfg.get("evaluated_datasets", [])) or None # if set, use exactly these
    force_include = set(cfg.get("force_include_datasets", []))
    groups = {
        "smiles_moleculenet": _load_group(base / "smiles_moleculenet", exclude, include),
        "smiles_gpt_challenge": _load_group(base / "smiles_gpt_challenge", exclude, include),
        "nlp_gpt_challenge": _load_group(base / "nlp_gpt_challenge", exclude, include),
    }
    # Optional groups only included if the directory exists
    for opt in (
        "smiles_tox21",
        "smiles_polaris_tdc",
        "nlp_scientific",
        "nlp_biomedical",
        "chemteb",
    ):
        if (base / opt).exists():
            groups[opt] = _load_group(base / opt, exclude, include)

    # an explicit evaluated_datasets list already pins the exact set, so skip the balance filter
    if include is not None:
        return groups

    # nlp_scientific uses well-known benchmarks with natural class distributions
    # skip is_balanced filter for that group only
    no_balance_filter = {"nlp_scientific", "nlp_biomedical", "chemteb"}
    return {
        group: (datasets if group in no_balance_filter
                else {n: v for n, v in datasets.items() if n in force_include or is_balanced(v[0], v[1])})
        for group, datasets in groups.items()
    }
