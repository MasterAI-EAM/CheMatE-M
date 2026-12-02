import os
from pathlib import Path
import pandas as pd
import numpy as np
from rdkit import Chem
import matplotlib.pyplot as plt

class CSVFinder:
    """
    Find and load CSV files from a root directory.
    """
    def __init__(self, root_dir: str):
        self.root_dir = root_dir

    def find_paths(self) -> list[Path]:
        root = Path(self.root_dir)
        return sorted(root.rglob('*.csv'))

    def load_dataframes(self) -> list[pd.DataFrame]:
        dfs = []
        for path in self.find_paths():
            try:
                df = pd.read_csv(path)
                df['source_file'] = path
                dfs.append(df)
            except Exception as e:
                print(f"Error loading {path}: {e}")
        return dfs

class DataFrameDictBuilder:
    """
    Build a dict of DataFrames keyed by the original second column name.
    """
    @staticmethod
    def build(dfs: list[pd.DataFrame]) -> dict[str, pd.DataFrame]:
        result = {}
        for df in dfs:
            cols = df.columns.tolist()
            key = cols[1]
            renamed = df.rename(columns={
                cols[0]: 'SMILES',
                cols[1]: 'continuous_label',
                cols[2]: 'binary_label'
            })
            result[key] = renamed
        return result

class SMILESCleaner:
    """
    Canonicalize SMILES strings and drop invalid entries.
    """
    @staticmethod
    def canonicalize(smi: str) -> str | None:
        if not isinstance(smi, str) or smi.lower() == 'nan':
            return None
        mol = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else None

    def clean(self, dfs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        cleaned = {}
        for key, df in dfs.items():
            df = df.copy()
            df['SMILES'] = df['SMILES'].astype(str).apply(self.canonicalize)
            before = len(df)
            df.dropna(subset=['SMILES'], inplace=True)
            after = len(df)
            print(f"{key!r}: removed {before - after} invalid SMILES → {after} remain")
            cleaned[key] = df
        return cleaned

class LabelBalancer:
    """
    Balance binary labels based on continuous_label median.
    """
    def __init__(self, tie_threshold: float = 10.0, random_seed: int = 42):
        self.tie_threshold = tie_threshold
        self.seed = random_seed

    def balance(self, dfs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        balanced = {}
        for key, df in dfs.items():
            df = df.copy()
            med = df['continuous_label'].median()
            df['binary_label'] = np.where(
                df['continuous_label'] >  med, 1,
                np.where(df['continuous_label'] < med, 0, np.nan)
            )
            pct_ties = df['binary_label'].isna().mean() * 100
            if pct_ties > self.tie_threshold:
                ties_idx = df['binary_label'].isna()
                n_total = len(df)
                n_below = (df['binary_label'] == 0).sum()
                desired0 = n_total // 2
                ties_to_0 = max(0, desired0 - n_below)
                labels = np.array([0]*ties_to_0 + [1]*(ties_idx.sum() - ties_to_0))
                np.random.seed(self.seed)
                np.random.shuffle(labels)
                df.loc[ties_idx, 'binary_label'] = labels
            df['binary_label'] = df['binary_label'].fillna(0).astype(int)
            vc = df['binary_label'].value_counts()
            print(f"{key!r}: {vc.get(0,0)} zeros vs {vc.get(1,0)} ones (balanced)")
            balanced[key] = df
        return balanced

class DataQualityChecker:
    """
    Check if continuous_label distribution meets quality criteria.
    """
    def __init__(self, missing_ppt: float = 0.0, inf_allowed: bool = False,
                 min_unique: int = 6, dominant_max: float = 0.25,
                 max_outlier_ppt: float = 0.3, max_inconsistent_smiles: float = 0.05):
        self.params = locals()
        del self.params['self']

    def summarize(self, df: pd.DataFrame) -> dict:
        s = df['continuous_label']
        summary = {
            'num_samples': len(s),
            'num_missing': s.isna().sum(),
            'has_infinite': np.isinf(s).any(),
            'min': s.min(), 'max': s.max(),
            'mean': s.mean(), 'std': s.std(),
            'n_unique': s.nunique()
        }
        vc = s.value_counts(normalize=True)
        summary['dominant_val'], summary['dominant_ratio'] = (vc.index[0], vc.iloc[0]) if not vc.empty else (None, None)
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = s[(s < q1 - 1.5*iqr) | (s > q3 + 1.5*iqr)]
        summary['n_outliers'] = len(outliers)
        if 'SMILES' in df.columns:
            summary['n_inconsistent_smiles'] = (df.groupby('SMILES')['continuous_label'].nunique() > 1).sum()
        for col in df.columns:
            if col != 'continuous_label':
                vals = df[col].dropna().unique()
                if set(vals).issubset({0,1}):
                    corr = df[[col,'continuous_label']].corr().iloc[0,1]
                    if abs(corr) > 0.95:
                        summary[f'leakage_{col}'] = corr
        return summary

    def is_valid(self, summary: dict) -> bool:
        p = self.params
        if summary['num_missing'] > p['missing_ppt'] * summary['num_samples']: return False
        if (not p['inf_allowed']) and summary['has_infinite']: return False
        if summary['n_unique'] <= p['min_unique']: return False
        if summary['dominant_ratio'] and summary['dominant_ratio'] > p['dominant_max']: return False
        if summary['n_outliers'] > p['max_outlier_ppt'] * summary['num_samples']: return False
        if summary.get('n_inconsistent_smiles', 0) > p['max_inconsistent_smiles'] * summary['num_samples']: return False
        for k in summary:
            if k.startswith('leakage_'): return False
        return True

class DatasetPreparer:
    """
    Orchestrate CSV loading, cleaning, balancing, and quality filtering.
    """
    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        self.csv_finder = CSVFinder(root_dir)
        self.quality_checker = DataQualityChecker()

    def prepare(self) -> dict[str, pd.DataFrame]:
        # Load and build
        raw_dfs = self.csv_finder.load_dataframes()
        built = DataFrameDictBuilder.build(raw_dfs)

        cleaned = SMILESCleaner().clean(built)

        balanced = LabelBalancer().balance(cleaned)

        valid = {}
        for key, df in balanced.items():
            summary = self.quality_checker.summarize(df)
            if self.quality_checker.is_valid(summary):
                valid[key] = df
            else:
                print(f"Skipping {key!r} due to poor label quality.")
        return valid

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Prepare SMILES datasets from CSV files.'
    )
    parser.add_argument(
        'root_dir', help='Path to folder containing CSV assay files'
    )
    parser.add_argument(
        '--output', '-o', default=None,
        help='If provided, pickle the resulting dict to this path'
    )
    args = parser.parse_args()

    preparer = DatasetPreparer(args.root_dir)
    datasets = preparer.prepare()
    print(f"Prepared {len(datasets)} valid datasets.")

    if args.output:
        pd.to_pickle(datasets, args.output)
        print(f"Saved to {args.output}")
