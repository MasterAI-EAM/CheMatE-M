import os
import re
import pandas as pd

class DatasetCleaner:
    @staticmethod
    def clean_text(text):
        text = re.sub(r'[\n\r\*]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

class DatasetLoader:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.df_tasks = {}

    def load_parquet_datasets(self, df_paths, df_names):
        for path, name in zip(df_paths, df_names):
            task_name = os.path.basename(os.path.dirname(path))
            df = pd.read_parquet(path)

            if "text" in df.columns:
                df["text"] = df["text"].apply(DatasetCleaner.clean_text)
            else:
                print(f"Warning: 'text' column not found in {task_name}. Skipping cleaning.")

            if "label_text" in df.columns:
                df["label_text"] = df["label_text"].apply(DatasetCleaner.clean_text)

            self.df_tasks[name] = df
            print(f"Loaded {task_name}: {df.shape[0]} rows")

    def save_to_csv(self):
        for task_name, df in self.df_tasks.items():
            out_path = os.path.join(self.output_dir, f"{task_name}.csv")
            df.to_csv(out_path, index=False)
            print(f"Saved {task_name} to {out_path}")

    def get_tasks(self):
        return self.df_tasks

class DatasetPreprocessor:
    def __init__(self, datasets):
        self.datasets = datasets

    def standardize_columns(self):
        for name, (df_sub, label_col) in self.datasets.items():
            col0, col1 = df_sub.columns[:2]
            df_sub = df_sub.rename(columns={col0: "text", col1: "label"})
            df_clean = df_sub.dropna(subset=["text", "label"]).copy()
            self.datasets[name] = (df_clean, "label")
            print(f"{name}: columns standardized to ['text', 'label'] with {len(df_clean)} rows")

    def check_missing(self):
        for task_name, (df_sub, label_col) in self.datasets.items():
            total_missing = df_sub.isna().sum().sum()
            per_column = df_sub.isna().sum().to_dict()
            print(f"\nTask: {task_name}")
            print(f"  Total missing entries: {total_missing}")
            print(f"  Missing per column: {per_column}")

    def get_processed_datasets(self):
        return self.datasets


if __name__ == "__main__":
    splits = {'train': 'data/train-00000-of-00001.parquet'}
    df_paths = [
        "hf://datasets/BASF-AI/WikipediaEasy10Classification/" + splits["train"],
        "hf://datasets/BASF-AI/WikipediaMedium5Classification/" + splits["train"],
        "hf://datasets/BASF-AI/WikipediaEasy5Classification/" + splits["train"],
        "hf://datasets/BASF-AI/WikipediaHard2IsotopesVsFissionProductsNuclearFissionClassification/" + splits["train"],
        "hf://datasets/BASF-AI/WikipediaHard2SaltsVsSemiconductorMaterialsClassification/" + splits["train"],
        "hf://datasets/BASF-AI/WikipediaMedium2BioluminescenceVsNeurochemistryClassification/" + splits["train"],
        "hf://datasets/BASF-AI/WikipediaMedium2ComputationalVsSpectroscopistsClassification/" + splits["train"],
        "hf://datasets/BASF-AI/WikipediaMedium2CrystallographyVsChromatographyTitrationpHClassification/" + splits["train"],
        "hf://datasets/BASF-AI/WikipediaEasy2GreenhouseVsEnantiopureClassification/" + splits["train"],
        "hf://datasets/BASF-AI/WikipediaEasy2SpecialClassification/" + splits["train"],
        "hf://datasets/BASF-AI/WikipediaHard2BioluminescenceVsLuminescenceClassification/" + splits["train"]
    ]

    df_names = [
        "Wiki Easy (10)", "Wiki Medium (5)", "Wiki Easy (5) ",
        "Products Nuclear Fission", "Salts & Semicond. (2)",
        "Biolum. & Neurochem. (2)", "Comput. & Spectro. (2)",
        "Crystallo. & Chromato. (2)", "Greenhouse & Enantiopure (2)",
        "Wiki Special (2)", "Biolum. & Luminescence (2)"
    ]

    output_dir = "/path/to/output/directory"  # Change this to where you want to save your csvs
    loader = DatasetLoader(output_dir)
    loader.load_parquet_datasets(df_paths, df_names)
    loader.save_to_csv()

    datasets_nlp = {name: (df, "label") for name, df in loader.get_tasks().items()}
    preprocessor = DatasetPreprocessor(datasets_nlp)
    preprocessor.standardize_columns()
    preprocessor.check_missing()
