import os
import torch
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, mean_squared_error
from transformers import AutoTokenizer, AutoModelForMaskedLM
from tqdm import tqdm
import random

class ModelEvaluator:
    def __init__(self, model_paths, model_titles, datasets, task_type='classification', n_experiments=5, device=None):
        self.model_paths = model_paths
        self.model_titles = model_titles
        self.datasets = datasets  
        self.task_type = task_type
        self.n_experiments = n_experiments
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    def set_seed(self, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def get_cls_embeddings(self, model, tokenizer, texts, batch_size=32):
        model.eval()
        all_embeddings = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = [str(t) for t in texts[i:i+batch_size]]
                inputs = tokenizer(batch_texts, padding="longest", truncation=True, return_tensors="pt", max_length=512)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = model(**inputs, output_hidden_states=True)
                cls_embeddings = outputs.hidden_states[-1][:, 0, :]
                all_embeddings.append(cls_embeddings.cpu())
        return torch.cat(all_embeddings, dim=0).numpy()

    def evaluate(self):
        all_results = {}

        model_bar = tqdm(zip(self.model_paths, self.model_titles), total=len(self.model_paths), desc="Models")
        for model_idx, (model_dir, title) in enumerate(model_bar):
            model_bar.set_description(f"🔍 Evaluating [{model_idx+1}/{len(self.model_paths)}] {title}")

            tokenizer = AutoTokenizer.from_pretrained(model_dir)
            model = AutoModelForMaskedLM.from_pretrained(model_dir).to(self.device)
            model.eval()

            model_results = {}
            for task_name, (df, label_col) in self.datasets.items():
                print(f"\n🧪 Task: {task_name}")
                smiles = df.iloc[:, 0].tolist()
                cls_embeds = self.get_cls_embeddings(model, tokenizer, smiles)
                df = df.copy()
                df["cls_embedding"] = [x for x in cls_embeds]
                X = np.stack(df["cls_embedding"].tolist())
                y = df[label_col].astype(float if self.task_type == 'regression' else int).values

                scores = []
                fold_bar = tqdm(range(self.n_experiments), desc=f"  CV folds ({task_name})", leave=False)
                for i in fold_bar:
                    self.set_seed(42 + i)
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42 + i)
                    model_cls = RandomForestRegressor if self.task_type == 'regression' else RandomForestClassifier
                    rf = model_cls(n_estimators=100, random_state=42 + i, n_jobs=-1)
                    rf.fit(X_train, y_train)
                    y_pred = rf.predict(X_test)

                    if self.task_type == 'regression':
                        score = r2_score(y_test, y_pred)
                        metric = "R²"
                    else:
                        score = f1_score(y_test, y_pred)
                        metric = "F1"

                    scores.append(score)
                    fold_bar.set_postfix({f"{metric}": f"{score:.4f}"})

                model_results[task_name] = scores
                print(f"  ✅ {task_name} → Mean = {np.mean(scores):.4f}, Std = {np.std(scores):.4f}")

            all_results[title] = model_results

        return pd.DataFrame(all_results)


def load_model_paths_and_titles(file_path):
    model_dirs = []
    model_titles = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                path, title = map(str.strip, line.split("|", 1))
                model_dirs.append(path)
                model_titles.append(title)
            else:
                raise ValueError(f"Invalid line format (expected 'path | title'): {line}")
    return model_dirs, model_titles


def run_evaluation(model_txt_path, datasets, task_type):
    model_dirs, model_titles = load_model_paths_and_titles(model_txt_path)
    evaluator = ModelEvaluator(model_dirs, model_titles, datasets, task_type=task_type)
    results_df = evaluator.evaluate()
    return results_df
