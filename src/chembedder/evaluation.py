import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForMaskedLM
from tqdm import tqdm
import random

from .models import get_model, get_metric_func

class EmbeddingEvaluator:
    """
    Handles the end-to-end evaluation of embedding models on downstream tasks.
    """
    def __init__(self, config, datasets):
        """
        Initializes the evaluator
        """
        self.config = config
        self.embedding_models = config['embedding_models']
        self.datasets = datasets
        self.run_settings = config['run_settings']
        self.task_type = self.run_settings['task_type']
        self.n_experiments = self.run_settings['n_experiments']
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔬 Using device: {self.device}")

    def set_seed(self, seed):
        """Sets the random seed for reproducibility."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def get_cls_embeddings(self, model, tokenizer, texts, batch_size=32):
        """
        Generates CLS token embeddings from text list
        """
        model.eval()
        all_embeddings = []
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), batch_size), desc="  🧬 Generating Embeddings", leave=False):
                batch_texts = [str(t) for t in texts[i:i+batch_size]]
                inputs = tokenizer(batch_texts, padding="longest", truncation=True, return_tensors="pt", max_length=512)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = model(**inputs, output_hidden_states=True)
                cls_embeddings = outputs.hidden_states[-1][:, 0, :]
                all_embeddings.append(cls_embeddings.cpu())
        return torch.cat(all_embeddings, dim=0).numpy()

    def evaluate(self):
        """
        Runs evaluation pipeline.
        """
        all_results = {}
        model_bar = tqdm(self.embedding_models, total=len(self.embedding_models), desc="Embedding Models")

        for model_info in model_bar:
            model_dir = model_info['path']
            title = model_info['title']
            model_bar.set_description(f"Evaluating {title}")

            tokenizer = AutoTokenizer.from_pretrained(model_dir)
            model = AutoModelForMaskedLM.from_pretrained(model_dir).to(self.device)

            model_results = {}
            for task_name, (df, label_col) in self.datasets.items():
                print(f"\nTask: {task_name}")
                smiles = df.iloc[:, 0].tolist()
                cls_embeds = self.get_cls_embeddings(model, tokenizer, smiles)
                
                X = np.stack(cls_embeds)
                y = df[label_col].astype(float if self.task_type == 'regression' else int).values

                scores = []
                fold_bar = tqdm(range(self.n_experiments), desc=f"  CV folds ({task_name})", leave=False)
                for i in fold_bar:
                    self.set_seed(42 + i)
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42 + i)
                    
                    surrogate_model = get_model(self.config['surrogate_model'])
                    metric_func, metric_name = get_metric_func(self.task_type)

                    # Train and evaluate the surrogate model
                    surrogate_model.fit(X_train, y_train)
                    y_pred = surrogate_model.predict(X_test)
                    score = metric_func(y_test, y_pred)
                    
                    scores.append(score)
                    fold_bar.set_postfix({f"{metric_name}": f"{score:.4f}"})

                mean_score = np.mean(scores)
                std_score = np.std(scores)
                model_results[task_name] = scores
                print(f"  ✅ {task_name} → Mean {metric_name} = {mean_score:.4f}, Std = {std_score:.4f}")

            all_results[title] = model_results
            
        return pd.DataFrame(all_results)

