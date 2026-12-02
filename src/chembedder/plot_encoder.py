import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import wandb

def log_loss_curves(history, wandb_run):
    """
    Parses the trainer's log history and plots training and validation loss curves.
    """
    try:
        logs = history
        train_loss = [log['loss'] for log in logs if 'loss' in log]
        train_steps = [log['step'] for log in logs if 'loss' in log]
        
        eval_loss = [log['eval_loss'] for log in logs if 'eval_loss' in log]
        eval_steps = [log['step'] for log in logs if 'eval_loss' in log]

        if not train_loss or not eval_loss:
            print("⚠️ Not enough data to plot loss curves yet.")
            return

        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(train_steps, train_loss, label="Training Loss", alpha=0.8)
        ax.plot(eval_steps, eval_loss, label="Validation Loss", marker='o', linestyle='--')
        
        ax.set_title("Training & Validation Loss Curves")
        ax.set_xlabel("Training Steps")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, which='both', linestyle='--', linewidth=0.5)
        
        wandb_run.log({"Charts/Loss Curves": wandb.Image(fig)})
        plt.close(fig)
        print(" Logged 'Loss Curves' chart to W&B.")

    except Exception as e:
        print(f" Could not generate loss curves plot: {e}")

def log_token_length_distribution(tokenizer, texts, wandb_run, title="Token Length Distribution"):
    """Logs a histogram of token lengths for a sample of texts."""
    try:
        token_lengths = [len(tokenizer.encode(str(text))) for text in texts]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(token_lengths, kde=True, ax=ax, bins=50)
        ax.set_title(title)
        ax.set_xlabel("Token Length")
        ax.set_ylabel("Frequency")
        
        wandb_run.log({f"Charts/{title}": wandb.Image(fig)})
        plt.close(fig)
        print(f" Logged '{title}' chart to W&B.")

    except Exception as e:
        print(f"⚠️ Could not generate token length distribution plot: {e}")


def log_embedding_distribution(embeddings, wandb_run, title="[CLS] Embedding Distribution"):
    """Logs a histogram of the embedding values."""
    try:
        embeddings_flat = embeddings.flatten()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(embeddings_flat, kde=True, ax=ax, bins=100)
        ax.set_title(title)
        ax.set_xlabel("Embedding Value")
        ax.set_ylabel("Frequency")
        
        wandb_run.log({f"Charts/{title}": wandb.Image(fig)})
        plt.close(fig)
        print(f"✅ Logged '{title}' chart to W&B.")
        
    except Exception as e:
        print(f" Could not generate embedding distribution plot: {e}")


def log_tsne_projection(embeddings, wandb_run, title="t-SNE Projection of [CLS] Embeddings"):
    """Logs a 2D t-SNE projection of the embeddings."""
    try:
        tsne = TSNE(n_components=2, perplexity=30, n_iter=300, random_state=42)
        embeddings_2d = tsne.fit_transform(embeddings)
        
        fig, ax = plt.subplots(figsize=(10, 10))
        scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.6)
        ax.set_title(title)
        ax.set_xlabel("t-SNE Component 1")
        ax.set_ylabel("t-SNE Component 2")
        
        wandb_run.log({f"Charts/{title}": wandb.Image(fig)})
        plt.close(fig)
        print(f" Logged '{title}' chart to W&B.")
        
    except Exception as e:
        print(f"⚠️ Could not generate t-SNE plot: {e}")
        

def log_attention_patterns(model, tokenizer, sample_text, wandb_run, max_length=512, title="Attention Pattern"):
    """Logs a heatmap of the last layer's attention weights."""
    try:
        inputs = tokenizer(str(sample_text), return_tensors='pt', max_length=max_length, truncation=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True)
        
        attention = outputs.attentions[-1]  
        
        avg_attention = torch.mean(attention[0], dim=0).cpu().numpy()
        
        tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        fig, ax = plt.subplots(figsize=(12, 12))
        sns.heatmap(avg_attention, xticklabels=tokens, yticklabels=tokens, ax=ax, cmap="viridis")
        ax.set_title(title)
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        
        wandb_run.log({f"Charts/{title}": wandb.Image(fig)})
        plt.close(fig)
        print(f"Logged '{title}' chart to W&B.")

    except Exception as e:
        print(f"Could not generate attention pattern plot: {e}")

