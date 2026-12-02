import os
import time
import torch
import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    TrainerCallback
)
import wandb

class StepTimer(TrainerCallback):
    def __init__(self):
        self.step_times = []

    def on_step_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self._start = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.step_times.append(time.perf_counter() - self._start)

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero and self.step_times:
            avg_time = sum(self.step_times) / len(self.step_times)
            print(f"\n=== Average wall-time/step on {args.world_size} GPUs: {avg_time:.4f}s ===\n")

def load_data(paths):
    dfs = [pd.read_csv(p, engine='python', on_bad_lines='skip') for p in paths]
    texts = []
    for df, col in zip(dfs, ['text_clean', 'processed_text_clean']):
        texts.extend(df[col].dropna().tolist())
    return texts

def tokenize_batch(examples):
    tokens = tokenizer(
        examples['text'],
        padding='max_length',
        truncation=True,
        max_length=8192,
        return_tensors='pt'
    )
    return tokens

rank = int(os.environ.get('LOCAL_RANK', 0))
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else 'cpu')
batch_size_per_gpu = 8

tokenizer = AutoTokenizer.from_pretrained('answerdotai/ModernBERT-base')
model = AutoModelForMaskedLM.from_pretrained(
    'answerdotai/ModernBERT-base', reference_compile=False
).to(device)
model.config.output_hidden_states = True
model.eval()

paths = [
    '/iopsstor/scratch/cscs/davidsegura/dataset/dataset_8192_tok_wo_tags_wo_comp_profile.csv',
    '/iopsstor/scratch/cscs/davidsegura/dataset/procedure_processed_files_wo_tags.csv'
]
texts = load_data(paths)

np.random.seed(42)
np.random.shuffle(texts)

train_texts, val_texts = train_test_split(texts, test_size=0.2, random_state=42)

train_ds = Dataset.from_dict({'text': train_texts})
val_ds = Dataset.from_dict({'text': val_texts})

train_ds = train_ds.map(tokenize_batch, batched=True, remove_columns=['text'])
val_ds = val_ds.map(tokenize_batch, batched=True, remove_columns=['text'])

if rank == 0:
    wandb.init(
        project='cpt-modernbert',
        name='8192-tok-mlm-new-procedures-60-epochs',
        id='u1a3mw8b',
        resume='must'
    )

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=0.15,
    pad_to_multiple_of=8192
)

training_args = TrainingArguments(
    output_dir='/iopsstor/scratch/cscs/davidsegura/scripts/results',
    num_train_epochs=60,
    per_device_train_batch_size=batch_size_per_gpu,
    save_strategy='epoch',
    save_total_limit=2,
    evaluation_strategy='epoch',
    logging_steps=1000,
    bf16=True,
    report_to='wandb',
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    callbacks=[StepTimer()],
)

trainer.train(resume_from_checkpoint=(
    '/iopsstor/scratch/cscs/davidsegura/scripts/results/checkpoint-521136'
))

if rank == 0:
    model_to_save = getattr(model, 'module', model)
    save_path = (
        '/iopsstor/scratch/cscs/davidsegura/models/'
        'fine-web-modernbert-base-8192-multi-tok-new-procedure-'
        '60-epochs-notags'
    )
    model_to_save.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

torch.distributed.barrier()

def get_cls_embeddings(texts, batch_size=1):
    model.eval()
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(
                batch,
                padding='max_length',
                truncation=True,
                max_length=8192,
                return_tensors='pt'
            ).to(device)
            outputs = model(**inputs, output_hidden_states=True)
            final_state = outputs.hidden_states[-1]
            cls = final_state[:, 0, :] if final_state.dim() == 3 else final_state
            embeddings.append(cls.cpu().numpy())
    return np.concatenate(embeddings, axis=0)

tokenizer = AutoTokenizer.from_pretrained(save_path)
model = AutoModelForMaskedLM.from_pretrained(save_path).to(device)