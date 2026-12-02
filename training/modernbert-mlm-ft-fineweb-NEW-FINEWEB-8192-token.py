import os
import time
import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForMaskedLM,
    DataCollatorForLanguageModeling, Trainer,
    TrainingArguments, TrainerCallback
)
import wandb
import logging


WANDB_API_KEY = ""
WANDB_PROJECT = "cpt-modernbert"
WANDB_RUN_NAME = "8192-multi-tok-new-fineweb-1M5-10ep-notags"

MODEL_NAME = "answerdotai/ModernBERT-base"
ORIG_CSV = "/capstor/store/cscs/swissai/a131/jgoumaz/CEMB_v0/FineWeb-chemV1-chunk_006-threshold_3.80-id_0001627324_0001882585_annotated_v1.csv"
NEW_CSV = "/iopsstor/scratch/cscs/davidsegura/dataset/procedure_processed_files_wo_tags.csv"
OUTPUT_DIR = "/iopsstor/scratch/cscs/davidsegura/"
FINAL_MODEL_PATH = "/iopsstor/scratch/cscs/davidsegura/models/fine-web-modernbert-base-8192-multi-tok-NEW-FINEWEB-TEST"
MAX_LENGTH = 8192
BATCH_SIZE = 8
EPOCHS = 10
LOGGING_STEPS = 1000
MLM_PROB = 0.15



os.environ["WANDB_API_KEY"] = WANDB_API_KEY
os.environ["TOKENIZERS_PARALLELISM"] = "false"
local_rank = int(os.environ.get("LOCAL_RANK", 0))
device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
logger = logging.getLogger(__name__)

class StepTimer(TrainerCallback):
    def __init__(self):
        self.step_times = []

    def on_step_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self._t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.step_times.append(time.perf_counter() - self._t0)

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero and self.step_times:
            avg = sum(self.step_times) / len(self.step_times)
            logger.info(f"=== Average wall-time/step on {args.world_size} GPUs: {avg:.4f}s ===")
            print(f"=== Average wall-time/step on {args.world_size} GPUs: {avg:.4f}s ===", flush=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME, reference_compile=False).to(device)
model.config.output_hidden_states = True
model.eval()

import glob

FINEWEB_DIR = "/capstor/store/cscs/swissai/a131/jgoumaz/CEMB_v0"

fineweb_files = glob.glob(os.path.join(FINEWEB_DIR, "FineWeb-chemV1-chunk_*_annotated_v1.csv"))

print(f"Found {len(fineweb_files)} FineWeb CSVs.")

fineweb_texts = []

total_token_count = 0

for file_path in fineweb_files:
    try:
        df = pd.read_csv(file_path, engine="python", on_bad_lines="skip", usecols=['text_annotated_v1'])
        if "text_annotated_v1" in df.columns:
            total = df.shape[0]
            nulls = df["text_annotated_v1"].isna().sum()
            dups = df["text_annotated_v1"].dropna().duplicated().sum()
            clean = df["text_annotated_v1"].dropna().drop_duplicates().shape[0]

            # if "token_count" in df.columns:
            #     token_sum = pd.to_numeric(df["token_count"], errors="coerce").sum()
            #     total_token_count += token_sum
            # else:
            #     token_sum = "N/A"

            # print(f"📄 {os.path.basename(file_path)} — total: {total}, nulls: {nulls}, duplicates: {dups}, clean: {clean}, token_sum: {token_sum}")
            print(f"📄 {os.path.basename(file_path)} — total: {total}, nulls: {nulls}, duplicates: {dups}, clean: {clean}")
            
            texts = df["text_annotated_v1"].dropna().drop_duplicates().tolist()
            fineweb_texts.extend(texts)
        else:
            print(f"⚠️ Skipped {file_path} — no 'text_annotated_v1' column")
    except Exception as e:
        print(f"Error reading {file_path}: {e}")

print(f"\nTotal clean FineWeb samples collected: {len(fineweb_texts)}")
print(f"Total token count from FineWeb: {int(total_token_count):,}")

df_orig = pd.read_csv(ORIG_CSV, engine='python', on_bad_lines='skip')
df_new = pd.read_csv(NEW_CSV, engine='python', on_bad_lines='skip')

print(f"\n🔹 ORIG shape: {df_orig.shape}, NEW shape: {df_new.shape}")
print(f"🔹 ORIG nulls: {df_orig['text_annotated_v1'].isnull().sum()}, dups: {df_orig['text_annotated_v1'].duplicated().sum()}")
print(f"🔹 Sample text: {df_orig['text_annotated_v1'].dropna().iloc[0][:200]}...")

texts = (
    df_orig['text_annotated_v1'].dropna().head(1000).tolist() +
    df_new['processed_text_clean'].dropna().head(1000).tolist() +
    fineweb_texts
)

print("Loaded and parsed all text datasets.")

np.random.seed(42)
np.random.shuffle(texts)

train_texts, val_texts = train_test_split(texts, test_size=0.2, random_state=42)
print(f"Training samples: {len(train_texts)}, Validation samples: {len(val_texts)}")
print(f"Texts shuffled. Total: {len(texts)}. Train: {len(train_texts)}, Val: {len(val_texts)}")


train_dataset = Dataset.from_dict({"text": train_texts})
val_dataset = Dataset.from_dict({"text": val_texts})


def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True,
                     max_length=MAX_LENGTH, return_tensors="pt")

train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
val_dataset = val_dataset.map(tokenize_function, batched=True, remove_columns=["text"])

if local_rank == 0:
    wandb.login(key=WANDB_API_KEY, relogin=True)
    wandb.init(project=WANDB_PROJECT, name=WANDB_RUN_NAME)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=MLM_PROB,
    pad_to_multiple_of=MAX_LENGTH
)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    save_strategy="epoch",
    save_total_limit=2,
    evaluation_strategy="epoch",
    logging_steps=LOGGING_STEPS,
    bf16=True,
    report_to="wandb",
    remove_unused_columns=False,
    disable_tqdm=True,
    log_level="info",
)

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    callbacks=[StepTimer()],
)

global_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

if global_rank == 0:
    t0 = time.perf_counter()

trainer.train()

if global_rank == 0:
    tf = time.perf_counter()
    total_time = tf - t0
    steps = trainer.state.global_step
    print(f"\nTotal training time: {total_time:.1f}s over {steps} steps")
    print(f"Average wall-time per step: {total_time / steps:.4f}s\n", flush=True)

    model.save_pretrained(FINAL_MODEL_PATH)
    tokenizer.save_pretrained(FINAL_MODEL_PATH)
    print(f"Model and tokenizer saved to: {FINAL_MODEL_PATH}")

torch.distributed.barrier()

def get_cls_embeddings(texts, batch_size=1):
    model.eval()
    embeddings_list = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = tokenizer(batch, padding="max_length", truncation=True,
                               return_tensors="pt", max_length=MAX_LENGTH)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]

            if last_hidden.dim() == 3:
                cls_embeddings = last_hidden[:, 0, :]
            else:
                print(f"Careful: Unexpected shape: {last_hidden.shape}")
                cls_embeddings = last_hidden

            embeddings_list.append(cls_embeddings.cpu().numpy())

    return np.concatenate(embeddings_list, axis=0)

tokenizer = AutoTokenizer.from_pretrained(FINAL_MODEL_PATH)
model = AutoModelForMaskedLM.from_pretrained(FINAL_MODEL_PATH).to(device)
