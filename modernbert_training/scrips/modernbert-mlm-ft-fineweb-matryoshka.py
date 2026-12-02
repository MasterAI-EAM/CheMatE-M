import os
import time
import torch
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
import wandb
from transformers import AutoTokenizer, AutoModelForMaskedLM, TrainerCallback
from sentence_transformers import SentenceTransformer, InputExample
from sentence_transformers.losses import MultipleNegativesRankingLoss, MatryoshkaLoss
from torch.utils.data import DataLoader


class StepTimer(TrainerCallback):
    """Callback to measure average wall-clock time per training step."""
    def __init__(self):
        self.step_times = []

    def on_step_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self._t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            elapsed = time.perf_counter() - self._t0
            self.step_times.append(elapsed)

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero and self.step_times:
            avg = sum(self.step_times) / len(self.step_times)
            print(f"\n=== Average wall-time/step on {args.world_size} GPUs: {avg:.4f}s ===\n")


local_rank = int(os.environ.get("LOCAL_RANK", 0))
os.environ["TOKENIZERS_PARALLELISM"] = "false"
device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "/iopsstor/scratch/cscs/davidsegura/models/fine-web-modernbert-base-8192-multi-tok-new-procedure-60-epochs-notags"
WANDB_PROJECT = "chembed"
WANDB_RUN_NAME = "1M-ft-matryoshka-chemodernebrt-moltextnet"
CHUNKSIZE = 200_000
MAX_ROWS = 1_000_000
# MAX_ROWS = 100
BATCH_SIZE = 8
EPOCHS = 5
WARMUP_STEPS = 100
OUTPUT_PATH = "/iopsstor/scratch/cscs/davidsegura/models/matryoshka-chembed-1M-moltextnet"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
base_model = AutoModelForMaskedLM.from_pretrained(
    MODEL_PATH,
    reference_compile=False
).to(device)
base_model.config.output_hidden_states = True
base_model.eval()

reader = pd.read_json(
    "/iopsstor/scratch/cscs/davidsegura/scripts/moltextnet.jsonl",
    lines=True,
    chunksize=CHUNKSIZE,
)
pieces, count = [], 0
for chunk in reader:
    pieces.append(chunk)
    count += len(chunk)
    if count >= MAX_ROWS:
        break
raw_df = pd.concat(pieces, ignore_index=True).iloc[:MAX_ROWS]
print(f"Loaded dataset shape: {raw_df.shape}")

train_df, val_df = train_test_split(raw_df, test_size=0.2, random_state=42)

train_examples = [
    InputExample(texts=[smiles, desc])
    for smiles, desc in zip(
        train_df["canonical_smiles"],
        train_df["description"]
    )
]
train_loader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE, drop_last=True )

if local_rank == 0:
    wandb.init(project=WANDB_PROJECT, name=WANDB_RUN_NAME)

model = SentenceTransformer(MODEL_PATH)

base_loss = MultipleNegativesRankingLoss(model=model)
matryoshka_loss = MatryoshkaLoss(
    model=model,
    loss=base_loss,
    matryoshka_dims=[768, 512, 256, 128, 64],
    matryoshka_weights=[1, 1, 1, 1, 1]
)

model.fit(
    train_objectives=[(train_loader, matryoshka_loss)],
    epochs=EPOCHS,
    warmup_steps=WARMUP_STEPS,
    output_path=OUTPUT_PATH
)

if local_rank == 0:
    model_to_save = model.module if hasattr(model, 'module') else model
    model_to_save.save_pretrained(OUTPUT_PATH)
    tokenizer.save_pretrained(OUTPUT_PATH)
    print(f"Model and tokenizer saved at {OUTPUT_PATH}")

torch.distributed.barrier()
