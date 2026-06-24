import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import os
import time
import logging
import argparse
import random
import numpy as np
import torch
import torch.distributed as dist
import wandb

from transformers import AutoTokenizer, AutoModelForMaskedLM, DataCollatorForLanguageModeling, TrainingArguments, TrainerCallback
from utils import set_seed_for_reproducibility
from data import StreamingHFDataset
from data_ablation import AblationHFDataset
from trainer import StreamingTrainer, StepTimer
from balanced_sampler import BalancedTokenBatchSampler
from batch_diagnostic import BatchDiagnostics, make_diagnostic_collator
from training_metrics import MLMMetricsCallback, MLMAccuracyCallback, make_metrics_collator


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EpochSamplerCallback(TrainerCallback):
    def __init__(self, sampler, steps_per_epoch):
        self.sampler = sampler
        self.steps_per_epoch = steps_per_epoch
        self._current_epoch = 0

    def on_step_end(self, args, state, control, **kwargs):
        epoch = state.global_step // self.steps_per_epoch
        if epoch != self._current_epoch:
            self._current_epoch = epoch
            self.sampler.set_epoch(epoch)
            control.should_save = True # force checkpoint save at epoch boundary
            logger.info(f"[EpochSamplerCallback] New epoch {epoch} at step {state.global_step}")
            first_3 = [self.sampler._batches[i]['indices'][:3] for i in range(3)]
            logger.info(f"[EpochSamplerCallback] First 3 batches after reshuffle: {first_3}")
        return control


if __name__ == "__main__":
    print("PYTHON SCRIPT STARTED")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None, help="Path to ablation JSON config (mutually exclusive with --data_dirs)")
    parser.add_argument("--data_dirs", type=str, nargs='+', help="List of directories with parquet files for training.")
    parser.add_argument("--val_data_dir", type=str, required=False, help="A single data directory for validation.")
    parser.add_argument("--text_column", type=str)
    parser.add_argument("--folder_limit", type=int, default=None, help="Limit number of dataset folders to load (None = load all)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers for parallel loading")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps to simulate larger batch sizes. Default: 1")
    parser.add_argument("--tokens_per_sample", type=int, default=7168)
    parser.add_argument("--cache_size", type=int, default=5, help="Number of parquet file handles to cache. 0=disabled (original method), >0=enabled (new method). Default: 5")
    parser.add_argument("--output_path", type=str, required=True, help="Base directory for checkpoints and final model saving, usually based on SLURM_JOB_ID.")
    parser.add_argument("--determinism_variant", type=int, default=0, help="Determinism variant: 0, 1 or 2. Default: 0")
    parser.add_argument("--run_name", type=str, default=None, help="WandB run name. Defaults to auto-generated name.")
    parser.add_argument("--permute_n_bins", type=int, default=100)
    parser.add_argument("--max_padded_tokens", type=int, default=60_000)
    parser.add_argument("--max_batch_cost", type=int, default=500_000_000)
    parser.add_argument("--batch_cost_method", type=str, default="squared")
    parser.add_argument("--max_tokens", type=int, default=0)
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Base learning rate (before multiplying by gradient_accumulation_steps). Default: 5e-5")
    parser.add_argument("--num_epochs", type=int, default=3, help="Number of training epochs. Default: 3")
    parser.add_argument("--model_path", type=str, default="answerdotai/ModernBERT-base", help="HuggingFace model path or local directory. Default: answerdotai/ModernBERT-base")
    parser.add_argument("--trust_remote_code", action="store_true", default=False, help="Pass trust_remote_code=True to from_pretrained (required for some models like EuroBERT)")
    parser.add_argument("--mlm_probability", type=float, default=0.15, help="Probability of masking tokens for MLM. Default: 0.15")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint dir to resume from, or 'true' to resume from latest checkpoint in output_path/checkpoints/")
    parser.add_argument("--max_steps", type=int, default=-1, help="Override max training steps. -1 means use num_epochs * dataset size (default).")

    script_args = parser.parse_args()
    if script_args.config is None and script_args.data_dirs is None:
        raise ValueError("Must provide either --config or --data_dirs")
    print(f"PARAMETERS: BATCH_SIZE={script_args.batch_size}, NUM_WORKERS={script_args.num_workers}, GRADIENT_ACCUMULATION_STEPS={script_args.gradient_accumulation_steps}, FOLDER_LIMIT={script_args.folder_limit}, CACHE_SIZE={script_args.cache_size}, DETERMINISM_VARIANT={script_args.determinism_variant}")

    SLURM_JOB_ID = os.environ.get('SLURM_JOB_ID', 'unknown')

    # keep HF caches off the home quota, on scratch if we have it
    SCRATCH = os.environ.get("SCRATCH", os.path.expanduser("~/.cache"))
    HF_CACHE_DIR = f"{SCRATCH}/hf_cache/{SLURM_JOB_ID}"
    os.makedirs(HF_CACHE_DIR, exist_ok=True)
    os.environ["HF_DATASETS_CACHE"] = HF_CACHE_DIR
    os.environ["HF_HOME"] = HF_CACHE_DIR
    os.environ["TMPDIR"] = HF_CACHE_DIR

    print(f"Setting HF cache to: {HF_CACHE_DIR}")

    set_seed_for_reproducibility(seed=42, determinism_variant=script_args.determinism_variant)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    print(f"\n{'='*80}")
    print(f" DEBUG INFO - RANK {global_rank}")
    print(f"{'='*80}")
    print(f"Environment Variables:")
    print(f" LOCAL_RANK: {local_rank}")
    print(f" RANK (global): {global_rank}")
    print(f" WORLD_SIZE: {world_size}")
    print(f" CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'NOT SET')}")
    print(f" SLURM_PROCID: {os.environ.get('SLURM_PROCID', 'NOT SET')}")
    print(f" SLURM_LOCALID: {os.environ.get('SLURM_LOCALID', 'NOT SET')}")
    print(f" SLURM_NODEID: {os.environ.get('SLURM_NODEID', 'NOT SET')}")
    print(f" SLURM_GPUS_ON_NODE: {os.environ.get('SLURM_GPUS_ON_NODE', 'NOT SET')}")
    print(f"\nPyTorch CUDA Info:")
    print(f" torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f" torch.cuda.device_count(): {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f" Device {i}: {torch.cuda.get_device_name(i)}")
    print(f" Current device will be set to: cuda:{local_rank}")
    print(f"{'='*80}\n")

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    SLURM_JOB_ID = os.environ.get('SLURM_JOB_ID', 'unknown')
    try:
        if world_size > 1:
            dist.init_process_group("nccl", rank=global_rank, world_size=world_size)
            torch.cuda.set_device(local_rank)

        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

        if global_rank == 0:
            print(f"\n{'='*80}")
            print(f"FULL TRAINING WITH BALANCED TOKEN SAMPLER")
            print(f"{'='*80}")
            print(f"GPUs: {world_size}")
            print(f"Batch size per GPU: {script_args.batch_size}")
            print(f"Global batch size: {script_args.batch_size * world_size}")
            print(f"DataLoader workers: {script_args.num_workers}")
            print(f"{'='*80}\n")

        model_path = script_args.model_path

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForMaskedLM.from_pretrained(model_path, attn_implementation="flash_attention_2", reference_compile=False)
        model = model.to(device)

        if hasattr(torch, 'compile') and global_rank == 0:
            logger.info("Compiling model with torch.compile for speedup...")
            # model = torch.compile(model)

        model.train()

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=script_args.mlm_probability,
        )

        model_tag = os.path.basename(model_path)
        job_id = os.environ.get('SLURM_JOB_ID', 'local')

        count_col = ('text_annotated_v1_token_count'
                        if 'text_annotated_v1' in script_args.text_column
                        else 'token_count')

        if script_args.config:
            train_dataset = AblationHFDataset(
                config_path=script_args.config,
                tokenizer=tokenizer,
                split='train',
                train_size=99,
                keep_in_memory=False,
                seed=42,
            )
            data_tag = os.path.basename(script_args.config).replace('.json', '')
        else:
            train_dataset = StreamingHFDataset(
                data_dirs=script_args.data_dirs,
                text_column=script_args.text_column,
                tokenizer=tokenizer,
                folder_limit=script_args.folder_limit,
                split='train',
                train_size=99,
                keep_in_memory=False,
                min_text_length=None,
            )

            data_tag = "-".join(os.path.basename(d.rstrip("/")) for d in script_args.data_dirs)

        run_name = script_args.run_name or f"{model_tag}_{data_tag}_{job_id}"

        logger.info("Loading pre-computed sequence lengths...")

        # Fallback: if preferred token count column is missing, try the other one
        if count_col not in train_dataset.hf_dataset.column_names:
            fallback = 'text_annotated_v1_token_count' if count_col == 'token_count' else 'token_count'
            if fallback in train_dataset.hf_dataset.column_names:
                logger.warning(f"Token count column '{count_col}' not found, falling back to '{fallback}'")
                count_col = fallback
            else:
                raise ValueError(f"Token count column '{count_col}' not found!")

        lengths = train_dataset.hf_dataset[count_col]
        lengths = [min(l, 8192) for l in lengths]
        logger.info(f"Loaded {len(lengths):,} token counts")
        # 4096, 5120, 6144, 7168, 8192
        max_tokens_per_batch = script_args.batch_size * script_args.tokens_per_sample

        # batch_sampler = BalancedTokenBatchSampler(
        # lengths=lengths,
        # max_tokens=max_tokens_per_batch,
        # world_size=world_size,
        # max_batch_cost=500_000_000,
        # rank=global_rank,
        # permute_n_bins=100,
        # max_padded_tokens=60_000,
        # seed=42,
        # batch_cost_method = "squared",
        # drop_last=True,
        # )

        batch_sampler = BalancedTokenBatchSampler(
            lengths=lengths,
            max_tokens=max_tokens_per_batch if script_args.max_tokens == 0 else (script_args.max_tokens if script_args.max_tokens > 0 else None),
            max_padded_tokens=script_args.max_padded_tokens if script_args.max_padded_tokens > 0 else None,
            world_size=world_size,
            rank=global_rank,
            permute_n_bins=script_args.permute_n_bins,
            # max_padded_tokens=script_args.max_padded_tokens,
            max_batch_cost=script_args.max_batch_cost,
            batch_cost_method=script_args.batch_cost_method,
            seed=42,
            drop_last=True,
        )

        logger.info(f"BalancedSampler: {len(batch_sampler)} batches per rank")

        # Quick sanity check on 5 first indexes
        first_5 = [batch_sampler._batches[i]['indices'][:3] for i in range(min(5, len(batch_sampler._batches)))]
        print(f"[Rank {global_rank}] First 5 batches (first 3 indices each): {first_5}", flush=True)

        if global_rank == 0:
            all_sizes = [len(b['indices']) for b in batch_sampler._batches]
            all_tokens = [b['total_tokens'] for b in batch_sampler._batches]
            sizes = np.array(all_sizes)
            tokens = np.array(all_tokens)
            print(f"\n{'='*60}")
            print(f"BATCH COMPOSITION (rank 0, {len(sizes)} batches)")
            print(f"{'='*60}")
            print(f"Samples/batch: min={sizes.min()}, max={sizes.max()}, "
                f"avg={sizes.mean():.1f}, median={np.median(sizes):.0f}")
            print(f"Tokens/batch: min={tokens.min():,}, max={tokens.max():,}, "
                f"avg={tokens.mean():,.0f}, median={np.median(tokens):,.0f}")
            print(f"\nSamples/batch distribution:")
            for label, lo, hi in [
                ("1-10", 1, 10),
                ("11-50", 11, 50),
                ("51-100", 51, 100),
                ("101-200", 101, 200),
                ("201-500", 201, 500),
                ("500+", 501, 99999),
            ]:
                count = ((sizes >= lo) & (sizes <= hi)).sum()
                pct = count / len(sizes) * 100
                print(f" {label:>8}: {count:>5} batches ({pct:5.1f}%)")
            print(f"{'='*60}\n", flush=True)

            padded_tokens = []
            for b in batch_sampler._batches:
                batch_lengths = [lengths[i] for i in b['indices']]
                max_len = max(batch_lengths)
                raw = sum(batch_lengths)
                padded = len(batch_lengths) * max_len
                padded_tokens.append((raw, padded))

            avg_efficiency = np.mean([r/p for r, p in padded_tokens])
            worst_efficiency = min(r/p for r, p in padded_tokens)
            max_padded = max(p for _, p in padded_tokens)

            print(f"\n{'='*60}")
            print(f"PADDING EFFICIENCY ANALYSIS")
            print(f"{'='*60}")
            print(f"Avg padding efficiency: {avg_efficiency:.1%}")
            print(f"Worst batch efficiency: {worst_efficiency:.1%}")
            print(f"Max padded tokens/batch: {max_padded:,} ← OOM risk")
            print(f"{'='*60}\n", flush=True)

        training_args = TrainingArguments(
            output_dir=os.path.join(script_args.output_path, "checkpoints"),
            max_steps=script_args.max_steps if script_args.max_steps > 0 else (script_args.num_epochs * len(batch_sampler)) // script_args.gradient_accumulation_steps,
            per_device_train_batch_size=script_args.batch_size,
            per_device_eval_batch_size=script_args.batch_size,
            gradient_accumulation_steps=script_args.gradient_accumulation_steps,
            learning_rate=script_args.learning_rate * script_args.gradient_accumulation_steps,
            warmup_steps=1000 // script_args.gradient_accumulation_steps,
            # lr_scheduler_type="constant_with_warmup",
            weight_decay=0.01,
            max_grad_norm=1.0,
            bf16=True,
            bf16_full_eval=True,
            dataloader_num_workers=script_args.num_workers,
            dataloader_pin_memory=True,
            save_strategy="steps",
            save_steps=5000,
            save_total_limit=60,
            eval_strategy="no",
            logging_steps=500 // script_args.gradient_accumulation_steps,
            report_to="wandb" if global_rank == 0 else "none",
            remove_unused_columns=False,
            disable_tqdm=False,
            log_level="warning",
            ddp_find_unused_parameters=False,
            ddp_bucket_cap_mb=25,
            local_rank=local_rank,
            seed=42,
            run_name=run_name,
            logging_first_step=True,
        )

        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        diag = BatchDiagnostics(max_tokens_budget=max_tokens_per_batch, log_every=200, log_first_n=0)
        metrics_cb = MLMMetricsCallback(log_every=500) # Sync with logging_steps
        acc_cb = MLMAccuracyCallback(eval_every=500, device=device)

        data_collator = make_metrics_collator(data_collator, metrics_cb)
        data_collator = make_diagnostic_collator(data_collator, diag) # wrap second


        trainer = StreamingTrainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=None,
            processing_class=tokenizer,
            train_batch_sampler=batch_sampler,
            # callbacks=[StepTimer(), metrics_cb, acc_cb, diag],
            callbacks=[StepTimer(), metrics_cb, acc_cb, diag, EpochSamplerCallback(batch_sampler, len(batch_sampler))],

        )

        if global_rank == 0:
            wandb.init(name=run_name, config={
                "model": model_path,
                "batch_size": script_args.batch_size,
                "learning_rate": script_args.learning_rate,
                "num_epochs": script_args.num_epochs,
                "tokens_per_sample": script_args.tokens_per_sample,
                "gradient_accumulation_steps": script_args.gradient_accumulation_steps,
                "world_size": world_size,
                "data": data_tag,
                "max_tokens": script_args.max_tokens,
                "max_padded_tokens": script_args.max_padded_tokens,
                "max_batch_cost": script_args.max_batch_cost,
                "batch_cost_method": script_args.batch_cost_method,
            })
            wandb.log({"batch_sizes": wandb.Histogram(all_sizes)})
            wandb.log({"batch_tokens": wandb.Histogram(all_tokens)})

        if global_rank == 0:
            print(f"Starting training with balanced token sampler...")
            print(f"max_tokens_per_batch: {max_tokens_per_batch:,}")
            print(f"batches per rank: {len(batch_sampler):,}")
            t0 = time.perf_counter()

        resume_ckpt = None
        if script_args.resume_from_checkpoint:
            resume_ckpt = True if script_args.resume_from_checkpoint.lower() == 'true' else script_args.resume_from_checkpoint
            logger.info(f"Resuming from checkpoint: {resume_ckpt}")
        trainer.train(resume_from_checkpoint=resume_ckpt)

        if global_rank == 0:
            tf = time.perf_counter()
            total = tf - t0
            steps = trainer.state.global_step
            avg_step = total / steps if steps > 0 else float("nan")

            print(f"\n{'='*80}")
            print(f"TRAINING WALL TIME SUMMARY")
            print(f"{'='*80}")
            print(f">>> Total training time: {total:.1f}s ({total/60:.2f} minutes)")
            print(f">>> Total steps completed: {steps}")
            print(f">>> Average wall-time per step: {avg_step:.4f}s")
            print(f">>> GPUs used: {world_size}")
            print(f"{'='*80}\n", flush=True)


        if global_rank == 0:
            path = os.path.abspath(os.path.join(script_args.output_path, "final_model"))
            os.makedirs(path, exist_ok=True)
            model.save_pretrained(path)
            tokenizer.save_pretrained(path)
            print(f"Model saved to {path}")
            os.sync()

        if torch.distributed.is_initialized():
            torch.distributed.barrier()
            dist.destroy_process_group()

    except Exception as e:
        raise e