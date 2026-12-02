"""
Batch Diagnostics Callback for BalancedTokenBatchSampler.

Measures per-batch:
  - raw tokens (sum of actual token counts)
  - padded tokens (num_samples x max_seq_len = actual GPU cost)
  - padding efficiency (raw / padded)
  - budget utilization (raw / max_tokens_budget)
  - num samples per batch

FIX: HuggingFace Trainer does NOT pass `inputs` to on_step_end callbacks.
The collator also runs in DataLoader worker subprocesses (num_workers > 0),
so we cannot mutate callback state from within the collator either.

Solution: use a shared DiagBuffer object (a simple mutable dict wrapper).
The collator writes stats into the buffer from the main process (after workers
deliver the batch), and on_step_end reads from it in the same step.

Usage:
    diag = BatchDiagnostics(max_tokens_budget=batch_size * tokens_per_sample, log_every=200)
    data_collator = make_metrics_collator(data_collator, metrics_cb)
    data_collator = make_diagnostic_collator(data_collator, diag)   # wrap last

    trainer = StreamingTrainer(
        ...
        callbacks=[diag],
    )
"""

import logging
import numpy as np
import torch
import time
from transformers import TrainerCallback

logger = logging.getLogger(__name__)


class _DiagBuffer:
    """Shared mutable buffer between the collator wrapper and the callback."""
    def __init__(self):
        self.raw     = None
        self.padded  = None
        self.samples = None
        self.max_seq = None

    def write(self, raw, padded, samples, max_seq):
        self.raw     = raw
        self.padded  = padded
        self.samples = samples
        self.max_seq = max_seq

    def ready(self):
        return self.raw is not None

    def clear(self):
        self.raw = self.padded = self.samples = self.max_seq = None


class BatchDiagnostics(TrainerCallback):
    def __init__(self, max_tokens_budget, log_every=100, log_first_n=10):
        """
        Args:
            max_tokens_budget: the max_tokens you passed to BalancedTokenBatchSampler
            log_every: log aggregate stats every N steps
            log_first_n: also log individual batch stats for the first N steps
        """
        self.max_tokens_budget = max_tokens_budget
        self.log_every = log_every
        self.log_first_n = log_first_n
        self.buffer = _DiagBuffer()  # shared with make_diagnostic_collator

        self.raw_tokens = []
        self.padded_tokens = []
        self.num_samples = []
        self.max_seq_lens = []
        self.padding_efficiencies = []
        self.budget_utilizations = []
    def on_step_begin(self, args, state, control, **kwargs):
        self._t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        elapsed = time.perf_counter() - self._t0 if hasattr(self, '_t0') else None

        inputs = getattr(state, 'current_batch', None)
        if inputs is None or 'input_ids' not in inputs:
            return

        bs, seq_len = inputs['input_ids'].shape
        attention_mask = inputs.get('attention_mask', None)
        raw     = int(attention_mask.sum()) if attention_mask is not None else bs * seq_len
        padded  = bs * seq_len

        efficiency  = raw / padded if padded > 0 else 0.0
        utilization = raw / self.max_tokens_budget if self.max_tokens_budget > 0 else 0.0

        self.raw_tokens.append(raw)
        self.padded_tokens.append(padded)
        self.num_samples.append(bs)
        self.max_seq_lens.append(seq_len)
        self.padding_efficiencies.append(efficiency)
        self.budget_utilizations.append(utilization)

        step = len(self.raw_tokens)

        if step <= self.log_first_n:
            logger.info(
                f"[BatchDiag] Step {step}: "
                f"samples={bs}, max_seq={seq_len}, "
                f"raw={raw:,}, padded={padded:,}, "
                f"pad_eff={efficiency:.1%}, budget_util={utilization:.1%}"
            )

        if step % self.log_every == 0:
            self._log_aggregate(step)

        if args.local_rank in (-1, 0):
            try:
                import wandb
                if wandb.run is not None:
                    log_dict = {
                        "diag/padding_efficiency": efficiency,
                        "diag/padded_tokens": padded,
                        "diag/raw_tokens": raw,
                        "diag/num_samples": bs,
                        "diag/max_seq_len": seq_len,
                        "diag/budget_utilization": utilization,
                    }
                    if elapsed is not None and elapsed > 0:
                        log_dict.update({
                            "perf/tokens_per_sec": raw / elapsed,
                            "perf/samples_per_sec": bs / elapsed,
                            "perf/steps_per_sec": 1.0 / elapsed,
                        })
                    wandb.log(log_dict)
            except Exception as e:
                logger.warning(f"[BatchDiag] wandb log failed: {e}")

    # def on_step_end(self, args, state, control, **kwargs):
    #     inputs = getattr(state, 'current_batch', None)
    #     if inputs is None or 'input_ids' not in inputs:
    #         return

    #     bs, seq_len = inputs['input_ids'].shape
    #     attention_mask = inputs.get('attention_mask', None)
    #     raw     = int(attention_mask.sum()) if attention_mask is not None else bs * seq_len
    #     padded  = bs * seq_len

    #     efficiency  = raw / padded if padded > 0 else 0.0
    #     utilization = raw / self.max_tokens_budget if self.max_tokens_budget > 0 else 0.0

    #     self.raw_tokens.append(raw)
    #     self.padded_tokens.append(padded)
    #     self.num_samples.append(bs)
    #     self.max_seq_lens.append(seq_len)
    #     self.padding_efficiencies.append(efficiency)
    #     self.budget_utilizations.append(utilization)

    #     step = len(self.raw_tokens)

    #     if step <= self.log_first_n:
    #         logger.info(
    #             f"[BatchDiag] Step {step}: "
    #             f"samples={bs}, max_seq={seq_len}, "
    #             f"raw={raw:,}, padded={padded:,}, "
    #             f"pad_eff={efficiency:.1%}, budget_util={utilization:.1%}"
    #         )

    #     if step % self.log_every == 0:
    #         self._log_aggregate(step)

    #     if args.local_rank in (-1, 0):
    #         try:
    #             import wandb
    #             if wandb.run is not None:
    #                 wandb.log({
    #                     "diag/padding_efficiency": efficiency,
    #                     "diag/padded_tokens": padded,
    #                     "diag/raw_tokens": raw,
    #                     "diag/num_samples": bs,
    #                     "diag/max_seq_len": seq_len,
    #                     "diag/budget_utilization": utilization,
    #                 }, step=state.global_step)
    #         except Exception as e:
    #             logger.warning(f"[BatchDiag] wandb log failed: {e}")

    def _log_aggregate(self, step):
        recent = min(self.log_every, len(self.raw_tokens))
        r = self.raw_tokens[-recent:]
        p = self.padded_tokens[-recent:]
        s = self.num_samples[-recent:]
        l = self.max_seq_lens[-recent:]
        e = self.padding_efficiencies[-recent:]
        u = self.budget_utilizations[-recent:]

        worst_idx = int(np.argmin(e))

        logger.info(
            f"[BatchDiag] Steps {step - recent + 1}-{step} (last {recent}):\n"
            f"  Avg: samples={np.mean(s):.1f}, max_seq={np.mean(l):.0f}, "
            f"raw={np.mean(r):,.0f}, padded={np.mean(p):,.0f}\n"
            f"  Padding efficiency: {np.mean(e):.1%} avg "
            f"(worst: {e[worst_idx]:.1%} with {s[worst_idx]} samples, max_seq={l[worst_idx]})\n"
            f"  Budget utilization: {np.mean(u):.1%} avg\n"
            f"  Overall ({len(self.raw_tokens)} steps): "
            f"pad_eff={np.mean(self.padding_efficiencies):.1%}, "
            f"budget_util={np.mean(self.budget_utilizations):.1%}"
        )

    def on_train_end(self, args, state, control, **kwargs):
        if not self.raw_tokens:
            return

        total_raw    = sum(self.raw_tokens)
        total_padded = sum(self.padded_tokens)

        logger.info(
            f"\n{'='*70}\n"
            f"[BatchDiag] FINAL SUMMARY ({len(self.raw_tokens)} steps)\n"
            f"{'='*70}\n"
            f"  Total raw tokens processed:    {total_raw:>15,}\n"
            f"  Total padded tokens processed: {total_padded:>15,}\n"
            f"  Overall padding efficiency:    {total_raw/total_padded:>14.1%}\n"
            f"  Avg budget utilization:        {np.mean(self.budget_utilizations):>14.1%}\n"
            f"\n"
            f"  Samples/batch:  avg={np.mean(self.num_samples):.1f}, "
            f"min={min(self.num_samples)}, max={max(self.num_samples)}\n"
            f"  Max seq len:    avg={np.mean(self.max_seq_lens):.0f}, "
            f"min={min(self.max_seq_lens)}, max={max(self.max_seq_lens)}\n"
            f"  Pad efficiency: avg={np.mean(self.padding_efficiencies):.1%}, "
            f"min={min(self.padding_efficiencies):.1%}, "
            f"max={max(self.padding_efficiencies):.1%}\n"
            f"{'='*70}"
        )


def make_diagnostic_collator(original_collator, diagnostics_callback: BatchDiagnostics):
    """
    Wraps a collator to write batch shape stats into the shared DiagBuffer.
    The buffer is read back in BatchDiagnostics.on_step_end() in the main process.

    NOTE: this wrapper runs in the main process (after DataLoader workers deliver
    the batch), so writing to the shared buffer is safe.
    """
    buffer = diagnostics_callback.buffer

    def wrapper(features):
        batch = original_collator(features)
        if "input_ids" in batch:
            bs, seq_len = batch["input_ids"].shape
            attention_mask = batch.get("attention_mask", None)
            raw = int(attention_mask.sum()) if attention_mask is not None else bs * seq_len
            buffer.write(
                raw=raw,
                padded=bs * seq_len,
                samples=bs,
                max_seq=seq_len,
            )
        return batch

    return wrapper