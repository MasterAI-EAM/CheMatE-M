import time
import math
import torch
import logging
import numpy as np
import wandb
from transformers import TrainerCallback

logger = logging.getLogger(__name__)


class MLMMetricsCallback(TrainerCallback):
    def __init__(self, log_every: int = 100, loss_spike_threshold: float = 2.0):
        self.log_every = log_every
        self.loss_spike_threshold = loss_spike_threshold

        self._step_start_time = None
        self._tokens_this_step = 0

        self._recent_losses = []
        self._loss_window = 200

        self._acc_throughput = []       # tokens/sec samples
        self._acc_seq_lens = []         # sequence lengths seen
        self._acc_batch_sizes = []      # samples per batch
        self._acc_mask_rates = []       # actual mask percentages
        self._acc_losses = []           # per-step losses

        self._total_tokens_processed = 0
        self._training_start_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._training_start_time = time.perf_counter()
        logger.info("[MLMMetrics] Tracking: accuracy, perplexity, throughput, "
                     "grad norm, loss spikes, seq lengths, mask rate")

    def on_step_begin(self, args, state, control, **kwargs):
        self._step_start_time = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return

        step = state.global_step
        elapsed = time.perf_counter() - self._step_start_time if self._step_start_time else 0
        loss = getattr(state, 'current_step_loss', None)

        if loss is None and state.log_history:
            latest = state.log_history[-1]
            if 'loss' in latest:
                loss = latest['loss']

        if loss is not None:
            self._acc_losses.append(loss)
            self._recent_losses.append(loss)

            if len(self._recent_losses) > self._loss_window:
                self._recent_losses = self._recent_losses[-self._loss_window:]

            if len(self._recent_losses) > 50:
                avg_loss = np.mean(self._recent_losses[:-1])
                if avg_loss > 1e-9 and loss > avg_loss * self.loss_spike_threshold:
                    logger.warning(
                        f"[MLMMetrics] LOSS SPIKE at step {step}: "
                        f"{loss:.4f} vs rolling avg {avg_loss:.4f} "
                        f"({loss/avg_loss:.1f}x)"
                    )

        if self._tokens_this_step > 0 and elapsed > 0:
            tps = self._tokens_this_step / elapsed
            self._acc_throughput.append(tps)
            self._total_tokens_processed += self._tokens_this_step

        if step > 0 and step % self.log_every == 0:
            self._log_periodic_metrics(step, state, args)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or logs is None:
            return
        if 'loss' in logs:
            loss = logs['loss']
            perplexity = math.exp(min(loss, 20.0))
            logs['mlm/perplexity'] = perplexity
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log({'mlm/perplexity': perplexity}, commit=False)
            except ImportError:
                pass

    @staticmethod
    @torch.no_grad()
    def compute_mlm_accuracy(model, batch, device, top_k=(1, 5)):
        model.eval()

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch.get('attention_mask', torch.ones_like(input_ids)).to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # (batch, seq_len, vocab_size)

        mask = labels != -100
        n_masked = mask.sum().item()

        if n_masked == 0:
            model.train()
            return None

        masked_logits = logits[mask]
        masked_labels = labels[mask]

        results = {}
        for k in top_k:
            topk_preds = masked_logits.topk(k, dim=-1).indices  # (n_masked, k)
            correct = (topk_preds == masked_labels.unsqueeze(-1)).any(dim=-1)
            results[f'mlm/acc_top{k}'] = correct.float().mean().item()

        seq_lens = attention_mask.sum(dim=-1).float()
        n_tokens = attention_mask.sum().item()

        results['mlm/mask_rate'] = n_masked / max(n_tokens, 1)
        results['mlm/seq_len_avg'] = seq_lens.mean().item()
        results['mlm/seq_len_max'] = seq_lens.max().item()
        results['mlm/batch_size'] = input_ids.shape[0]
        results['mlm/n_tokens'] = n_tokens

        model.train()
        return results

    def _log_periodic_metrics(self, step, state, args):
        metrics = {}

        if self._acc_throughput:
            avg_tps = np.mean(self._acc_throughput)
            metrics['perf/tokens_per_sec_per_gpu'] = avg_tps
            metrics['perf/tokens_per_sec_global'] = avg_tps * args.world_size

            elapsed_total = time.perf_counter() - self._training_start_time
            metrics['perf/total_tokens_processed'] = self._total_tokens_processed
            metrics['perf/avg_tokens_per_sec_overall'] = (
                self._total_tokens_processed / elapsed_total if elapsed_total > 0 else 0
            )

        if self._acc_losses:
            metrics['mlm/loss_std'] = np.std(self._acc_losses)
            metrics['mlm/loss_min'] = np.min(self._acc_losses)
            metrics['mlm/loss_max'] = np.max(self._acc_losses)

        if wandb.run is not None:
            wandb.log(metrics, commit=False)

        parts = [f"step={step}"]
        if 'perf/tokens_per_sec_per_gpu' in metrics:
            parts.append(f"tok/s/gpu={metrics['perf/tokens_per_sec_per_gpu']:,.0f}")
        if 'mlm/loss_std' in metrics:
            parts.append(f"loss_std={metrics['mlm/loss_std']:.4f}")
        logger.info(f"[MLMMetrics] {' | '.join(parts)}")

        self._acc_throughput.clear()
        self._acc_seq_lens.clear()
        self._acc_batch_sizes.clear()
        self._acc_mask_rates.clear()
        self._acc_losses.clear()

    def on_train_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return

        elapsed = time.perf_counter() - self._training_start_time
        total_steps = state.global_step

        print(f"\n{'='*70}")
        print(f"MLM TRAINING METRICS SUMMARY")
        print(f"{'='*70}")
        print(f"  Total steps:        {total_steps:,}")
        print(f"  Total time:         {elapsed/60:.1f} min")
        print(f"  Total tokens:       {self._total_tokens_processed:,.0f}")
        print(f"  Avg tok/s/GPU:      {self._total_tokens_processed/elapsed:,.0f}")
        if self._recent_losses:
            final_loss = np.mean(self._recent_losses[-50:])
            print(f"  Final loss (avg50): {final_loss:.4f}")
            print(f"  Final perplexity:   {math.exp(min(final_loss, 20)):.2f}")
        print(f"{'='*70}\n")


class MLMAccuracyCallback(TrainerCallback):
    def __init__(self, eval_every: int = 500, device=None):
        self.eval_every = eval_every
        self.device = device

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if not state.is_world_process_zero:
            return
        if state.global_step % self.eval_every != 0 or state.global_step == 0:
            return

        batch = getattr(state, 'current_batch', None)
        if batch is None or model is None:
            return

        results = MLMMetricsCallback.compute_mlm_accuracy(
            model, batch, self.device
        )

        if results is None:
            return

        try:
            if wandb.run is not None:
                wandb.log({
                    'mlm/acc_top1': results['mlm/acc_top1'],
                    'mlm/acc_top5': results['mlm/acc_top5'],
                    'mlm/mask_rate': results['mlm/mask_rate'],
                    'mlm/seq_len_avg': results['mlm/seq_len_avg'],
                    'mlm/seq_len_max': results['mlm/seq_len_max'],
                    'mlm/batch_size': results['mlm/batch_size'],
                    'mlm/n_tokens': results['mlm/n_tokens'],
                }, commit=False)
        except ImportError:
            pass

        logger.info(
            f"[MLMAccuracy] step={state.global_step} | "
            f"top1={results['mlm/acc_top1']:.3f} | "
            f"top5={results['mlm/acc_top5']:.3f} | "
            f"mask_rate={results['mlm/mask_rate']:.3f} | "
            f"seq_len={results['mlm/seq_len_avg']:.0f}"
        )


def make_metrics_collator(base_collator, metrics_callback):
    def wrapper(features):
        batch = base_collator(features)
        if 'input_ids' in batch:
            metrics_callback._tokens_this_step = batch['input_ids'].numel()
        return batch
    return wrapper