import time, logging
from collections import deque

logger = logging.getLogger(__name__)

# Lightweight metrics + timing callbacks for the contrastive training loop.
class StepTimer:
    """Wall-clock time per step, logged to wandb to track training efficiency"""

    def __init__(self, wandb_run=None):
        self._t0 = None # set on step_start, cleared on step_end
        self.wandb_run = wandb_run
        self.step_times = deque(maxlen=100) # rolling window for avg_step_time

    def step_start(self):
        if self._t0 is None:
            self._t0 = time.perf_counter()

    def step_end(self, step: int):
        if self._t0 is None: # step_start was never called
            return
        elapsed = time.perf_counter() - self._t0
        self.step_times.append(elapsed)
        if self.wandb_run is not None:
            self.wandb_run.log({"perf/time_per_step": elapsed}, step=step)
        self._t0 = None

    @property
    def avg_step_time(self):
        if not self.step_times:
            return 0.0
        return sum(self.step_times) / len(self.step_times)


class ContrastiveMetricsCallback:
    """Tracks loss (rolling avg + spike detection), throughput, lr and any extra contrastive
    health metrics the trainer passes in. Logs to wandb every log_every steps."""

    def __init__(self, log_every: int = 100, wandb_run=None, rank: int = 0):
        self.log_every = log_every
        self.wandb_run = wandb_run
        self.rank = rank
        self._loss_history = deque(maxlen=50)
        self._tokens_history = deque(maxlen=50)
        self._step_t0 = None

    def on_step_start(self):
        if self._step_t0 is None:
            self._step_t0 = time.perf_counter()

    def on_step_end(self, step: int, loss: float, n_tokens: int, lr: float, extra_metrics=None):
        self._loss_history.append(loss)
        elapsed = time.perf_counter() - self._step_t0 if self._step_t0 else 1.0 # 1.0 fallback if on_step_start was skipped
        tokens_per_sec = n_tokens / elapsed
        self._tokens_history.append(tokens_per_sec)
        extra_metrics = extra_metrics or {}
        self._step_t0 = None

        # spike detection: flag a step whose loss jumps above 2x the recent rolling avg
        if len(self._loss_history) >= 10:
            rolling_avg = sum(list(self._loss_history)[:-1]) / (len(self._loss_history) - 1)
            if loss > 2.0 * rolling_avg:
                logger.warning(f"[Rank {self.rank}] Loss spike at step {step}: {loss:.4f} (avg {rolling_avg:.4f})")

        if step % self.log_every == 0 and self.rank == 0:
            avg_loss = sum(self._loss_history) / len(self._loss_history)
            avg_tps = sum(self._tokens_history) / len(self._tokens_history)

            if self.wandb_run is not None:
                payload = {"train/loss": loss,
                    "train/loss_avg": avg_loss,
                    "train/lr": lr,
                    "perf/tokens_per_sec": avg_tps,}
                payload.update(extra_metrics) # contrastive health metrics from the trainer
                self.wandb_run.log(payload, step=step)

            # console line, with whatever health metrics we got this step
            health_summary = []
            if "train/top1_retrieval_acc" in extra_metrics:
                health_summary.append(f"top1 {extra_metrics['train/top1_retrieval_acc']:.3f}")
            if "train/similarity_margin" in extra_metrics:
                health_summary.append(f"margin {extra_metrics['train/similarity_margin']:.3f}")
            if "train/grad_norm" in extra_metrics:
                health_summary.append(f"grad {extra_metrics['train/grad_norm']:.2f}")
            health_suffix = f" | {' | '.join(health_summary)}" if health_summary else ""
            logger.info(
                f"Step {step:6d} | loss {loss:.4f} (avg {avg_loss:.4f}) "
                f"| lr {lr:.2e} | {tokens_per_sec:.0f} tok/s{health_suffix}"
            )
