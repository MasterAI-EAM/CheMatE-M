import time
import logging

import torch
from torch.utils.data import DataLoader, DistributedSampler
from transformers import Trainer, TrainerCallback

logger = logging.getLogger(__name__)

class StepTimer(TrainerCallback):
    def __init__(self):
        self.step_times = []

    def on_step_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self._t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            if hasattr(self, '_t0'):
                elapsed = time.perf_counter() - self._t0
                self.step_times.append(elapsed)

                if len(self.step_times) % 100 == 0:
                    recent_avg = sum(self.step_times[-100:]) / 100
                    logger.info(f"Average time/step (last 100): {recent_avg:.3f}s")

                try:
                    import wandb
                    if wandb.run is not None:
                        wandb.log({
                            "perf/time_per_step": elapsed,
                            "perf/time_per_step_avg": sum(self.step_times) / len(self.step_times),
                        })
                except Exception as e:
                    logger.warning(f"[StepTimer] wandb log failed: {e}")

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero and self.step_times:
            avg = sum(self.step_times) / len(self.step_times)
            logger.info(f"=== Average wall-time/step (from StepTimer): {avg:.4f}s ===")
            print(f"=== Average wall-time/step (from StepTimer): {avg:.4f}s ===", flush=True)



class StreamingTrainer(Trainer):
    def __init__(self, *args, processing_class=None,
                 train_batch_sampler=None, **kwargs):
        self._train_batch_sampler = train_batch_sampler
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            loss, outputs = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        else:
            loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
            outputs = None

        if model.training:
            self.state.current_step_loss = loss.detach().item()
            self.state.current_batch = inputs  # For MLMAccuracyCallback

        return (loss, outputs) if return_outputs else loss

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        if self._train_batch_sampler is not None:
            # Use personal balanced sampler —> no DistributedSampler needed, sampler handles it internally
            # Check BalancedTokenBatchSampler
            logger.info(
                f"[Rank {self.args.process_index}] Using BalancedTokenBatchSampler: "
                f"{len(self._train_batch_sampler)} batches"
            )
            return DataLoader(
                self.train_dataset,
                batch_sampler=self._train_batch_sampler,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=True,
                prefetch_factor=4 if self.args.dataloader_num_workers > 0 else None,
                persistent_workers=True if self.args.dataloader_num_workers > 0 else False,
            )

        train_sampler = DistributedSampler(
            self.train_dataset,
            num_replicas=self.args.world_size,
            rank=self.args.process_index,
            shuffle=True,
            seed=self.args.seed,
        )

        return DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            sampler=train_sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=True,
            drop_last=True,
            prefetch_factor=4 if self.args.dataloader_num_workers > 0 else None,
            persistent_workers=True if self.args.dataloader_num_workers > 0 else False,
        )

    def get_eval_dataloader(self, eval_dataset=None) -> DataLoader:
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")

        eval_sampler = DistributedSampler(
            eval_dataset,
            num_replicas=self.args.world_size,
            rank=self.args.process_index,
            shuffle=False,
        )

        return DataLoader(
            eval_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            sampler=eval_sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=True,
            persistent_workers=True if self.args.dataloader_num_workers > 0 else False,
        )
