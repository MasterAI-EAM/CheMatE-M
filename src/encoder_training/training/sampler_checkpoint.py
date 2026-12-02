import os
import logging
from transformers import TrainerCallback

logger = logging.getLogger(__name__)


class SamplerCheckpointCallback(TrainerCallback):
    def __init__(self, batch_sampler):
        self.batch_sampler = batch_sampler

    def on_save(self, args, state, control, **kwargs):
        checkpoint_dir = os.path.join(
            args.output_dir, f"checkpoint-{state.global_step}"
        )
        if os.path.isdir(checkpoint_dir):
            self.batch_sampler.save_to_checkpoint(checkpoint_dir)

    def on_epoch_begin(self, args, state, control, **kwargs):
        epoch = int(state.epoch)
        if epoch != self.batch_sampler.epoch:
            logger.info(f"[SamplerCheckpoint] New epoch {epoch}, rebuilding sampler plan")
            self.batch_sampler.set_epoch(epoch)