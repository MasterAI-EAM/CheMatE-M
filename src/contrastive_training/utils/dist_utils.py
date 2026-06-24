# DDP helpers: bring up / tear down the NCCL process group from torchrun env vars.
import os
import logging
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


# init the NCCL process group from the torchrun env vars (RANK / LOCAL_RANK / WORLD_SIZE)
def init_distributed():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")

    logger.info(f"DDP init: rank={rank}, local_rank={local_rank}, world_size={world_size}")
    return rank, local_rank, world_size


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(): # rank 0 (or single-process runs)
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def barrier():
    if dist.is_initialized():
        dist.barrier()
