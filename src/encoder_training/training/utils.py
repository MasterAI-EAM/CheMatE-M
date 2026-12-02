import os
import random
import numpy as np
import torch

def set_seed_for_reproducibility(seed=42, determinism_variant=0):
    """
    Set all random seeds for full reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU

    # CUDA & cuDNN settings for determinism
    if determinism_variant == 0: # base
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    elif determinism_variant == 1: # no determinism
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
    elif determinism_variant == 2: # no determinism, benchmark
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    else:
        raise Exception("Unknown determinism variant")

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # YOu can disable TF32 for exact reproducibility
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"All seeds set to {seed} for full reproducibility")