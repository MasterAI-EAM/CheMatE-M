# DDP contrastive training (torchrun multi-node) for CheMatE, with MNRL/NT-Xent and optional Matryoshka loss.
import os
import sys
import argparse
import logging
import json
import shutil
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import wandb
from sentence_transformers import SentenceTransformer, models

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from contrastive_training.data.pair_dataset import StreamingPairDataset
from contrastive_training.data.collator import PairCollator
from contrastive_training.models.contrastive_model import ContrastiveEncoder
from contrastive_training.training.losses import (
    NTXentLoss,
    MultipleNegativesRankingLoss,
    MatryoshkaLoss,
    all_gather_embeddings,
)
from contrastive_training.callbacks.contrastive_callbacks import (
    StepTimer,
    ContrastiveMetricsCallback,
)
from contrastive_training.utils.dist_utils import (
    init_distributed,
    cleanup,
    is_main_process,
    barrier,
)

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# retrieval-style sanity metrics for the current batch (top1 acc, similarity margins, ...)
def compute_contrastive_health_metrics(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: Optional[torch.Tensor] = None,
    ):
    with torch.no_grad():
        anchor = anchor.detach().float()
        positive = positive.detach().float()

        if dist.is_available() and dist.is_initialized():
            positive_all = all_gather_embeddings(positive)
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            positive_all = positive
            rank = 0
            world_size = 1

        batch_size = anchor.size(0)
        scores = torch.mm(anchor, positive_all.T)
        labels = torch.arange(rank * batch_size, (rank + 1) * batch_size, device=anchor.device) # this rank's positives in the gathered matrix

        positive_scores = scores[torch.arange(batch_size, device=anchor.device), labels]
        negative_scores = scores.clone()
        negative_scores[torch.arange(batch_size, device=anchor.device), labels] = float("-inf") # mask out the positives
        hardest_negative_scores = negative_scores.max(dim=1).values
        top1_accuracy = (scores.argmax(dim=1) == labels).float().mean()

        metrics = {
            "train/top1_retrieval_acc": top1_accuracy.item(),
            "train/positive_sim_mean": positive_scores.mean().item(),
            "train/hard_negative_sim_mean": hardest_negative_scores.mean().item(),
            "train/similarity_margin": (positive_scores - hardest_negative_scores).mean().item(),
            "train/batch_size_per_rank": float(batch_size),
            "train/global_batch_size": float(batch_size * world_size),
        }
        if negative is not None: # explicit (mined) negatives, if the dataset has them
            explicit_negative_scores = torch.sum(anchor * negative, dim=1)
            metrics["train/explicit_negative_sim_mean"] = explicit_negative_scores.mean().item()
            metrics["train/explicit_negative_margin"] = (positive_scores - explicit_negative_scores).mean().item()
        return metrics


def compute_grad_norm(parameters):
    total = torch.zeros(1, device="cuda")
    found_grad = False
    for parameter in parameters:
        if parameter.grad is None:
            continue
        found_grad = True
        grad = parameter.grad.detach().float()
        total += torch.sum(grad * grad)
    if not found_grad:
        return 0.0
    return torch.sqrt(total).item()


def parse_args():
    parser = argparse.ArgumentParser(description="DDP Contrastive Training")

    # data
    parser.add_argument("--data_dirs", nargs="+", required=True)
    parser.add_argument("--text_column", default="text_annotated_v1")
    parser.add_argument("--positive_column", default=None)
    parser.add_argument("--negative_column", default=None)
    parser.add_argument("--folder_limit", type=int, default=None)
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--min_text_length", type=int, default=0)

    # model
    parser.add_argument("--model_path", default="answerdotai/ModernBERT-base")
    parser.add_argument("--tokenizer_name", default=None)
    parser.add_argument("--pooling", default="cls", choices=["cls", "mean"])
    parser.add_argument("--projection_dim", type=int, default=None)

    # loss
    parser.add_argument("--loss_type", default="mnrl", choices=["ntxent", "mnrl"])
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--mnrl_scale", type=float, default=20.0)
    parser.add_argument("--matryoshka_dims", type=int, nargs="*", default=None)

    # training
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    # logging / saving
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--log_steps", type=int, default=100)
    parser.add_argument("--wandb_project", default="CheMatE-contrastive")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--export_hf_every_epoch", action="store_true")
    parser.add_argument("--export_sentence_transformer", action="store_true")

    return parser.parse_args()


def save_checkpoint(output_path, step, model, optimizer, scheduler, args):
    if not is_main_process():
        return
    ckpt_dir = os.path.join(output_path, "checkpoints", f"step_{step}")
    os.makedirs(ckpt_dir, exist_ok=True)

    torch.save(model.module.state_dict(), os.path.join(ckpt_dir, "model.pt"))
    torch.save(optimizer.state_dict(), os.path.join(ckpt_dir, "optimizer.pt"))
    torch.save(scheduler.state_dict(), os.path.join(ckpt_dir, "scheduler.pt"))

    meta = {"step": step, "args": vars(args)}
    with open(os.path.join(ckpt_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"Checkpoint saved -> {ckpt_dir}")

    # keep only the last 5 checkpoints
    ckpt_parent = os.path.join(output_path, "checkpoints")
    all_ckpts = sorted(Path(ckpt_parent).glob("step_*"), key=lambda p: int(p.name.split("_")[1]))
    for old in all_ckpts[:-5]:
        shutil.rmtree(old)
        logger.info(f"Removed old checkpoint: {old}")


def export_hf_bundle(output_path, export_name: str, model, args):
    if not is_main_process():
        return None

    export_dir = os.path.join(output_path, "exports", export_name, "hf")
    os.makedirs(export_dir, exist_ok=True)

    encoder = model.module
    encoder.backbone.save_pretrained(export_dir)
    encoder.tokenizer.save_pretrained(export_dir)

    export_meta = {
        "model_path": args.model_path,
        "tokenizer_name": args.tokenizer_name or args.model_path,
        "pooling": args.pooling,
        "projection_dim": args.projection_dim,
        "max_seq_length": args.max_seq_length,
        "normalize_embeddings": True,
    }
    with open(os.path.join(export_dir, "contrastive_export_config.json"), "w") as f:
        json.dump(export_meta, f, indent=2)

    if encoder.projection is not None: # save the projection head separately, it's not part of the backbone
        torch.save(encoder.projection.state_dict(), os.path.join(export_dir, "contrastive_projection_head.pt"))

    logger.info(f"HF export saved -> {export_dir}")
    return export_dir


def export_sentence_transformer_bundle(output_path, export_name: str, hf_dir, model, args):
    if not is_main_process() or not hf_dir:
        return

    encoder = model.module
    if encoder.projection is not None: # ST has no slot for our extra projection head
        logger.warning(f"Skipping SentenceTransformer export for {export_name}: projection head present.")
        return

    export_dir = os.path.join(output_path, "exports", export_name, "sentence_transformer")
    transformer = models.Transformer(hf_dir)
    hidden_size = encoder.backbone.config.hidden_size
    pooling = models.Pooling(
        word_embedding_dimension=hidden_size,
        pooling_mode_cls_token=args.pooling == "cls",
        pooling_mode_mean_tokens=args.pooling == "mean",
        pooling_mode_max_tokens=False,
    )
    normalize = models.Normalize()
    st_model = SentenceTransformer(modules=[transformer, pooling, normalize], device="cpu")
    st_model.max_seq_length = args.max_seq_length
    st_model.save(export_dir)
    logger.info(f"SentenceTransformer export saved -> {export_dir}")


def load_checkpoint(ckpt_dir, model, optimizer, scheduler):
    model.module.load_state_dict(torch.load(os.path.join(ckpt_dir, "model.pt"), map_location="cpu"))
    optimizer.load_state_dict(torch.load(os.path.join(ckpt_dir, "optimizer.pt"), map_location="cpu"))
    scheduler.load_state_dict(torch.load(os.path.join(ckpt_dir, "scheduler.pt"), map_location="cpu"))
    with open(os.path.join(ckpt_dir, "meta.json")) as f:
        meta = json.load(f)
    logger.info(f"Resumed from checkpoint: {ckpt_dir} (step {meta['step']})")
    return meta["step"]


def main():
    args = parse_args()

    rank, local_rank, world_size = init_distributed()
    device = torch.device(f"cuda:{local_rank}")

    torch.manual_seed(args.seed + rank)
    os.makedirs(args.output_path, exist_ok=True)

    # wandb, main process only
    wandb_run = None
    if is_main_process():
        try:
            wandb_run = wandb.init(
                project=args.wandb_project,
                config=vars(args),
                dir=os.environ.get("WANDB_DIR", args.output_path),
            )
            logger.info(f"W&B run: {wandb_run.name}")
        except Exception as e:
            logger.warning(f"W&B init failed: {e}")

    # dataset
    dataset = StreamingPairDataset(
        data_dirs=args.data_dirs,
        text_column=args.text_column,
        positive_column=args.positive_column,
        negative_column=args.negative_column,
        min_text_length=args.min_text_length,
        max_text_length=args.max_seq_length * 4,
        folder_limit=args.folder_limit,
        rank=rank,
        world_size=world_size,
        seed=args.seed,
    )

    # model
    logger.info(f"[Rank {rank}] Loading model: {args.model_path}")
    encoder = ContrastiveEncoder(
        model_name=args.model_path,
        tokenizer_name=args.tokenizer_name,
        pooling=args.pooling,
        projection_dim=args.projection_dim,
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16,
    ).to(device)

    collator = PairCollator(tokenizer=encoder.tokenizer, max_length=args.max_seq_length)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=collator,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    encoder = DDP(encoder, device_ids=[local_rank], output_device=local_rank)

    if args.max_train_steps is not None and args.max_train_steps <= 0:
        raise ValueError("--max_train_steps must be positive when provided.")

    # loss
    if args.loss_type == "ntxent":
        base_loss = NTXentLoss(temperature=args.temperature, use_all_gather=True)
    else:
        base_loss = MultipleNegativesRankingLoss(scale=args.mnrl_scale, use_all_gather=True)

    if args.matryoshka_dims:
        loss_fn = MatryoshkaLoss(base_loss=base_loss, matryoshka_dims=args.matryoshka_dims)
        logger.info(f"Using Matryoshka loss at dims: {args.matryoshka_dims}")
    else:
        loss_fn = base_loss

    # optimiser + scheduler
    optimizer = AdamW(
        encoder.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    if args.max_train_steps is not None:
        total_steps = args.max_train_steps
        logger.info(f"Using step-based LR schedule over {total_steps} optimizer steps.")
    else:
        total_steps = args.num_epochs * 100_000 # placeholder horizon when no explicit step budget is given
        logger.warning(f"--max_train_steps not set; falling back to placeholder LR horizon of {total_steps} steps.")

    warmup_steps = min(args.warmup_steps, total_steps)

    warmup_scheduler = LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_steps)
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_steps - warmup_steps),
        eta_min=args.learning_rate * 0.1,
    )
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps])

    # resume
    global_step = 0
    if args.resume_from_checkpoint:
        global_step = load_checkpoint(args.resume_from_checkpoint, encoder, optimizer, scheduler)

    # callbacks
    step_timer = StepTimer(wandb_run=wandb_run if is_main_process() else None)
    metrics_cb = ContrastiveMetricsCallback(
        log_every=args.log_steps,
        wandb_run=wandb_run if is_main_process() else None,
        rank=rank,
    )

    # training loop
    logger.info(f"[Rank {rank}] Starting contrastive training...")
    encoder.train()

    if args.max_train_steps is not None and global_step >= args.max_train_steps:
        logger.info(f"[Rank {rank}] Resume step {global_step} already meets max_train_steps={args.max_train_steps}; skipping training loop.")

    for epoch in range(args.num_epochs):
        if args.max_train_steps is not None and global_step >= args.max_train_steps:
            break

        logger.info(f"[Rank {rank}] Epoch {epoch + 1}/{args.num_epochs}")
        optimizer.zero_grad()
        accum_loss = 0.0
        accum_tokens = 0
        accum_metric_sums = {}
        accum_metric_steps = 0

        for step, batch in enumerate(dataloader):
            step_timer.step_start()
            metrics_cb.on_step_start()

            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            n_tokens = (batch["anchor_attention_mask"].sum() + batch["positive_attention_mask"].sum()).item()
            if "negative_attention_mask" in batch:
                n_tokens += batch["negative_attention_mask"].sum().item()

            with torch.autocast("cuda", dtype=torch.bfloat16):
                embeddings = encoder(
                    anchor_input_ids=batch["anchor_input_ids"],
                    anchor_attention_mask=batch["anchor_attention_mask"],
                    positive_input_ids=batch["positive_input_ids"],
                    positive_attention_mask=batch["positive_attention_mask"],
                    negative_input_ids=batch.get("negative_input_ids"),
                    negative_attention_mask=batch.get("negative_attention_mask"),
                )
                batch_health_metrics = compute_contrastive_health_metrics(
                    embeddings["anchor"],
                    embeddings["positive"],
                    embeddings.get("negative"),
                )
                loss = loss_fn(embeddings["anchor"], embeddings["positive"], embeddings.get("negative"))
                loss = loss / args.gradient_accumulation_steps

            loss.backward()
            accum_loss += loss.item()
            accum_tokens += n_tokens
            for key, value in batch_health_metrics.items():
                accum_metric_sums[key] = accum_metric_sums.get(key, 0.0) + value
            accum_metric_steps += 1

            if (step + 1) % args.gradient_accumulation_steps == 0:
                grad_norm = compute_grad_norm(encoder.parameters()) # before clipping, so we log the true norm
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1
                current_lr = scheduler.get_last_lr()[0]
                averaged_metrics = {key: value / max(1, accum_metric_steps) for key, value in accum_metric_sums.items()}
                averaged_metrics["train/grad_norm"] = grad_norm

                step_timer.step_end(global_step)
                metrics_cb.on_step_end(
                    step=global_step,
                    loss=accum_loss * args.gradient_accumulation_steps, # undo the accumulation scaling for logging
                    n_tokens=accum_tokens,
                    lr=current_lr,
                    extra_metrics=averaged_metrics,
                )

                accum_loss = 0.0
                accum_tokens = 0
                accum_metric_sums = {}
                accum_metric_steps = 0

                if global_step % args.save_steps == 0:
                    barrier()
                    save_checkpoint(args.output_path, global_step, encoder, optimizer, scheduler, args)
                    barrier()

                if args.max_train_steps is not None and global_step >= args.max_train_steps:
                    logger.info(f"[Rank {rank}] Reached max_train_steps={args.max_train_steps}; ending training loop.")
                    break

        if args.max_train_steps is not None and global_step >= args.max_train_steps:
            break

        if args.export_hf_every_epoch:
            barrier()
            hf_dir = export_hf_bundle(args.output_path, f"epoch_{epoch + 1}", encoder, args)
            if args.export_sentence_transformer:
                export_sentence_transformer_bundle(args.output_path, f"epoch_{epoch + 1}", hf_dir, encoder, args)
            barrier()

    # final save
    barrier()
    save_checkpoint(args.output_path, global_step, encoder, optimizer, scheduler, args)

    if is_main_process() and wandb_run is not None:
        wandb_run.finish()

    cleanup()
    logger.info(f"[Rank {rank}] Training complete.")


if __name__ == "__main__":
    main()
