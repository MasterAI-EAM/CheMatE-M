# Find a safe max_padded_tokens budget for a model under the smart-batching MLM setup
# (DDP, FlashAttention2, bf16): binary-search over budgets running real fwd+bwd passes on
# worst-case batch shapes, then print a recommended value with a safety margin applied.
# Run on a single GPU before DDP, e.g.:
#   python find_max_tokens.py --model_path answerdotai/ModernBERT-large --gpu 0 \
#       --min_padded_tokens 8000 --max_padded_tokens 80000 --step 4000 --max_seq_len 8192

import argparse
import gc
import math
import time
import traceback

import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM


# helpers
def gb(n_bytes: int):
    return n_bytes / (1024 ** 3)


def reset_memory(device):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def get_memory_stats(device):
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    peak = torch.cuda.max_memory_allocated(device)
    total = torch.cuda.get_device_properties(device).total_memory
    return {
        "allocated_gb": gb(allocated),
        "reserved_gb": gb(reserved),
        "peak_gb": gb(peak),
        "total_gb": gb(total),
        "free_gb": gb(total - allocated),
    }


def make_fake_batch(n_samples: int, seq_len: int, vocab_size: int,
                    mlm_probability: float, device: torch.device):
    """
    Build a minimal MLM batch (input_ids, attention_mask, labels)
    with exactly n_samples sequences each of length seq_len.
    """
    input_ids = torch.randint(1, vocab_size, (n_samples, seq_len), device=device)
    attention_mask = torch.ones_like(input_ids)

    # mask ~15% of tokens for MLM
    labels = input_ids.clone()
    mask = torch.rand_like(input_ids.float()) < mlm_probability
    input_ids[mask] = 103 # [MASK] token id (standard for BERT-style)
    labels[~mask] = -100

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def try_forward_backward(model, batch, device):
    """
    Run one forward+backward pass. Returns (success, memory_stats).
    """
    try:
        reset_memory(device)
        model.zero_grad(set_to_none=True)

        out = model(**batch)
        loss = out.loss
        loss.backward()

        stats = get_memory_stats(device)
        model.zero_grad(set_to_none=True)
        reset_memory(device)
        return True, stats

    except torch.OutOfMemoryError:
        model.zero_grad(set_to_none=True)
        reset_memory(device)
        return False, {}
    except Exception as e:
        print(f" [ERROR] Unexpected exception: {e}", flush=True)
        traceback.print_exc()
        model.zero_grad(set_to_none=True)
        reset_memory(device)
        return False, {}


def shapes_for_budget(padded_tokens: int, max_seq_len: int):
    """
    Return a list of (n_samples, seq_len) shapes that together represent
    the worst-case memory scenarios for a given padded token budget.

    Tested scenarios:
      1. Single very-long sequence -> (1, min(padded_tokens, max_seq_len))
      2. Few medium sequences -> halved seq_len, doubled samples
      3. Many short sequences -> further down the curve
      4. Square-ish batch -> sqrt(padded_tokens) samples x seq_len
    """
    shapes = []

    # 1. longest possible single sequence
    seq = min(padded_tokens, max_seq_len)
    n = max(1, padded_tokens // seq)
    shapes.append((n, seq))

    # 2. half max_seq_len
    seq = min(padded_tokens, max_seq_len // 2)
    if seq > 0:
        n = max(1, padded_tokens // seq)
        shapes.append((n, seq))

    # 3. quarter max_seq_len
    seq = min(padded_tokens, max_seq_len // 4)
    if seq > 0:
        n = max(1, padded_tokens // seq)
        shapes.append((n, seq))

    # 4. "square" batch -- sqrt(budget) samples each of sqrt(budget) tokens
    sq = max(1, int(math.sqrt(padded_tokens)))
    n = max(1, padded_tokens // sq)
    shapes.append((n, sq))

    # deduplicate while preserving order
    seen = set()
    unique = []
    for s in shapes:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    return unique


# main
def main():
    parser = argparse.ArgumentParser(
        description="Find safe max_padded_tokens for a given model + GPU.")
    parser.add_argument("--model_path", type=str,
                        default="answerdotai/ModernBERT-base",
                        help="HuggingFace model id or local path")
    parser.add_argument("--trust_remote_code", action="store_true", default=False)
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU index to use (single-GPU test)")
    parser.add_argument("--min_padded_tokens", type=int, default=8_000,
                        help="Starting point of the sweep")
    parser.add_argument("--max_padded_tokens", type=int, default=120_000,
                        help="Upper bound to test (stop here even if no OOM)")
    parser.add_argument("--step", type=int, default=4_000,
                        help="Increment between budget levels")
    parser.add_argument("--max_seq_len", type=int, default=8192,
                        help="Maximum single sequence length (model's context window)")
    parser.add_argument("--mlm_probability", type=float, default=0.15)
    parser.add_argument("--safety_margin_gb", type=float, default=4.0,
                        help="GB to leave free as a safety buffer when recommending")
    parser.add_argument("--stop_on_first_oom", action="store_true", default=False,
                        help="Stop sweep at first OOM instead of continuing to find the boundary")
    parser.add_argument("--overhead_gb", type=float, default=8.0,
                        help="GB to reserve for DDP gradient buckets, NCCL buffers and OS/driver "
                             "overhead not present in the isolated benchmark. "
                             "Calibrated at ~8 GiB for 4-GPU DDP on GH200 from observed OOM data. "
                             "Reduce to 0 to see raw benchmark numbers.")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    print(f"\n{'='*70}")
    print(f" Max-tokens finder")
    print(f"{'='*70}")
    print(f" Model: {args.model_path}")
    print(f" GPU: cuda:{args.gpu} ({torch.cuda.get_device_name(device)})")
    props = torch.cuda.get_device_properties(device)
    total_gb = gb(props.total_memory)
    print(f" GPU memory: {total_gb:.1f} GiB total")
    print(f" Sweep range: {args.min_padded_tokens:,} -> {args.max_padded_tokens:,} (step={args.step:,})")
    print(f" Max seq len: {args.max_seq_len:,}")
    print(f" Safety margin: {args.safety_margin_gb:.1f} GiB")
    print(f" DDP overhead: {args.overhead_gb:.1f} GiB (DDP buckets + NCCL + system, not present in benchmark)")
    print(f"{'='*70}\n")

    # load model
    print("Loading tokenizer & model ...", flush=True)
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=args.trust_remote_code)
    vocab_size = tokenizer.vocab_size

    # Use flash_attention_2 if available, fall back to sdpa
    try:
        import flash_attn # noqa: F401
        attn_impl = "flash_attention_2"
    except ImportError:
        attn_impl = "sdpa"
        print(" WARNING: flash_attn not installed, falling back to sdpa. "
              "Memory measurements will be slightly higher than real training.",
              flush=True)

    model = AutoModelForMaskedLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        trust_remote_code=args.trust_remote_code,
    )
    model = model.to(device)
    model.train()

    n_params = sum(p.numel() for p in model.parameters())
    print(f" Loaded in {time.perf_counter()-t0:.1f}s | "
          f"params: {n_params/1e6:.0f}M | "
          f"vocab_size: {vocab_size}", flush=True)

    # measure static memory (model + optimizer)
    # Use fp32 optimizer states to match HF Trainer's default adamw_torch:
    # it keeps fp32 first+second moments even when the model is bf16.
    # This adds: n_params * 4B * 2 extra vs a naive bf16 AdamW.
    reset_memory(device)
    fp32_params = [p.detach().float().requires_grad_(True) for p in model.parameters()]
    optimizer = torch.optim.AdamW(fp32_params, lr=1e-5)

    # Warm-up pass to trigger any lazy allocation (fp32 grads flow back through bf16 model)
    try:
        warm_batch = make_fake_batch(1, 64, vocab_size, args.mlm_probability, device)
        out = model(**warm_batch)
        out.loss.backward()
        # Copy bf16 grads -> fp32 param grads so the optimizer step allocates its buffers
        for p_bf16, p_fp32 in zip(model.parameters(), fp32_params):
            if p_bf16.grad is not None:
                p_fp32.grad = p_bf16.grad.float()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
    except Exception:
        pass

    reset_memory(device)
    static_mem_gb = gb(torch.cuda.memory_allocated(device))
    effective_total_gb = total_gb - args.overhead_gb
    print(f"\n Static GPU memory (model + fp32 optimizer): {static_mem_gb:.2f} GiB")
    print(f" DDP/NCCL/system overhead (reserved): {args.overhead_gb:.2f} GiB")
    print(f" Effective memory ceiling: {effective_total_gb:.2f} GiB")
    print(f" Available for activations: {effective_total_gb - static_mem_gb:.2f} GiB\n")

    # sweep
    budgets = list(range(args.min_padded_tokens,
                             args.max_padded_tokens + 1,
                             args.step))
    results = [] # (budget, success, peak_gb)
    recommended = None

    print(f"{'Budget':>12} {'Shape (n x L)':>16} {'Peak (GiB)':>12} {'Eff.Free':>10} Status")
    print("-" * 72)

    for budget in budgets:
        shapes = shapes_for_budget(budget, args.max_seq_len)
        budget_oom = False
        budget_peak = 0.0

        for (n_samples, seq_len) in shapes:
            batch = make_fake_batch(n_samples, seq_len, vocab_size,
                                      args.mlm_probability, device)
            success, stats = try_forward_backward(model, batch, device)

            shape_str = f"{n_samples}x{seq_len}"

            if not success:
                print(f"{budget:>12,} {shape_str:>16} {'':>12} {'':>10} OOM", flush=True)
                budget_oom = True
                if args.stop_on_first_oom:
                    break
            else:
                peak = stats["peak_gb"]
                # effective free = ceiling minus peak (accounts for DDP/NCCL overhead)
                eff_free = effective_total_gb - peak
                budget_peak = max(budget_peak, peak)
                oom_risk = " << RISKY" if eff_free < 2.0 else ""
                print(f"{budget:>12,} {shape_str:>16} {peak:>11.2f} {eff_free:>9.2f} OK{oom_risk}", flush=True)

        if budget_oom:
            results.append((budget, False, budget_peak))
            if args.stop_on_first_oom:
                print(f"\n Stopped at first OOM (budget={budget:,})")
                break
        else:
            results.append((budget, True, budget_peak))

    # report
    print(f"\n{'='*70}")
    print(f" RESULTS SUMMARY")
    print(f"{'='*70}")

    ok_results = [(b, p) for b, ok, p in results if ok]
    oom_results = [(b, p) for b, ok, p in results if not ok]

    if ok_results:
        max_ok_budget, max_ok_peak = ok_results[-1]
        headroom = effective_total_gb - max_ok_peak
        print(f"\n Last successful budget : {max_ok_budget:>10,} padded tokens")
        print(f" Peak memory at that pt : {max_ok_peak:>10.2f} GiB (benchmark, single GPU)")
        print(f" Effective ceiling : {effective_total_gb:>10.2f} GiB (total - {args.overhead_gb:.1f} GiB DDP overhead)")
        print(f" Eff. headroom : {headroom:>10.2f} GiB")
    else:
        print(" No successful budget found -- even the minimum budget OOM'd.")

    if oom_results:
        first_oom_budget = oom_results[0][0]
        print(f"\n First OOM budget : {first_oom_budget:>10,} padded tokens")

    # recommended value
    print(f"\n{'-'*70}")
    if ok_results:
        for budget, peak in reversed(ok_results):
            if (effective_total_gb - peak) >= args.safety_margin_gb:
                recommended = budget
                break

        if recommended is not None:
            rec_peak = dict(ok_results)[recommended]
            print(f"\n RECOMMENDED --max_padded_tokens = {recommended:,}")
            print(f" (benchmark peak {rec_peak:.2f} GiB, "
                  f"{effective_total_gb - rec_peak:.2f} GiB eff. headroom >= {args.safety_margin_gb:.1f} GiB margin)")
            print(f" Accounting for {args.overhead_gb:.1f} GiB DDP/NCCL/system overhead.")
        else:
            print(f"\n WARNING: Could not find a budget with >{args.safety_margin_gb:.1f} GiB eff. margin.")
            print(f" Smallest tested budget already uses too much memory (with overhead accounted).")

        print(f"\n Quick reference (effective ceiling = {effective_total_gb:.1f} GiB):")
        print(f" {'Margin (GiB)':>14} {'Recommended max_padded_tokens':>30}")
        print(f" {'-'*48}")
        for margin in [2.0, 4.0, 6.0, 8.0, 10.0]:
            rec = None
            for budget, peak in reversed(ok_results):
                if (effective_total_gb - peak) >= margin:
                    rec = budget
                    break
            if rec:
                print(f" {margin:>14.1f} {rec:>30,}")
            else:
                print(f" {margin:>14.1f} {'< min tested':>30}")
    else:
        print("\n WARNING: All tested budgets caused OOM. Lower --min_padded_tokens.")

    print(f"\n{'='*70}")
    print(f"\n To use in your SLURM script:")
    if recommended:
        print(f" export MAX_PADDED_TOKENS={recommended}")
    print()


if __name__ == "__main__":
    main()
