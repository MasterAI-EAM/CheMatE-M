"""Deterministic overlapping token windows without silent truncation."""

from __future__ import annotations
import torch


def window_token_ids(ids: list[int], max_length: int = 8192, overlap: int = 512) -> list[list[int]]:
    if max_length < 2 or overlap < 0 or overlap >= max_length:
        raise ValueError("require 0 <= overlap < max_length")
    if len(ids) <= max_length: return [ids]
    stride = max_length - overlap; starts = list(range(0, len(ids) - max_length + 1, stride))
    final = len(ids) - max_length
    if starts[-1] != final: starts.append(final)
    return [ids[start:start + max_length] for start in starts]


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Pool in float32 even under BF16 autocast.  Contrastive normalization has
    # a reciprocal-norm backward; feeding it a low-precision accumulated mean
    # makes an otherwise finite, small pooled vector a numerical hazard.
    weights = mask.unsqueeze(-1).to(torch.float32)
    return (hidden.float() * weights).sum(1) / weights.sum(1).clamp_min(1)


def pool_windows(window_embeddings: torch.Tensor, owners: torch.Tensor, num_samples: int) -> torch.Tensor:
    output = window_embeddings.new_zeros((num_samples, window_embeddings.shape[-1]))
    output.index_add_(0, owners, window_embeddings)
    counts = torch.bincount(owners, minlength=num_samples).to(output.dtype).unsqueeze(-1).clamp_min(1)
    return output / counts


class WindowCollator:
    def __init__(self, tokenizer, max_length=8192, overlap=512):
        self.tokenizer, self.max_length, self.overlap = tokenizer, max_length, overlap
        # Generic PreTrainedTokenizerFast.build_inputs_with_special_tokens() is
        # a no-op.  Infer the actual single-sequence template through the fast
        # tokenizer post-processor instead of calling that Python method.
        probe = "textedge special token template probe"
        plain = tokenizer(probe, add_special_tokens=False)["input_ids"]
        processed = tokenizer(probe, add_special_tokens=True)["input_ids"]
        starts = [
            index for index in range(len(processed) - len(plain) + 1)
            if processed[index:index + len(plain)] == plain
        ]
        if len(starts) != 1:
            raise RuntimeError(
                "cannot infer a unique single-sequence tokenizer special-token template"
            )
        start = starts[0]
        self.prefix_ids = list(processed[:start])
        self.suffix_ids = list(processed[start + len(plain):])
        if not self.prefix_ids and not self.suffix_ids:
            raise RuntimeError("window tokenizer template contains no special tokens")
    def _side(self, texts):
        windows, owners = [], []
        for owner, text in enumerate(texts):
            ids = self.tokenizer(
                str(text), add_special_tokens=False, truncation=False
            )["input_ids"]
            special_tokens = len(self.prefix_ids) + len(self.suffix_ids)
            content_length = self.max_length - special_tokens
            if content_length < 1:
                raise ValueError("model window cannot accommodate special tokens")
            overlap = min(self.overlap, content_length - 1)
            for chunk in window_token_ids(ids, content_length, overlap):
                window = self.prefix_ids + chunk + self.suffix_ids
                if len(window) > self.max_length:
                    raise ValueError(
                        f"tokenizer built {len(window)} tokens for a {self.max_length} window"
                    )
                windows.append({"input_ids": window})
                owners.append(owner)
        padded = self.tokenizer.pad(windows, padding=True, return_tensors="pt")
        return padded["input_ids"], padded["attention_mask"], torch.tensor(owners), len(texts)
    def __call__(self, batch):
        left = self._side([r["mat2seq"] for r in batch]); right = self._side([r["description"] for r in batch])
        return {"left_input_ids": left[0], "left_attention_mask": left[1], "left_owners": left[2],
                "right_input_ids": right[0], "right_attention_mask": right[1], "right_owners": right[2],
                "num_samples": left[3], "material_ids": [r["material_id"] for r in batch]}


class TruncatingCollator:
    """One native-context window per sample with explicit tail truncation."""

    def __init__(self, tokenizer, max_length=512):
        if max_length < 2:
            raise ValueError("max_length must accommodate special tokens")
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def _side(self, texts):
        encoded = self.tokenizer(
            [str(text) for text in texts],
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        observed_width = int(encoded["input_ids"].shape[1])
        observed_tokens = int(encoded["attention_mask"].sum(dim=1).max().item())
        if observed_width > self.max_length or observed_tokens > self.max_length:
            raise RuntimeError(
                "truncating tokenizer exceeded native context: "
                f"width={observed_width}, tokens={observed_tokens}, "
                f"limit={self.max_length}"
            )
        owners = torch.arange(len(texts), dtype=torch.long)
        return encoded["input_ids"], encoded["attention_mask"], owners, len(texts)

    def __call__(self, batch):
        left = self._side([row["mat2seq"] for row in batch])
        right = self._side([row["description"] for row in batch])
        return {
            "left_input_ids": left[0],
            "left_attention_mask": left[1],
            "left_owners": left[2],
            "right_input_ids": right[0],
            "right_attention_mask": right[1],
            "right_owners": right[2],
            "num_samples": left[3],
            "material_ids": [row["material_id"] for row in batch],
        }


class EarlierBatchCollator:
    """Compatibility collator used by the pre-windowing TextEdge evaluator.

    The earlier evaluator first rejected every over-context row and then used
    the tokenizer's ordinary batched ``add_special_tokens=True`` path.  Keep
    this separate from ``WindowCollator`` so historical artifacts can be
    reproduced without changing the current default implementation.
    """

    def __init__(self, tokenizer, max_length=8192):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def _side(self, texts):
        encoded = self.tokenizer(
            [str(text) for text in texts],
            add_special_tokens=True,
            truncation=False,
            padding=True,
            return_tensors="pt",
        )
        observed = int(encoded["attention_mask"].sum(dim=1).max().item())
        if observed > self.max_length:
            raise RuntimeError(
                f"earlier compatibility input exceeds context: {observed} > {self.max_length}"
            )
        owners = torch.arange(len(texts), dtype=torch.long)
        return encoded["input_ids"], encoded["attention_mask"], owners, len(texts)

    def __call__(self, batch):
        left = self._side([row["mat2seq"] for row in batch])
        right = self._side([row["description"] for row in batch])
        return {
            "left_input_ids": left[0],
            "left_attention_mask": left[1],
            "left_owners": left[2],
            "right_input_ids": right[0],
            "right_attention_mask": right[1],
            "right_owners": right[2],
            "num_samples": left[3],
            "material_ids": [row["material_id"] for row in batch],
        }
