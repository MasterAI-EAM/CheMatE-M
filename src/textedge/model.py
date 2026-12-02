from __future__ import annotations
from contextlib import nullcontext
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel
from .long_sequence import masked_mean, pool_windows


def freeze_unused_pooler(backbone: nn.Module) -> list[str]:
    """Freeze a native pooler when retrieval pools ``last_hidden_state`` itself.

    BERT-family models such as E5 expose a trainable ``pooler`` even though
    this pipeline deliberately uses attention-masked mean or raw CLS pooling
    over ``last_hidden_state``.  Leaving that unused module trainable violates
    DDP's all-parameters-used invariant on the second iteration.
    """
    # AutoModel exposes ``pooler`` directly, while AutoAdapterModel wraps the
    # same BERT pooler below e.g. ``bert.pooler``. Both are unused because this
    # retrieval code reads last_hidden_state and pools it itself.
    frozen = []
    for name, parameter in backbone.named_parameters():
        if (name.startswith("pooler.") or ".pooler." in name) and parameter.requires_grad:
            parameter.requires_grad_(False)
            frozen.append(name)
    return frozen


def pool_last_hidden(hidden, attention_mask, pooling):
    if pooling == "masked_mean":
        return masked_mean(hidden, attention_mask)
    if pooling == "cls":
        return hidden[:, 0].float()
    raise ValueError(f"unsupported pooling: {pooling}")


class SharedTextEdgeEncoder(nn.Module):
    """One shared ModernBERT and one shared Linear(d_B, 256) projection."""
    def __init__(self, model_path, projection_dim=256, attn_implementation="sdpa",
                 projection_bias=True, pooling="masked_mean",
                 trust_remote_code=False, adapter_path=None):
        super().__init__()
        kwargs = {"trust_remote_code": trust_remote_code}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        if adapter_path:
            from adapters import AutoAdapterModel
            self.backbone = AutoAdapterModel.from_pretrained(model_path, **kwargs)
            adapter_name = self.backbone.load_adapter(adapter_path, set_active=True)
            self.backbone.set_active_adapters(adapter_name)
            self.loaded_adapter_name = adapter_name
        else:
            try:
                self.backbone = AutoModel.from_pretrained(model_path, **kwargs)
            except TypeError:
                kwargs.pop("attn_implementation", None)
                self.backbone = AutoModel.from_pretrained(model_path, **kwargs)
            self.loaded_adapter_name = None
        self.projection = nn.Linear(
            self.backbone.config.hidden_size, projection_dim, bias=projection_bias
        )
        self.frozen_unused_backbone_parameters = freeze_unused_pooler(self.backbone)
        self.backbone_frozen = False
        self.pooling = pooling

    def freeze_backbone(self):
        """Freeze the encoder and keep it in eval mode for a linear CL probe."""
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.backbone_frozen = True
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_frozen:
            self.backbone.eval()
        return self

    def encode_windows(self, input_ids, attention_mask, owners, num_samples):
        context = torch.no_grad() if self.backbone_frozen else nullcontext()
        with context:
            hidden = self.backbone(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
        windows = pool_last_hidden(hidden, attention_mask, self.pooling)
        return F.normalize(
            self.projection(pool_windows(windows, owners, num_samples)).float(),
            dim=-1,
        )
    def forward(self, batch):
        left = self.encode_windows(batch["left_input_ids"], batch["left_attention_mask"], batch["left_owners"], batch["num_samples"])
        right = self.encode_windows(batch["right_input_ids"], batch["right_attention_mask"], batch["right_owners"], batch["num_samples"])
        if "negative_input_ids" in batch:
            negative = self.encode_windows(
                batch["negative_input_ids"], batch["negative_attention_mask"],
                batch["negative_window_owners"], batch["negative_num_samples"],
            )
            return left, right, negative
        return left, right
    def parameter_groups(self, backbone_lr=2e-6, projection_lr=1e-4,
                         weight_decay=.01):
        groups = []
        if not self.backbone_frozen:
            groups.append({"params": self.backbone.parameters(), "lr": backbone_lr,
                           "weight_decay": weight_decay})
        groups.append({"params": self.projection.parameters(), "lr": projection_lr,
                       "weight_decay": weight_decay})
        return groups

    def enable_gradient_checkpointing(self):
        # The shared encoder is invoked once per modality in the same DDP
        # forward. Reentrant checkpointing fires duplicate ready hooks for the
        # shared parameters; the non-reentrant implementation supports this
        # graph and is the recommended PyTorch path.
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )


class BackboneMeanEncoder(nn.Module):
    """Projection-free frozen-backbone encoder with selectable pooling."""

    def __init__(self, model_path, attn_implementation="sdpa", pooling="masked_mean",
                 trust_remote_code=False, adapter_path=None):
        super().__init__()
        kwargs = {"trust_remote_code": trust_remote_code}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        if adapter_path:
            from adapters import AutoAdapterModel
            self.backbone = AutoAdapterModel.from_pretrained(model_path, **kwargs)
            adapter_name = self.backbone.load_adapter(adapter_path, set_active=True)
            self.backbone.set_active_adapters(adapter_name)
            self.loaded_adapter_name = adapter_name
        else:
            try:
                self.backbone = AutoModel.from_pretrained(model_path, **kwargs)
            except TypeError:
                kwargs.pop("attn_implementation", None)
                self.backbone = AutoModel.from_pretrained(model_path, **kwargs)
            self.loaded_adapter_name = None
        self.frozen_unused_backbone_parameters = freeze_unused_pooler(self.backbone)
        self.pooling = pooling

    def encode_windows(self, input_ids, attention_mask, owners, num_samples):
        hidden = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        windows = pool_last_hidden(hidden, attention_mask, self.pooling)
        samples = pool_windows(windows, owners, num_samples)
        return F.normalize(samples.float(), dim=-1)

    def forward(self, batch):
        left = self.encode_windows(
            batch["left_input_ids"], batch["left_attention_mask"],
            batch["left_owners"], batch["num_samples"]
        )
        right = self.encode_windows(
            batch["right_input_ids"], batch["right_attention_mask"],
            batch["right_owners"], batch["num_samples"]
        )
        if "negative_input_ids" in batch:
            negative = self.encode_windows(
                batch["negative_input_ids"], batch["negative_attention_mask"],
                batch["negative_window_owners"], batch["negative_num_samples"],
            )
            return left, right, negative
        return left, right

    def parameter_groups(self, backbone_lr=2e-6, weight_decay=.01):
        return [{"params": self.backbone.parameters(), "lr": backbone_lr,
                 "weight_decay": weight_decay}]

    def enable_gradient_checkpointing(self):
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
