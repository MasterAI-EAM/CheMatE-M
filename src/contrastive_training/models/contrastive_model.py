# Contrastive wrapper around any AutoModel-compatible HF encoder (ModernBERT, nomic, gte, e5, ...).
import logging
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)

# models that need trust_remote_code=True
TRUST_REMOTE_CODE_MODELS = [
    "nomic-ai/",
    "Alibaba-NLP/gte",
]

# models that do NOT support flash attention
NO_FLASH_ATTENTION_MODELS = [
    "intfloat/",
    "bert-base",
    "bert-large",
]

# models with internal float32 ops that break when loaded in bfloat16 -> load them in float32,
# autocast during training still does the bfloat16 compute
FLOAT32_ONLY_MODELS = [
    "Alibaba-NLP/gte",
]


def _requires_trust_remote_code(model_name: str):
    return any(m in model_name for m in TRUST_REMOTE_CODE_MODELS)


def _supports_flash_attention(model_name: str):
    return not any(m in model_name for m in NO_FLASH_ATTENTION_MODELS)


def _requires_float32(model_name: str):
    return any(m in model_name for m in FLOAT32_ONLY_MODELS)


class MeanPooling(nn.Module):
    def forward(self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor):
        mask = attention_mask.unsqueeze(-1).to(dtype=token_embeddings.dtype)
        summed = (token_embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9) # avoid div by zero on all-pad rows
        return summed / counts


class CLSPooling(nn.Module):
    def forward(self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor):
        return token_embeddings[:, 0, :] # first token


class ProjectionHead(nn.Module):
    # simple MLP head, can be made deeper if needed
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = hidden_dim or in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


class ContrastiveEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "answerdotai/ModernBERT-base",
        tokenizer_name: Optional[str] = None,
        pooling: str = "cls",
        projection_dim: Optional[int] = None,
        max_seq_length: int = 512,
        dtype: torch.dtype = torch.bfloat16,
        ):
        super().__init__()
        self.model_name = model_name
        self.tokenizer_name = tokenizer_name or model_name
        self.max_seq_length = max_seq_length

        trust_remote = _requires_trust_remote_code(model_name)
        use_flash = _supports_flash_attention(model_name)
        load_dtype = torch.float32 if _requires_float32(model_name) else dtype

        logger.info(f"[ContrastiveEncoder] loading {model_name} | trust_remote={trust_remote} | flash={use_flash} | dtype={load_dtype}")

        tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name, trust_remote_code=trust_remote)

        backbone = None
        if use_flash: # try flash first, fall back to eager if the build doesn't support it
            try:
                backbone = AutoModel.from_pretrained(
                    model_name,
                    attn_implementation="flash_attention_2",
                    torch_dtype=load_dtype,
                    trust_remote_code=trust_remote,
                )
                logger.info("[ContrastiveEncoder] using flash_attention_2")
            except Exception as e:
                logger.warning(f"[ContrastiveEncoder] flash_attention_2 failed: {e}, falling back to eager")
                backbone = None

        if backbone is None:
            backbone = AutoModel.from_pretrained(model_name, torch_dtype=load_dtype, trust_remote_code=trust_remote)
            logger.info("[ContrastiveEncoder] using eager attention")

        self.backbone = backbone
        self.tokenizer = tokenizer
        hidden_size = backbone.config.hidden_size
        backbone_dtype = next(backbone.parameters()).dtype # whatever dtype the backbone actually ended up in

        self.pooler = MeanPooling() if pooling == "mean" else CLSPooling()

        if projection_dim is not None:
            self.projection = ProjectionHead(hidden_size, projection_dim).to(dtype=backbone_dtype)
            self.embed_dim = projection_dim
        else:
            self.projection = None
            self.embed_dim = hidden_size

        logger.info(f"[ContrastiveEncoder] ready | model={model_name} | tokenizer={self.tokenizer_name} | pooling={pooling} | embed_dim={self.embed_dim}")

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.pooler(outputs.last_hidden_state, attention_mask)
        if self.projection is not None:
            proj_dtype = next(self.projection.parameters()).dtype
            pooled = self.projection(pooled.to(proj_dtype))
        return F.normalize(pooled, dim=-1) # L2 norm so dot product == cosine similarity

    def forward(
        self,
        anchor_input_ids: torch.Tensor,
        anchor_attention_mask: torch.Tensor,
        positive_input_ids: torch.Tensor,
        positive_attention_mask: torch.Tensor,
        negative_input_ids: Optional[torch.Tensor] = None,
        negative_attention_mask: Optional[torch.Tensor] = None,
        ):
        anchor_emb = self.encode(anchor_input_ids, anchor_attention_mask)
        positive_emb = self.encode(positive_input_ids, positive_attention_mask)
        outputs = {"anchor": anchor_emb, "positive": positive_emb}
        if negative_input_ids is not None and negative_attention_mask is not None: # optional explicit negatives
            outputs["negative"] = self.encode(negative_input_ids, negative_attention_mask)
        return outputs
