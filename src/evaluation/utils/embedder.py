import os

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer, AutoModel
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

MODEL_OVERRIDES = {
    "nomic-ai/modernbert-embed-base": {"prefix": "search_document: "},
    "nomic-ai/nomic-embed-text-v1": {"prefix": "search_document: ", "trust_remote_code": True},
    "nomic-ai/nomic-embed-text-v1.5": {"prefix": "search_document: ", "trust_remote_code": True},
    "nomic-ai/nomic-bert-2048": {"trust_remote_code": True},
    "DeepChem/MoLFormer-c3-1.1B": {"trust_remote_code": True, "pooling": "cls"},
    "intfloat/e5-large-v2": {"prefix": "passage: "},
    "Qwen/Qwen3-Embedding-0.6B": {"trust_remote_code": True},
    "Alibaba-NLP/gte-base-en-v1.5": {"trust_remote_code": True, "pooling": "cls"},
    "Alibaba-NLP/gte-en-mlm-base": {"trust_remote_code": True},
    "BASF-AI/ChEmbed-vanilla": {"trust_remote_code": True},
    "BASF-AI/ChEmbed-full": {"trust_remote_code": True},
    "BASF-AI/ChEmbed-plug": {"trust_remote_code": True},
    "BASF-AI/ChEmbed-prog": {"trust_remote_code": True},
}

MODEL_PATH_ENV_OVERRIDES = {
    "BASF-AI/ChEmbed-vanilla": "CHEMBED_VANILLA_PATH",
    "BASF-AI/ChEmbed-full": "CHEMBED_FULL_PATH",
    "BASF-AI/ChEmbed-plug": "CHEMBED_PLUG_PATH",
    "BASF-AI/ChEmbed-prog": "CHEMBED_PROG_PATH",
}

def _infer_pooling(model_path):
    """
    Read the model config and pick a pooling strategy:
      - decoder / causal LM last token
      - masked LM cls
      - anything else mean
    """
    try:
        trust = model_path in MODEL_OVERRIDES and MODEL_OVERRIDES[model_path].get("trust_remote_code", False)
        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=trust)
        archs = " ".join(cfg.architectures or [])
        if any(s in archs for s in ("CausalLM", "ForCausal", "ForGeneration")):
            return "last_token"
        if "MaskedLM" in archs:
            return "cls"
        return "mean"
    except Exception:
        return "mean"


def resolve_model_path(model_path):
    """Allow gated models to be replaced by local paths or alternative repo IDs.

    Example:
        export CHEMBED_VANILLA_PATH=/path/to/local/ChEmbed-vanilla
    """
    env_var = MODEL_PATH_ENV_OVERRIDES.get(model_path)
    if not env_var:
        return model_path

    override = os.environ.get(env_var, "").strip()
    if not override:
        return model_path

    return override


class EmbeddingExtractor:
    """HuggingFace transformer-based embedding extractor. Works on any text input."""
    smiles_only = False

    def __init__(self, model_path, device="cuda"):
        self.device = device
        original_model_path = model_path
        model_path = resolve_model_path(model_path)
        overrides = MODEL_OVERRIDES.get(original_model_path, MODEL_OVERRIDES.get(model_path, {}))
        trust = overrides.get("trust_remote_code", False)

        self.pooling = overrides.get("pooling") or _infer_pooling(model_path)
        self.prefix = overrides.get("prefix", "")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust)
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=trust).to(device)
        self.model.eval()

        print(f" [{model_path.split('/')[-1]}] pooling={self.pooling}"
              + (f" prefix='{self.prefix}'" if self.prefix else ""))

    def _pool(self, out, mask):
        if self.pooling == "cls":
            return out.last_hidden_state[:, 0, :]
        if self.pooling == "last_token":
            idx = mask.sum(1) - 1
            return out.last_hidden_state[torch.arange(len(idx), device=self.device), idx]
        h = out.last_hidden_state
        m = mask.unsqueeze(-1).expand(h.size()).float()
        return torch.sum(h * m, 1) / torch.clamp(m.sum(1), min=1e-9)

    @torch.no_grad()
    def embed(self, texts, batch_size=32, max_length=512):
        if self.prefix:
            texts = [self.prefix + t for t in texts]
        all_embs = []
        for i in tqdm(range(0, len(texts), batch_size), leave=False):
            inputs = self.tokenizer(
                texts[i:i+batch_size], padding=True, truncation=True,
                max_length=max_length, return_tensors="pt"
            ).to(self.device)
            all_embs.append(self._pool(self.model(**inputs), inputs["attention_mask"]).cpu().numpy())
        return np.vstack(all_embs)


class MorganExtractor:
    """RDKit Morgan (circular) fingerprints. SMILES input only."""
    smiles_only = True

    def __init__(self, radius=2, nbits=2048, **kwargs):
        self.radius = radius
        self.nbits = nbits
        print(f" [Morgan] radius={radius} nbits={nbits}")

    def embed(self, smiles_list, **kwargs):

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=self.radius, fpSize=self.nbits)
        fps = []
        for smi in tqdm(smiles_list, leave=False):
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                fps.append(np.zeros(self.nbits, dtype=np.float32))
            else:
                fps.append(np.array(gen.GetFingerprint(mol), dtype=np.float32))
        return np.vstack(fps)


def is_smiles_only(model_path: str):
    """Return True only for models we intentionally exclude from NLP/text benchmarks."""
    return model_path.startswith("morgan")


def make_extractor(model_path: str, device: str = "cuda"):
    """Instantiate the right extractor for a given model_path/identifier.

    Special identifiers (set as the value in config.yaml):
        morgan MorganExtractor(radius=2, nbits=2048)
        morgan_r<R>_<N> MorganExtractor(radius=R, nbits=N) e.g. morgan_r2_1024
    Any other string is treated as a HuggingFace model path.
    """
    if model_path.startswith("morgan"):
        parts = model_path.split("_")
        radius = int(parts[1][1:]) if len(parts) > 1 and parts[1].startswith("r") else 2
        nbits = int(parts[2]) if len(parts) > 2 else 2048
        return MorganExtractor(radius=radius, nbits=nbits)

    return EmbeddingExtractor(model_path, device=device)
