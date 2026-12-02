# CheMatE-M

**Learning Shared Crystal-Language Representations through Progressive Alignment**

CheMatE-M is a single ModernBERT text encoder that embeds both periodic crystal
structures (serialized with [Mat2Seq](https://github.com/YKQ98/Mat2Seq)) and
natural-language materials descriptions. It extends the CheMatE encoder for
molecules and language to inorganic crystals. Two checkpoints come out of one
training lineage:

- **CheMatE-M-base**: for materials property prediction (MLM + Orb-v3 alignment).
- **CheMatE-M-contrastive**: for structure–language retrieval (MLM + Orb-v3 alignment + text alignment).

No graph encoder, adapter or projection head is needed at inference: both are
plain ModernBERT encoders used with padding-masked mean pooling.

![CheMatE-M training pipeline](docs/figures/pipeline.png)

## Method

All three stages train the same ModernBERT-base backbone in sequence. Each
auxiliary component (MLM head, Orb-v3 teacher, alignment projection) is
discarded after its stage.

| Stage | Objective | Data | Output |
|---|---|---|---|
| 1. Materials MLM | Mask-only MLM (15%); Mat2Seq numbers, site counts and space groups masked as whole spans | BASF peS2o materials prose (231.6M tokens) + CrystaLLM structures as Mat2Seq (40.9M tokens), 85:15 | θ₁ (Base + MLM) |
| 2. Orb-v3 alignment | Symmetric InfoNCE (τ = 0.2) between projected Mat2Seq embeddings and mean-pooled atom features from a frozen `orb_v3_conservative_inf_omat` (stop-gradient; no energies, forces or labels) | 321,162 CrystaLLM structures | θ₂ = **CheMatE-M-base** |
| 3. Text alignment | Projection-free symmetric InfoNCE (τ = 0.07); structure and description share one encoder | TextEdge (124,780 train pairs) | θ₃ = **CheMatE-M-contrastive** |

Training details from the paper:

- **MLM**: 1 epoch, lr 1e-5, sequences up to 8,192 tokens, about 131k tokens per optimizer step, 4× GH200. The final step-2,158 checkpoint is used downstream.
- **Orb-v3 alignment**: 3 epochs. Learning rates 1e-6 for the backbone and 1e-4 for the temporary 768→256 projection, layer-wise lr decay 0.9, 10% warmup with cosine schedule, global batches of up to 256 pairs.
- **Text alignment**: 3 epochs, lr 2e-6, weight decay 0.01, at most 16 pairs and 8,192 tokens per GPU. Checkpoints are selected by validation MRR@10.

## Results

Evaluation uses frozen encoders:

- **Matbench v0.1 linear probes**: 7 regression tasks plus `is_metal`. Inputs are truncated to 512 tokens and scored as out-of-fold R² over 10 probe seeds.
- **Bidirectional MRR@10 on six retrieval tasks**: MatBind, CLaC-MP, CLaC-JARVIS, and the MatText SLICES, CIF-P1 and local-environment tasks.

| Checkpoint | Mean retrieval MRR@10 | Retrieval rank (of 19) | Mean Matbench R² | Matbench rank (of 15) |
|---|---|---|---|---|
| ModernBERT-base | 0.003 | 16.17 | 0.313 | 13.14 |
| Base + MLM | 0.003 | 16.00 | 0.311 | 13.71 |
| **CheMatE-M-base** | 0.052 | 11.17 | **0.494** | **1.86** |
| **CheMatE-M-contrastive** | **0.792** | **1.00** | 0.492 | 3.86 |

What each stage contributes:

- Orb-v3 alignment brings the largest gain in property prediction.
- Text alignment builds the shared crystal–language space.
- MLM has no effect on its own, but it strengthens the text alignment that follows (stage ablations: 0.711 → 0.792 MRR@10).

CheMatE-M-contrastive ranks first on all six retrieval tasks and is significantly better than every other encoder on each one (Holm-adjusted p ≤ 1.8 × 10⁻⁴).

![Comparison with external encoders](docs/figures/baselines.png)

## Repository structure

| Path | Contents |
|---|---|
| `src/encoder_training/data_preparation/` | Stage 1 corpus: peS2o prose cleaning (`prepare_materials_mlm.py`), Mat2Seq MLM corpus with Matbench decontamination (`prepare_official_mat2seq_mlm.py`, `build_mat2seq_matbench_exclusions.py`), corpus statistics |
| `src/encoder_training/training/` | Stage 1 MLM trainer (`train_master.py`), token-balanced sampling, Mat2Seq span masking (`mat2seq_masking.py`) |
| `src/mat2seq_integration/` | Adapter around a pinned upstream Mat2Seq checkout (commit `207079f`) |
| `src/orb_clip_alignment/` | Stage 2: Orb-v3 teacher caching, cache validation, alignment training, checkpoint selection |
| `src/textedge/` | Stage 3: TextEdge → Mat2Seq dataset, projection-free contrastive training, zero-shot evaluation, embedding caches |
| `src/material_retrieval/` | CLaC-MP/JARVIS and MatText retrieval task construction; head-free (cosine) evaluation |
| `src/matbind_transfer/` | MatBind source audit and retrieval records |
| `src/evaluation/eval_runner/` | Matbench frozen linear-probe runner |
| `src/evaluation/significance/`, `src/evaluation/post_processing/` | Paired randomization tests with Holm correction; seeded Tukey HSD; Friedman/Nemenyi mean ranks and critical-difference plots |
| `src/evaluation/stage_*.py` | Stage external baseline encoders at pinned Hub revisions |
| `src/evaluation/configs/` | Matbench model matrix and retrieval task/model registries used for the reported results |
| `tests/` | Unit and protocol tests for the pipelines above |
| `src/gnn_distill/scripts/build_distillation_dataset.py` | Structure helpers imported by the Matbench runner |
| `training/`, `modernbert_training/`, `experiments/`, `performance_assessment/`, `src/chembedder/` | Earlier CheMatE (molecule/SMILES) scripts, not part of the CheMatE-M pipeline |

## Installation

Python ≥ 3.10 with PyTorch and CUDA. The pinned versions used for the paper are
in `requirements-pawsey.txt` (training) and `requirements-pawsey-matbench.txt`
(Matbench evaluation; install `matbench==0.6` separately with `--no-deps`).
Stage 2 additionally needs `orb-models==0.7.0`. Mat2Seq is used from an
unmodified checkout of the upstream repository.

```bash
pip install -r requirements-pawsey-matbench.txt
git clone https://github.com/YKQ98/Mat2Seq.git && git -C Mat2Seq checkout 207079f16742ea8a53847d9c80e8e533e8dde889
export PYTHONPATH=$PWD/src
```

Datasets, model weights, checkpoints, caches and logs are not stored in this
repository. Config files under `src/evaluation/configs/` contain the original
cluster paths and must be pointed at local copies.

## Reproducing the pipeline

Every script has more options than shown here; run it with `--help` to list them.

**Stage 1: materials MLM**

```bash
python src/encoder_training/data_preparation/prepare_materials_mlm.py \
    --dataset BASF-AI/dolma-pes2o-chemistry --output-dir data/pes2o_materials --save-to-disk
python src/encoder_training/data_preparation/prepare_official_mat2seq_mlm.py \
    --official-repo Mat2Seq --released-cifs <crystallm_cifs> --excluded-ids <matbench_exclusions> \
    --split train --modernbert-tokenizer answerdotai/ModernBERT-base \
    --clean-dataset data/pes2o_materials --mat2seq-token-fraction 0.15 --output-dir data/mlm_mixed
# run prepare_official_mat2seq_mlm.py again with --split val to build data/mlm_mixed/val
torchrun --nproc_per_node 4 src/encoder_training/training/train_master.py \
    --data_dirs data/mlm_mixed/train --mat2seq_val_data_dir data/mlm_mixed/val \
    --mask_strategy mat2seq_mask_only --learning_rate 1e-5 \
    --num_epochs 1 --output_path outputs/mlm
```

**Stage 2: Orb-v3 alignment**

```bash
python src/orb_clip_alignment/cache_teacher.py --pairs data/mlm_mixed/train --released-cifs <crystallm_cifs> \
    --output-dir cache/orb --shard-index 0 --expected-orb-models-version 0.7.0 ...   # one run per shard
python src/orb_clip_alignment/validate_cache.py ...
torchrun --nproc_per_node 4 src/orb_clip_alignment/train.py --pairs data/mlm_mixed/train \
    --teacher-cache cache/orb --model-path outputs/mlm/final_model \
    --tokenizer-path answerdotai/ModernBERT-base --output-dir outputs/orb_align
```

`train.py` runs one alignment epoch. Chain three runs with `--epoch-offset`;
the resulting `hf_backbone/` is CheMatE-M-base.

**Stage 3: text alignment**

```bash
python -m textedge.build_dataset --textedge <TextEdge_v.1> --structures <mp_structures> \
    --mat2seq-repository Mat2Seq --tokenizer answerdotai/ModernBERT-base --output-dir data/textedge ...
torchrun --nproc_per_node 4 -m textedge.train_retrieval --records data/textedge/records.jsonl \
    --audit data/textedge/audit.json --model outputs/orb_align/.../hf_backbone \
    --projection-free --epochs 3 --temperature 0.07 --backbone-lr 2e-6 --weight-decay 0.01 \
    --batch-size 16 --token-budget 8192 --bf16 --output-dir outputs/chemate_m_contrastive
```

**Evaluation**

```bash
# Matbench frozen linear probes (one model × task per call)
python src/evaluation/eval_runner/eval_matbench_compact_finetune.py \
    --config src/evaluation/configs/config_matbench_mat2seq_seeded_tukey_expanded16.yaml \
    --model-name textedge_pfcl --task bandgap
# Retrieval: build tasks, cache frozen embeddings, evaluate with cosine similarity
python src/material_retrieval/build_clac.py --domain jarvis --parquet <gpt_narratives> \
    --mat2seq-repository Mat2Seq --tokenizer answerdotai/ModernBERT-base --output-dir data/retrieval/clac_jarvis
python -m textedge.cache_frozen_embeddings --records data/retrieval/clac_jarvis/records.jsonl \
    --audit data/retrieval/clac_jarvis/audit.json --model <checkpoint> --output-dir cache/clac_jarvis/<model>
python src/material_retrieval/evaluate_head_free.py --records data/retrieval/clac_jarvis/records.jsonl \
    --cache-dir cache/clac_jarvis/<model> --benchmark CLaC --task CLaC-JARVIS --paper-pools \
    --output-dir results/clac_jarvis/<model>
# Statistics
python -m evaluation.significance.run_material_retrieval --root results \
    --tasks src/evaluation/configs/material_retrieval_primary_no_z_20260821.tsv --output-dir results/significance
python -m evaluation.post_processing.seeded_tukey --kind matbench --root <matbench_outputs> \
    --config src/evaluation/configs/config_matbench_mat2seq_seeded_tukey_expanded16.yaml \
    --seeds 13,21,42,87,100,123,3407,2024,2025,2026 --output-dir results/matbench_tukey
```

The registries name the lineage checkpoints with internal IDs:

| Paper name | Registry ID |
|---|---|
| Base + MLM | `Mat2Seq-MLM-final2158` / `mlm100_only` |
| CheMatE-M-base | `Mat2Seq-MLM-final2158-ORBCLIP-align3` / `mlm100_align_epoch3` |
| CheMatE-M-contrastive | `Mat2Seq-MLM-final2158-ORBCLIP-align3-TextEdge-PFCL` / `textedge_pfcl` |

```bash
pytest tests
```

## Citation

```bibtex
@misc{liu2026chematem,
  title  = {Learning Shared Crystal-Language Representations through Progressive Alignment},
  author = {Liu, Xianrong and Segura, David Ming and Goumaz, Jeremy and Schwaller, Philippe and Xie, Tong},
  year   = {2026}
}
```

CheMatE-M builds on CheMatE ([Segura et al., 2026](http://arxiv.org/abs/2608.03855)).

## License

See [LICENSE](LICENSE).
