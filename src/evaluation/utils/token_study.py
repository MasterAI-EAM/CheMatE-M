import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import torch.nn.functional as F
from scipy import stats as scipy_stats
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer
from statsmodels.stats.contingency_tables import mcnemar
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

_NL_CONTEXT_BANK = [
    ("CC stands for carbon copy in email.", "CC"),
    ("She sent a CC to the manager.", "CC"),
    ("CN Tower is the tallest structure in Toronto.", "CN"),
    ("The CN railway crosses the country.", "CN"),
    ("OC means Orange County in California.", "OC"),
    ("The OC series aired in the early 2000s.", "OC"),
    ("NC state university is in Raleigh.", "NC"),
    ("The NC coast has beautiful beaches.", "NC"),
    ("cc the team on the email thread.", "cc"),
    ("cc me on that reply please.", "cc"),
    ("Cl is the chemical symbol for chlorine.", "Cl"),
    ("The Cl ion is abundant in seawater.", "Cl"),
    ("In algebra x = 5 is a simple linear equation.", "="),
    ("The equation states that force = mass times acceleration.", "="),
    ("The compound ( shown below ) has unusual properties.", "("),
    ("The result ( see figure 1 ) confirms the hypothesis.", "("),
    ("The compound ( shown below ) has unusual properties.", ")"),
    ("The result ( see figure 1 ) confirms the hypothesis.", ")"),
    ("Chapter 1 introduces the main concepts of the field.", "1"),
    ("Step 1 is to define the problem clearly and concisely.", "1"),
    ("Part 2 covers the experimental methodology in detail.", "2"),
    ("Figure 2 shows the distribution of measured results.", "2"),
]

_SMILES_CONTEXT_BANK = [
    ("CC(=O)O", "CC"),
    ("CC(C)Cc1ccc(cc1)C(C)C(=O)O", "CC"),
    ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CN"),
    ("CNc1ccccc1", "CN"),
    ("OC(=O)c1ccccc1", "OC"),
    ("OCC(O)CO", "OC"),
    ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "NC"),
    ("NC(=O)c1ccccc1", "NC"),
    ("c1ccc(cc1)N", "cc"),
    ("CC(=O)Nc1ccc(O)cc1", "cc"),
    ("CC(=O)Nc1ccc(cc1)Cl", "Cl"),
    ("ClC(Cl)Cl", "Cl"),
    ("CC(=O)O", "="),
    ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "="),
    ("CC(=O)O", "("),
    ("CC(=O)Nc1ccc(O)cc1", "("),
    ("CC(=O)O", ")"),
    ("CC(=O)Nc1ccc(O)cc1", ")"),
    ("C1CCCCC1", "1"),
    ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "1"),
    ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "2"),
    ("OC(=O)c1ccccc1", "2"),
]

_PLASMA = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
    "plasma_no_yellow", plt.cm.plasma(np.linspace(0, 0.75, 256))
)

_BUCKET_DEFS = [
    ("small", lambda n: n <= 15),
    ("medium", lambda n: 16 <= n <= 30),
    ("medium-large", lambda n: 31 <= n <= 50),
    ("large", lambda n: 51 <= n <= 80),
    ("very long", lambda n: n > 80),
]


def _ts_sample_smiles(cleaned_data_dir, n_per_bucket=2, seed=42):
    """Sample n_per_bucket SMILES from each length bucket using polaris parquets."""
    rng = np.random.default_rng(seed)
    polaris_dir = Path(cleaned_data_dir) / "regression" / "polaris_certified"
    if not polaris_dir.exists():
        print(f" [token_study] Polaris dir not found: {polaris_dir}")
        return []

    smiles_pool = []
    for p in sorted(polaris_dir.glob("*.parquet")):
        try:
            df = pd.read_parquet(p)
            if "SMILES" in df.columns:
                smiles_pool.extend(df["SMILES"].dropna().tolist())
        except Exception:
            pass

    smiles_pool = list(dict.fromkeys(smiles_pool)) # deduplicate, preserve order

    sampled = []
    for bucket_name, condition in _BUCKET_DEFS:
        candidates = [s for s in smiles_pool if condition(len(str(s)))]
        if not candidates:
            print(f" [token_study] No SMILES in bucket '{bucket_name}'")
            continue
        chosen = rng.choice(candidates, size=min(n_per_bucket, len(candidates)), replace=False)
        for s in chosen:
            sampled.append({"smiles": str(s), "bucket": bucket_name, "length": len(str(s))})

    return sampled


def _ts_token_distribution_plots(smiles_records, nl_sentences, tokenizers, save_dir):
    """
    Compare tokenization stats between tokenizers for SMILES vs NL sentences.
    Plots:
      1. Sequence-length distribution (SMILES vs NL per tokenizer)
      2. Tokens-per-char fragmentation (SMILES bucket comparison)
      3. Vocabulary overlap between tokenizers on SMILES corpus
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    smiles_list = [r["smiles"] for r in smiles_records]
    buckets = [r["bucket"] for r in smiles_records]
    fig, axes = plt.subplots(1, len(tokenizers), figsize=(6 * len(tokenizers), 5), sharey=False)
    if len(tokenizers) == 1:
        axes = [axes]

    for ax, (tok_name, tok) in zip(axes, tokenizers.items()):
        smi_lens = [len(tok(s, add_special_tokens=False)["input_ids"]) for s in smiles_list]
        nl_lens = [len(tok(s, add_special_tokens=False)["input_ids"]) for s in nl_sentences]
        ax.hist(smi_lens, bins=max(5, len(smi_lens)//2 + 1), alpha=0.7,
                color=_PLASMA(0.70), label=f"SMILES (n={len(smi_lens)})")
        ax.hist(nl_lens, bins=max(5, len(nl_lens)//2 + 1), alpha=0.7,
                color=_PLASMA(0.15), label=f"NL (n={len(nl_lens)})")
        ax.set_xlabel("Token count"); ax.set_ylabel("Frequency")
        ax.set_title(f"Token sequence length\n{tok_name}")
        ax.legend()

    plt.suptitle("Tokenization: sequence length distribution (SMILES vs NL)", y=1.01)
    plt.tight_layout()
    plt.savefig(save_dir / "token_seq_lengths.png", bbox_inches="tight", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, len(tokenizers), figsize=(6 * len(tokenizers), 5))
    if len(tokenizers) == 1:
        axes = [axes]

    bucket_order = [b for b, _ in _BUCKET_DEFS]
    for ax, (tok_name, tok) in zip(axes, tokenizers.items()):
        frag_data = {}
        for r in smiles_records:
            smi = r["smiles"]
            n_tokens = len(tok(smi, add_special_tokens=False)["input_ids"])
            n_chars = len(smi)
            frag = n_tokens / max(n_chars, 1)
            frag_data.setdefault(r["bucket"], []).append(frag)

        bucket_labels = [b for b in bucket_order if b in frag_data]
        bp_data = [frag_data[b] for b in bucket_labels]
        positions = range(len(bucket_labels))

        bp = ax.boxplot(bp_data, positions=list(positions), patch_artist=True,
                        medianprops=dict(color="red", linewidth=2))
        for patch in bp["boxes"]:
            patch.set(facecolor=_PLASMA(0.70), alpha=0.6)
        ax.set_xticks(list(positions))
        ax.set_xticklabels(bucket_labels, rotation=20, ha="right")
        ax.set_xlabel("SMILES length bucket")
        ax.set_ylabel("Tokens per character")
        ax.set_title(f"Fragmentation by SMILES length\n{tok_name}")

    plt.suptitle("Tokenizer fragmentation: tokens per character across SMILES buckets", y=1.01)
    plt.tight_layout()
    plt.savefig(save_dir / "token_fragmentation.png", bbox_inches="tight", dpi=150)
    plt.close()

    if len(tokenizers) >= 2:
        tok_names = list(tokenizers.keys())
        tok_list = list(tokenizers.values())
        all_texts = smiles_list + nl_sentences

        vocab_sets = {}
        for name, tok in tokenizers.items():
            token_ids = set()
            for text in all_texts:
                token_ids.update(tok(text, add_special_tokens=False)["input_ids"])
            vocab_sets[name] = token_ids

        labels = tok_names
        matrix = np.zeros((len(labels), len(labels)))
        for i, n1 in enumerate(labels):
            for j, n2 in enumerate(labels):
                if i == j:
                    matrix[i, j] = 100.0
                else:
                    shared = len(vocab_sets[n1] & vocab_sets[n2])
                    union = len(vocab_sets[n1] | vocab_sets[n2])
                    matrix[i, j] = 100.0 * shared / max(union, 1)

        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(matrix, annot=True, fmt=".1f", cmap=_PLASMA,
                    xticklabels=labels, yticklabels=labels, ax=ax,
                    vmin=0, vmax=100, cbar_kws={"label": "Jaccard overlap (%)"})
        ax.set_title("Token vocabulary overlap between tokenizers\n(on SMILES + NL corpus)")
        plt.tight_layout()
        plt.savefig(save_dir / "token_vocab_overlap.png", bbox_inches="tight", dpi=150)
        plt.close()

    rows = []
    for tok_name, tok in tokenizers.items():
        smi_lens = [len(tok(s, add_special_tokens=False)["input_ids"]) for s in smiles_list]
        nl_lens = [len(tok(s, add_special_tokens=False)["input_ids"]) for s in nl_sentences]
        smi_chars = [len(s) for s in smiles_list]
        nl_chars = [len(s) for s in nl_sentences]
        rows.append({
            "tokenizer": tok_name,
            "smiles_mean_tokens": np.mean(smi_lens),
            "smiles_mean_chars": np.mean(smi_chars),
            "smiles_fragmentation": np.mean(np.array(smi_lens) / np.maximum(smi_chars, 1)),
            "nl_mean_tokens": np.mean(nl_lens),
            "nl_mean_chars": np.mean(nl_chars),
            "nl_fragmentation": np.mean(np.array(nl_lens) / np.maximum(nl_chars, 1)),
        })
    pd.DataFrame(rows).round(3).to_csv(save_dir / "tokenization_summary.csv", index=False)
    print(f" [token_study] Tokenization plots saved to {save_dir}")


def _ts_contextual_drift(nl_contexts, smiles_contexts, vanilla_path, finetuned_path,
                         tokenizer, save_dir, device="cpu"):
    """
    Reproduce the context_proof.py analysis inside analysis.py.
    Compares hidden-state L2 drift and MLM KL divergence for the same token
    in NL vs SMILES context, between vanilla and fine-tuned ModernBERT.
    """


    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f" [token_study] Loading vanilla model: {vanilla_path}")
    van_base = AutoModel.from_pretrained(vanilla_path).to(device).eval()
    print(f" [token_study] Loading fine-tuned model: {finetuned_path}")
    fin_base = AutoModel.from_pretrained(finetuned_path).to(device).eval()

    has_mlm = False
    try:
        van_mlm = AutoModelForMaskedLM.from_pretrained(vanilla_path).to(device).eval()
        fin_mlm = AutoModelForMaskedLM.from_pretrained(finetuned_path).to(device).eval()
        has_mlm = True
        print(" [token_study] MLM heads loaded successfully")
    except Exception as e:
        print(f" [token_study] MLM head unavailable ({e}), skipping KL analysis")

    mask_id = tokenizer.mask_token_id
    special_ids = {tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id}

    @torch.no_grad()
    def last_hidden(model, enc):
        return model(**enc, output_hidden_states=True).hidden_states[-1][0]

    @torch.no_grad()
    def mlm_probs(model, enc, pos):
        masked = enc["input_ids"].clone()
        masked[0, pos] = mask_id
        return F.softmax(model(**{**enc, "input_ids": masked}).logits[0, pos], dim=-1)

    def find_positions(token_ids, token_strings, target):
        positions = [i for i, (tid, tok) in enumerate(zip(token_ids, token_strings))
                     if tid not in special_ids and tok == target]
        if not positions:
            positions = [i for i, (tid, tok) in enumerate(zip(token_ids, token_strings))
                         if tid not in special_ids and tok == "\u0120" + target]
        return positions

    def analyse_contexts(contexts, label):
        records = []
        for text, target in contexts:
            enc = tokenizer(text, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            ids = enc["input_ids"][0].tolist()
            toks = tokenizer.convert_ids_to_tokens(ids)
            positions = find_positions(ids, toks, target)
            if not positions:
                continue
            h_van = last_hidden(van_base, enc)
            h_fin = last_hidden(fin_base, enc)
            for pos in positions:
                drift = ((h_fin[pos] - h_van[pos]).norm() / h_van[pos].norm().clamp(min=1e-9)).item()
                kl = top1_v = top1_f = top5_v = top5_f = None
                if has_mlm:
                    true_id = ids[pos]
                    p_v = mlm_probs(van_mlm, enc, pos)
                    p_f = mlm_probs(fin_mlm, enc, pos)
                    kl = F.kl_div(p_f.log(), p_v, reduction="sum").item()
                    top1_v = (p_v.argmax().item() == true_id)
                    top1_f = (p_f.argmax().item() == true_id)
                    top5_v = true_id in p_v.topk(5).indices.tolist()
                    top5_f = true_id in p_f.topk(5).indices.tolist()
                records.append({"token": target, "context": label, "drift": drift, "kl": kl,
                                "top1_vanilla": top1_v, "top1_finetuned": top1_f,
                                "top5_vanilla": top5_v, "top5_finetuned": top5_f})
        return records

    print(" [token_study] Analysing NL contexts...")
    nl_recs = analyse_contexts(nl_contexts, "NL")
    print(" [token_study] Analysing SMILES contexts...")
    smi_recs = analyse_contexts(smiles_contexts, "SMILES")

    if not nl_recs or not smi_recs:
        print(" [token_study] Not enough records for drift analysis, skipping plots")
        return

    nl_drifts = np.array([r["drift"] for r in nl_recs])
    smi_drifts = np.array([r["drift"] for r in smi_recs])
    u, p_drift = scipy_stats.mannwhitneyu(smi_drifts, nl_drifts, alternative="greater")
    print(f" [token_study] NL drift mean={nl_drifts.mean():.3f}, "
          f"SMILES drift mean={smi_drifts.mean():.3f}, Mann-Whitney p={p_drift:.2e}")

    nl_kls = np.array([r["kl"] for r in nl_recs if r["kl"] is not None])
    smi_kls = np.array([r["kl"] for r in smi_recs if r["kl"] is not None])
    p_kl = None
    if has_mlm and len(nl_kls) and len(smi_kls):
        _, p_kl = scipy_stats.mannwhitneyu(smi_kls, nl_kls, alternative="greater")
        print(f" [token_study] NL KL mean={nl_kls.mean():.3f}, "
              f"SMILES KL mean={smi_kls.mean():.3f}, Mann-Whitney p={p_kl:.2e}")

    COL_NL = _PLASMA(0.15) # dark purple end
    COL_SMI = _PLASMA(0.70) # pink/magenta end (no yellow)

    def styled_box(ax, d_nl, d_smi, ylabel, title, pval, ylim=None):
        bp = ax.boxplot([d_nl, d_smi], tick_labels=["NL", "SMILES"],
                        patch_artist=True, widths=0.5,
                        medianprops=dict(color="black", linewidth=2),
                        flierprops=dict(marker=".", markersize=3, alpha=0.4))
        bp["boxes"][0].set(facecolor=COL_NL, alpha=0.6)
        bp["boxes"][1].set(facecolor=COL_SMI, alpha=0.6)
        ax.set_ylabel(ylabel); ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(*ylim)
        stars = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
        ax.annotate(f"p={pval:.1e} {stars}", xy=(0.5, 0.96),
                    xycoords="axes fraction", ha="center", fontsize=9)

    n_cols = 3 if (has_mlm and p_kl is not None) else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5))

    styled_box(axes[0], nl_drifts, smi_drifts,
               "Relative drift ||Δh|| / ||h_vanilla||",
               "Hidden-state drift\n(same token, NL vs SMILES context)",
               p_drift, ylim=(0, 1.05))

    ax = axes[1]
    tokens_seen = sorted({r["token"] for r in nl_recs + smi_recs})
    tok_list = [t for t in tokens_seen
                if any(r["token"] == t for r in nl_recs)
                and any(r["token"] == t for r in smi_recs)]
    x = np.arange(len(tok_list))
    w = 0.35
    nl_means = [np.mean([r["drift"] for r in nl_recs if r["token"] == t]) for t in tok_list]
    smi_means = [np.mean([r["drift"] for r in smi_recs if r["token"] == t]) for t in tok_list]
    ax.bar(x - w/2, nl_means, w, label="NL", color=COL_NL, alpha=0.7)
    ax.bar(x + w/2, smi_means, w, label="SMILES", color=COL_SMI, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(tok_list)
    ax.set_ylabel("Mean relative drift ||Δh|| / ||h_vanilla||")
    ax.set_title("Per-token drift: NL vs SMILES\n(same token ID, different context)")
    ax.legend()

    if has_mlm and p_kl is not None and len(nl_kls) and len(smi_kls):
        styled_box(axes[2], nl_kls, smi_kls,
                   "KL divergence P_vanilla ‖ P_finetuned",
                   "MLM prediction change\n(same token, NL vs SMILES context)",
                   p_kl, ylim=None)

    vanilla_label = vanilla_path.split("/")[-1] if "/" in vanilla_path else vanilla_path
    finetuned_label = finetuned_path.split("/")[-1] if "/" in finetuned_path else finetuned_path
    plt.suptitle(
        f"Contextual drift: same token, different context\n"
        f"vanilla: {vanilla_label} → fine-tuned: {finetuned_label}",
        fontsize=10,
    )
    plt.tight_layout()
    plt.savefig(save_dir / "contextual_drift.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f" [token_study] Contextual drift plot saved to {save_dir / 'contextual_drift.png'}")

    if not has_mlm:
        return

    all_recs = nl_recs + smi_recs
    if not any(r["top1_vanilla"] is not None for r in all_recs):
        return



    def acc(recs, key):
        vals = [r[key] for r in recs if r[key] is not None]
        return np.mean(vals) if vals else float("nan")

    def mcnemar_p(recs, key_a, key_b):
        """McNemar's test: paired binary outcomes (same token, two models)."""
        pairs = [(r[key_a], r[key_b]) for r in recs
                 if r[key_a] is not None and r[key_b] is not None]
        if len(pairs) < 5:
            return float("nan")
        b = sum(1 for a, b in pairs if a and not b) # vanilla correct, finetuned wrong
        c = sum(1 for a, b in pairs if not a and b) # vanilla wrong, finetuned correct
        if b + c == 0:
            return 1.0
        table = [[sum(1 for a, bv in pairs if a and bv), b],
                 [c, sum(1 for a, bv in pairs if not a and not bv)]]
        return mcnemar(table, exact=True).pvalue

    def pstar(p):
        if np.isnan(p): return ""
        return "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))

    p_nl_top1 = mcnemar_p(nl_recs, "top1_vanilla", "top1_finetuned")
    p_smi_top1 = mcnemar_p(smi_recs, "top1_vanilla", "top1_finetuned")
    p_nl_top5 = mcnemar_p(nl_recs, "top5_vanilla", "top5_finetuned")
    p_smi_top5 = mcnemar_p(smi_recs, "top5_vanilla", "top5_finetuned")
    print(f" [token_study] McNemar top-1: NL p={p_nl_top1:.3f} {pstar(p_nl_top1)}, "
          f"SMILES p={p_smi_top1:.3f} {pstar(p_smi_top1)}")
    print(f" [token_study] McNemar top-5: NL p={p_nl_top5:.3f} {pstar(p_nl_top5)}, "
          f"SMILES p={p_smi_top5:.3f} {pstar(p_smi_top5)}")

    # Panel A: grouped bar (NL-vanilla / NL-finetuned / SMILES-vanilla / SMILES-finetuned)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    categories = ["NL\nvanilla", "NL\nfine-tuned", "SMILES\nvanilla", "SMILES\nfine-tuned"]
    top1_vals = [acc(nl_recs, "top1_vanilla"), acc(nl_recs, "top1_finetuned"),
                   acc(smi_recs, "top1_vanilla"), acc(smi_recs, "top1_finetuned")]
    top5_vals = [acc(nl_recs, "top5_vanilla"), acc(nl_recs, "top5_finetuned"),
                   acc(smi_recs, "top5_vanilla"), acc(smi_recs, "top5_finetuned")]
    colors = [COL_NL, COL_NL, COL_SMI, COL_SMI]
    x = np.arange(len(categories))
    w = 0.35
    b1 = ax.bar(x - w/2, top1_vals, w, color=colors, alpha=0.85, edgecolor="white", label="Top-1")
    b2 = ax.bar(x + w/2, top5_vals, w, color=colors, alpha=0.45, edgecolor="white", label="Top-5")
    for bar, v in zip(b1, top1_vals):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02,
                    f"{v*100:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar, v in zip(b2, top5_vals):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02,
                    f"{v*100:.0f}%", ha="center", va="bottom", fontsize=9)

    box_text = (f"McNemar's test (vanilla → fine-tuned)\n"
                f" {'':8s} {'top-1':<16s} {'top-5'}\n"
                f" {'NL:':<8s} {'p='+f'{p_nl_top1:.3f}'+' '+pstar(p_nl_top1):<16s} {'p='+f'{p_nl_top5:.3f}'+' '+pstar(p_nl_top5)}\n"
                f" {'SMILES:':<8s} {'p='+f'{p_smi_top1:.3f}'+' '+pstar(p_smi_top1):<16s} {'p='+f'{p_smi_top5:.3f}'+' '+pstar(p_smi_top5)}")
    ax.text(0.02, 0.97, box_text, transform=ax.transAxes,
            fontsize=8, va="top", ha="left", family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.85))

    ax.set_xticks(x); ax.set_xticklabels(categories)
    ax.set_ylim(0, 1.20)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Accuracy (masked ground-truth token)")
    ax.set_title("MLM accuracy")
    ax.legend(handles=[Patch(facecolor="dimgray", alpha=0.85, label="Top-1"),
                       Patch(facecolor="dimgray", alpha=0.45, label="Top-5")], fontsize=9)

    ax = axes[1]
    col_keys = ["top1_vanilla", "top1_finetuned"]
    col_labels = ["Vanilla", "Fine-tuned"]
    contexts = [("NL", nl_recs), ("SMILES", smi_recs)]
    row_labels = [f"{ctx}\n{cl}" for ctx, _ in contexts for cl in col_labels]
    rec_groups = [recs for _, recs in contexts for _ in col_labels]
    key_groups = [k for _ in contexts for k in col_keys]

    heatmap_data = np.full((len(tok_list), len(row_labels)), np.nan)
    for col_i, (recs, key) in enumerate(zip(rec_groups, key_groups)):
        for row_i, tok in enumerate(tok_list):
            vals = [r[key] for r in recs if r["token"] == tok and r[key] is not None]
            if vals:
                heatmap_data[row_i, col_i] = np.mean(vals)

    sns.heatmap(heatmap_data * 100, annot=True, fmt=".0f", cmap=_PLASMA,
                xticklabels=row_labels, yticklabels=tok_list,
                vmin=0, vmax=100, ax=ax,
                cbar_kws={"label": "Top-1 accuracy (%)"})
    ax.set_title("Per-token MLM top-1 accuracy (%)\nby context and model")
    ax.set_xlabel("Context × Model")
    ax.set_ylabel("Token")

    plt.suptitle(
        f"MLM accuracy: same token, NL vs SMILES context\n"
        f"vanilla: {vanilla_label} → fine-tuned: {finetuned_label}",
        fontsize=10,
    )
    plt.tight_layout()
    plt.savefig(save_dir / "mlm_accuracy.png", bbox_inches="tight", dpi=150)
    plt.close()
    print(f" [token_study] MLM accuracy plot saved to {save_dir / 'mlm_accuracy.png'}")

    pd.DataFrame(nl_recs + smi_recs).to_csv(save_dir / "contextual_drift_records.csv", index=False)


def run_token_study(cfg, output_dir):
    """
    Token study: tokenization fragmentation + contextual drift analysis.

    1. Sample SMILES from polaris cleaned data (2 per length bucket).
    2. Token distribution: compare ModernBERT vs ChemBERTa-MTR tokenizers
       (sequence lengths, fragmentation by bucket, vocabulary overlap).
    3. Contextual drift: hidden-state L2 + MLM KL divergence comparing the
       same token in NL vs SMILES context (vanilla vs fine-tuned ModernBERT).
    """

    output_dir = Path(output_dir)
    save_dir = output_dir / "plots" / "token_study"
    save_dir.mkdir(parents=True, exist_ok=True)

    cleaned_data_dir = cfg["paths"].get("cleaned_data_dir", "cleaned_data")
    device = cfg["eval"].get("device", "cpu")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n[token_study] Sampling SMILES from Polaris cleaned data...")
    smiles_records = _ts_sample_smiles(cleaned_data_dir, n_per_bucket=2)
    if not smiles_records:
        print("[token_study] No SMILES found, aborting token study.")
        return

    print(f" Sampled {len(smiles_records)} SMILES:")
    for r in smiles_records:
        print(f" [{r['bucket']:>12s} len={r['length']:3d}] {r['smiles']}")

    smiles_list = [r["smiles"] for r in smiles_records]
    nl_sentences = [s for s, _ in _NL_CONTEXT_BANK]

    print("\n[token_study] Loading tokenizers...")
    tokenizers = {}
    tok_configs = [
        ("ModernBERT", "answerdotai/ModernBERT-base"),
        ("ChemBERTa-MTR", "DeepChem/ChemBERTa-77M-MTR"),
    ]
    primary_tok = None
    for name, path in tok_configs:
        try:
            tok = AutoTokenizer.from_pretrained(path)
            tokenizers[name] = tok
            if primary_tok is None:
                primary_tok = tok
            print(f" Loaded tokenizer: {name} ({path})")
        except Exception as e:
            print(f" [WARN] Could not load tokenizer {name}: {e}")

    if not tokenizers:
        print("[token_study] No tokenizers loaded, aborting.")
        return

    print("\n[token_study] Running tokenization analysis...")
    _ts_token_distribution_plots(smiles_records, nl_sentences, tokenizers, save_dir)

    # Contextual drift
    # For contextual drift we want the *MLM continued pre-training* checkpoint,
    # NOT the contrastive/matryoshka embedding model. Contrastive training
    # reshapes the whole representation space (NL and SMILES alike), so NL
    # drift would be large too — defeating the purpose of the analysis.
    vanilla_path = "answerdotai/ModernBERT-base"
    finetuned_path = None

    for model_name, model_path in cfg.get("models", {}).items():
        if model_path.startswith("/") and Path(model_path).exists():
            finetuned_path = model_path
            break

    if finetuned_path is None:
        print("\n[token_study] No local fine-tuned model path found, "
              "skipping contextual drift.")
    else:
        drift_tok = tokenizers.get("ModernBERT", primary_tok)
        print(f"\n[token_study] Running contextual drift analysis...")
        print(f" vanilla: {vanilla_path}")
        print(f" finetuned: {finetuned_path}")
        try:
            _ts_contextual_drift(
                nl_contexts=_NL_CONTEXT_BANK,
                smiles_contexts=_SMILES_CONTEXT_BANK,
                vanilla_path=vanilla_path,
                finetuned_path=finetuned_path,
                tokenizer=drift_tok,
                save_dir=save_dir,
                device=device,
            )
        except Exception as e:
            print(f" [token_study] Contextual drift failed: {e}")

    print(f"\n[token_study] Done. All outputs saved to {save_dir}")
