import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "encoder_training" / "training"))
from mat2seq_masking import Mat2SeqMaskOnlyCollator, semantic_spans


def test_semantic_spans_keep_signed_float_and_integer_field_whole():
    text = "formula Fe 2_int\nspace_group_symbol P1\nlattice_parameters a -12.3400 b 3.0\n"
    values = [text[start:end] for start, end, _ in semantic_spans(text)]
    assert "-12.3400" in values
    assert "3.0" in values
    assert "2_int" in values
    assert "P1" in values


class TinyTokenizer:
    mask_token_id = 99

    def __call__(self, texts, **kwargs):
        # One token per character makes span integrity directly testable.
        width = max(len(text) for text in texts)
        ids, masks, offsets = [], [], []
        for text in texts:
            pad = width - len(text)
            ids.append(list(range(1, len(text) + 1)) + [0] * pad)
            masks.append([0] * len(text) + [1] * pad)
            offsets.append([(i, i + 1) for i in range(len(text))] + [(0, 0)] * pad)
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor([[1 if value else 0 for value in row] for row in ids]),
            "offset_mapping": torch.tensor(offsets),
            "special_tokens_mask": torch.tensor(masks),
        }


def test_selected_tokens_are_only_mask_never_random_or_unchanged():
    text = "formula Fe 2_int\nspace_group_symbol P1\nlattice_parameters a 12.3400\n"
    collator = Mat2SeqMaskOnlyCollator(TinyTokenizer(), mlm_probability=1.0)
    batch = collator([{"_raw_text": text}])
    selected = batch["labels"] != -100
    assert selected.any()
    assert torch.all(batch["input_ids"][selected] == TinyTokenizer.mask_token_id)
