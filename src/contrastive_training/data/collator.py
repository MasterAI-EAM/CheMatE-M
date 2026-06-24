# Collate (anchor, positive) text pairs into batched tensors, with optional explicit negatives.
from typing import List, Tuple
from transformers import PreTrainedTokenizerBase


class PairCollator:
    # tokenises each side and returns a flat dict consumed by ContrastiveEncoder.forward():
    # anchor_input_ids / anchor_attention_mask / positive_* (+ negative_* when negatives are present)

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
        padding: str = "longest",
        ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = padding

    def _tokenise(self, texts): # one side of the pair -> padded/truncated tensors
        return self.tokenizer(
            list(texts),
            padding=self.padding,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

    def __call__(self, batch: List[Tuple[str, ...]]):
        has_negative = len(batch[0]) == 3 # (anchor, positive) or (anchor, positive, negative)
        if has_negative:
            anchors, positives, negatives = zip(*batch)
        else:
            anchors, positives = zip(*batch)

        enc_anchor = self._tokenise(anchors)
        enc_positive = self._tokenise(positives)
        result = {
            "anchor_input_ids": enc_anchor["input_ids"],
            "anchor_attention_mask": enc_anchor["attention_mask"],
            "positive_input_ids": enc_positive["input_ids"],
            "positive_attention_mask": enc_positive["attention_mask"],
        }

        if has_negative: # extra tower only when the dataset carries explicit negatives
            enc_negative = self._tokenise(negatives)
            result["negative_input_ids"] = enc_negative["input_ids"]
            result["negative_attention_mask"] = enc_negative["attention_mask"]

        return result
