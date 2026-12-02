import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


RUNNER_DIR = Path(__file__).resolve().parents[1] / "src" / "evaluation" / "eval_runner"
sys.path.insert(0, str(RUNNER_DIR))

from eval_matbench_compact_finetune import (  # noqa: E402
    aligned_prediction_labels,
    find_best_fold_checkpoint,
    print_token_length_report,
)


class PredictionAlignmentTests(unittest.TestCase):
    def test_accepts_labels_in_original_order(self):
        output = SimpleNamespace(label_ids=np.asarray([-1.25, 0.0, 0.75], dtype=np.float32))
        observed = aligned_prediction_labels(output, [-1.25, 0.0, 0.75])
        np.testing.assert_allclose(observed, [-1.25, 0.0, 0.75])

    def test_rejects_length_grouped_label_order(self):
        output = SimpleNamespace(label_ids=np.asarray([0.75, -1.25, 0.0], dtype=np.float32))
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            aligned_prediction_labels(output, [-1.25, 0.0, 0.75])

    def test_accepts_exact_float32_roundtrip_for_large_labels(self):
        expected = [123456.7890123, -987654.3210987, 45678.9012345]
        output = SimpleNamespace(label_ids=np.asarray(expected, dtype=np.float32))
        observed = aligned_prediction_labels(output, expected)
        np.testing.assert_array_equal(observed, np.asarray(expected, dtype=np.float32))

    def test_rejects_reordered_large_labels_after_float32_roundtrip(self):
        expected = [123456.7890123, -987654.3210987, 45678.9012345]
        output = SimpleNamespace(label_ids=np.asarray([expected[1], expected[0], expected[2]], dtype=np.float32))
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            aligned_prediction_labels(output, expected)

    def test_rejects_missing_prediction_labels(self):
        with self.assertRaisesRegex(RuntimeError, "no label_ids"):
            aligned_prediction_labels(SimpleNamespace(label_ids=None), [0.0])


class BestCheckpointTests(unittest.TestCase):
    def test_uses_newest_state_and_its_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            fold_dir = Path(tmp) / "fold_0"
            older = fold_dir / "trainer" / "checkpoint-10"
            newer = fold_dir / "trainer" / "checkpoint-20"
            best = fold_dir / "trainer" / "checkpoint-15"
            for path in (older, newer, best):
                path.mkdir(parents=True)
            (best / "model.safetensors").write_bytes(b"test")
            (older / "trainer_state.json").write_text(
                json.dumps({"global_step": 10, "best_model_checkpoint": str(older)})
            )
            (newer / "trainer_state.json").write_text(
                json.dumps({"global_step": 20, "best_model_checkpoint": str(best)})
            )
            self.assertEqual(find_best_fold_checkpoint(fold_dir), best)


class TokenLengthPolicyTests(unittest.TestCase):
    class FakeTokenizer:
        def __call__(self, batch, **_):
            return {"length": [len(text) for text in batch]}

    def test_strict_policy_rejects_overlength_rows(self):
        with self.assertRaisesRegex(RuntimeError, "exceed max_length"):
            print_token_length_report(self.FakeTokenizer(), ["short", "too-long"], 5, "test")

    def test_explicit_common_window_policy_audits_and_allows_truncation(self):
        report = print_token_length_report(
            self.FakeTokenizer(), ["short", "too-long"], 5, "test", allow_truncation=True
        )
        self.assertEqual(report["truncated_examples"], 1)
        self.assertEqual(report["max_length"], 5)


if __name__ == "__main__":
    unittest.main()
