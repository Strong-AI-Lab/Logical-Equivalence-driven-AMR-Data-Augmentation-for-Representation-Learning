"""Offline CPU smoke test. Run from the repository root with Python 3.12."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import BertConfig, BertForMultipleChoice, BertTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "BERT"))
import run_multiple_choice as mc
from utils_multiple_choice import InputExample


class DependencyUpgradeTest(unittest.TestCase):
    def test_cache_round_trip_and_training(self):
        tokenizer = BertTokenizer(vocab={"[PAD]": 0, "[UNK]": 1, "[CLS]": 2,
                                         "[SEP]": 3, "[MASK]": 4, "a": 5, "b": 6})
        example = InputExample("1", "_", ["a", "a"], ["a", "b"], "0")
        with tempfile.TemporaryDirectory() as folder, patch.dict(mc.processors, smoke=unittest.mock.Mock()):
            processor = mc.processors["smoke"].return_value
            processor.get_labels.return_value = ["0", "1"]
            processor.get_train_examples.return_value = [example]
            args = SimpleNamespace(local_rank=-1, data_dir=folder, model_name_or_path="tiny",
                                   model_type="bert", max_seq_length=8, overwrite_cache=False)
            first = mc.load_and_cache_examples(args, "smoke", tokenizer)
            cached = mc.load_and_cache_examples(args, "smoke", tokenizer)
            processor.get_train_examples.assert_called_once()
            for before, after in zip(first.tensors, cached.tensors, strict=True):
                torch.testing.assert_close(before, after)

        ids, mask, segments, labels = cached.tensors
        self.assertEqual(tuple(ids.shape), (1, 2, 8))
        model = BertForMultipleChoice(BertConfig(vocab_size=len(tokenizer), hidden_size=8,
                                      num_hidden_layers=1, num_attention_heads=2, intermediate_size=16))
        optimizer = torch.optim.AdamW(model.parameters())
        loss = model(input_ids=ids, attention_mask=mask, token_type_ids=segments, labels=labels).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        optimizer.step()


if __name__ == "__main__":
    unittest.main()
