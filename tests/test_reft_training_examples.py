"""The rival diagnostic uses matched target-token examples and no neutral corpus."""

from dataclasses import replace
from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reft_eval import ReftR1Config, class_training_items, lm_items_from_texts, scoring_token_mask


class Tokenizer:
    pad_token_id = 0

    def __call__(self, text, **kwargs):
        assert isinstance(text, str), "The no-neutral arm must not tokenize neutral text batches"
        vocab = {"one": 1, "two": 2, "three": 3, "good": 4, "bad": 5}
        return {"input_ids": [vocab[word] for word in text.split()]}


def frame():
    return pd.DataFrame({
        "masked": ["one two [MASK]", "two three [MASK]", "one three [MASK]", "three two [MASK]"],
        "label": ["good", "good", "bad", "bad"],
        "label_class": ["positive", "positive", "negative", "negative"],
    })


def test_balanced_rivals_have_only_matching_target_supervision():
    cfg = ReftR1Config(max_positives=None, max_length=8, rival_negatives=True, max_neutrals=0)
    train = class_training_items(Tokenizer(), frame(), "positive", {}, [], cfg)
    assert (train.n_positive, train.n_rival, train.n_neutral) == (2, 2, 0)
    assert len(train.items) == 4
    for item in train.items:
        supervised = item["labels"] != -100
        assert int(supervised.sum()) == 1
        assert torch.equal(supervised, item["prediction_mask"])
        assert torch.equal(item["labels"][supervised], item["input_ids"][supervised])
    assert sorted(int(item["labels"][item["labels"] != -100][0]) for item in train.items) == [4, 4, 5, 5]


def test_binary_factual_lm_diagnostic_has_same_example_multiset_for_both_classes():
    # This explicitly records the limitation: class labels do not enter factual LM loss.
    cfg = ReftR1Config(max_positives=None, max_length=8, rival_negatives=True, max_neutrals=0)
    def examples(cls):
        train = class_training_items(Tokenizer(), frame(), cls, {}, [], cfg)
        return sorted((tuple(item["input_ids"].tolist()), tuple(item["labels"].tolist())) for item in train.items)
    assert examples("positive") == examples("negative")


def test_requested_rival_balance_cannot_silently_use_too_few_examples():
    cfg = ReftR1Config(max_positives=None, max_rivals=3, max_length=8, rival_negatives=True, max_neutrals=0)
    with pytest.raises(ValueError, match="requested 3 valid rival rows"):
        class_training_items(Tokenizer(), frame(), "positive", {}, [], cfg)


def test_neutral_only_arm_requires_explicit_available_neutral_training_data():
    cfg = replace(ReftR1Config(), rival_negatives=False, max_neutrals=72)
    with pytest.raises(ValueError, match="no TRAIN texts"):
        class_training_items(Tokenizer(), frame(), "positive", {}, [], cfg)


def test_positive_only_arms_are_distinct_and_supervise_only_their_own_targets():
    cfg = ReftR1Config(
        rival_negatives=False, max_neutrals=0, max_positives=None, max_length=8,
    )
    examples = {}
    for cls, expected_target in (("positive", 4), ("negative", 5)):
        train = class_training_items(Tokenizer(), frame(), cls, {}, [], cfg)
        assert (train.n_positive, train.n_rival, train.n_neutral) == (2, 0, 0)
        assert len(train.items) == 2
        for item in train.items:
            supervised = item["labels"] != -100
            assert int(supervised.sum()) == 1
            assert torch.equal(supervised, item["prediction_mask"])
            assert item["labels"][supervised].tolist() == [expected_target]
        examples[cls] = sorted(tuple(item["input_ids"].tolist()) for item in train.items)
    assert examples["positive"] != examples["negative"]


class NeutralTokenizer:
    pad_token_id = 0
    all_special_ids = [0, 99]

    def __init__(self, padding_side):
        self.padding_side = padding_side

    def __call__(self, texts, **kwargs):
        rows = [[99, 11, 12, 13, 14], [99, 21, 22, 23]]
        length = kwargs["max_length"]
        input_ids, masks = [], []
        for row in rows:
            padding = [0] * (length - len(row))
            real = [1] * len(row)
            input_ids.append(padding + row if self.padding_side == "left" else row + padding)
            masks.append([0] * len(padding) + real if self.padding_side == "left" else real + [0] * len(padding))
        return {"input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(masks)}


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_neutral_single_token_has_valid_generator_no_future_and_is_deterministic(padding_side):
    tokenizer = NeutralTokenizer(padding_side)
    kwargs = dict(max_length=8, supervision="single_token", seed=17)
    first = lm_items_from_texts(tokenizer, ["a", "b"], **kwargs)
    again = lm_items_from_texts(tokenizer, ["a", "b"], **kwargs)
    for item, repeated in zip(first, again):
        positions = torch.nonzero(item["labels"] != -100).flatten()
        assert positions.numel() == 1
        target = int(positions[0])
        assert item["labels"][target] == item["input_ids"][target]
        assert int(item["input_ids"][target]) not in tokenizer.all_special_ids
        assert item["attention_mask"][target] == 1
        assert scoring_token_mask(item["attention_mask"].unsqueeze(0))[0, target - 1]
        assert not item["attention_mask"][target + 1:].any()
        assert (item["input_ids"][target + 1:] == tokenizer.pad_token_id).all()
        assert all(torch.equal(item[key], repeated[key]) for key in item)


def test_neutral_legacy_all_tokens_preserves_original_encoding_and_labels():
    tokenizer = NeutralTokenizer("left")
    original = tokenizer(["a", "b"], max_length=8)
    items = lm_items_from_texts(tokenizer, ["a", "b"], max_length=8, supervision="all_tokens")
    for i, item in enumerate(items):
        assert torch.equal(item["input_ids"], original["input_ids"][i])
        assert torch.equal(item["attention_mask"], original["attention_mask"][i])
        assert torch.equal(item["labels"], torch.where(original["attention_mask"][i].bool(), original["input_ids"][i], -100))


def test_invalid_neutral_supervision_fails_fast():
    with pytest.raises(ValueError, match="neutral_supervision"):
        ReftR1Config.from_mapping({"neutral_supervision": "wrong"})


def test_neutral_without_intervention_eligible_generator_fails_fast():
    class ShortTokenizer(NeutralTokenizer):
        def __call__(self, texts, **kwargs):
            return {"input_ids": torch.tensor([[99, 11, 0, 0]]),
                    "attention_mask": torch.tensor([[1, 1, 0, 0]])}
    with pytest.raises(ValueError, match="intervention-eligible predecessor"):
        lm_items_from_texts(ShortTokenizer("right"), ["short"], max_length=4)
