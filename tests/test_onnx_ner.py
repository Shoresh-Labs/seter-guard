"""OnnxNer with a stand-in session and tokenizer: grouping like the transformers pipeline, and the decoder bias."""
import pytest
np = pytest.importorskip("numpy")
from onnx_ner import OnnxNer, parse_decoder

LABELS = {0: "O", 1: "B-private_person", 2: "I-private_person", 3: "B-account_number", 4: "I-account_number"}


class Tok:
    model_max_length = 512

    def __call__(self, text, **kw):
        # "Dana Levi 123": [CLS] Dana Levi 123 [SEP]
        offs = [(0, 0), (0, 4), (5, 9), (10, 13), (0, 0)]
        return {"input_ids": [0, 1, 2, 3, 4], "attention_mask": [1] * 5, "offset_mapping": offs, "special_tokens_mask": [1, 0, 0, 0, 1]}


class Session:
    def __init__(self, logits):
        self.logits = np.array(logits, dtype=np.float32)

    def get_inputs(self):
        return [type("I", (), {"name": n}) for n in ("input_ids", "attention_mask")]

    def run(self, _out, feeds):
        assert set(feeds) == {"input_ids", "attention_mask"} and feeds["input_ids"].dtype == np.int64
        return [self.logits[None]]


def onehot(*labels, strength=5.0):
    rows = np.zeros((5, 5))
    for i, l in enumerate(labels):
        rows[i, l] = strength
    return rows


def test_tokens_group_into_entities():
    ner = OnnxNer(Session(onehot(0, 1, 2, 3, 0)), Tok(), LABELS, 514)
    got = ner("Dana Levi 123")
    assert [(e["entity_group"], e["start"], e["end"], e["word"]) for e in got] == [("private_person", 0, 9, "Dana Levi"), ("account_number", 10, 13, "123")]
    assert all(0.5 < e["score"] <= 1 for e in got)
    assert ner(["Dana Levi 123"]) == [got]


def test_decoder_bias_is_subtracted_from_account_number_logits_only():
    rows = onehot(0, 1, 2, 3, 0)
    rows[3, 3], rows[3, 0] = 2.0, 1.5      # a weak account_number; "O" is nearly as likely
    strict = OnnxNer(Session(rows), Tok(), LABELS, 514)
    biased = OnnxNer(Session(rows), Tok(), LABELS, 514, bias=1.0)
    assert [e["entity_group"] for e in strict("Dana Levi 123")] == ["private_person", "account_number"]
    assert [e["entity_group"] for e in biased("Dana Levi 123")] == ["private_person"]


def test_parse_decoder():
    assert [parse_decoder(v) for v in (None, "", "none", "default", "Cleanup")] == ["none", "none", "none", "default", "default"]
    with pytest.raises(ValueError):
        parse_decoder("strict-ids")
