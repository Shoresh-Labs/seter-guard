"""ONNX Runtime (CPU) stand-in for the transformers token-classification pipeline.

server.py uses it when SETER_ONNX_FILE is set (the batch CLI does this for its default model, the int8 file
`onnx/model_quantized.onnx` of seter-pii-he-ar-fast v1.1.2). It returns what
`pipeline("token-classification", aggregation_strategy="simple")` returns, so the windowing, `_trim`, the
IL checks and the entity preset in server.py run on it unchanged. Only the model call differs, so the
PyTorch model is never loaded in the same process.

SETER_DECODER=default (alias `cleanup`): the published account-number calibration of entities.py (1.1.0+,
`ACCOUNT_BIAS`) is subtracted from the B-/I-account_number logits before the argmax. `none` (or unset) is
strict masking: logits are used as they are.
"""
import os
from types import SimpleNamespace

DECODERS = {"": "none", "none": "none", "default": "default", "cleanup": "default"}


def parse_decoder(value):
    """SETER_DECODER / --decoder -> "none" or "default" (`cleanup` is an alias of `default`)."""
    key = (value or "").strip().lower()
    if key not in DECODERS:
        raise ValueError(f"decoder {value!r}: use none, default or cleanup")
    return DECODERS[key]


class OnnxNer:
    def __init__(self, session, tokenizer, id2label, max_positions, bias=0.0):
        self.session, self.tokenizer = session, tokenizer
        self.id2label = {int(k): v for k, v in id2label.items()}
        self.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=max_positions))
        self.bias = float(bias)
        self._inputs = [i.name for i in session.get_inputs()]
        self._biased = [i for i, name in self.id2label.items() if name != "O" and name.split("-", 1)[-1] == "account_number"]

    @classmethod
    def from_hub(cls, model, revision, is_local, filename, decoder="none"):
        import onnxruntime as ort
        from transformers import AutoConfig, AutoTokenizer
        bias = 0.0
        if parse_decoder(decoder) == "default":
            import entities
            if not hasattr(entities, "ACCOUNT_BIAS"):
                raise RuntimeError("SETER_DECODER=default needs entities.py 1.1.0 or newer (ACCOUNT_BIAS); this copy has none")
            bias = entities.ACCOUNT_BIAS
        if is_local:
            path = os.path.join(model, filename)
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(model, filename, revision=revision)
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        config = AutoConfig.from_pretrained(model, revision=revision)
        tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        return cls(session, tokenizer, config.id2label, getattr(config, "max_position_embeddings", 514), bias)

    def __call__(self, inputs, batch_size=1):
        if isinstance(inputs, str):
            return self._one(inputs)
        return [self._one(t) for t in inputs]

    def _one(self, text):
        import numpy as np
        limit = min(int(self.tokenizer.model_max_length), self.model.config.max_position_embeddings)
        enc = self.tokenizer(text, return_offsets_mapping=True, return_special_tokens_mask=True,
                             truncation=True, max_length=limit)
        feeds = {n: np.asarray([enc[n]], dtype=np.int64) for n in self._inputs if n in enc}
        logits = np.asarray(self.session.run(None, feeds)[0][0], dtype=np.float32)
        if self.bias and self._biased:
            logits[:, self._biased] -= self.bias
        e = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = e / e.sum(axis=-1, keepdims=True)
        picks = probs.argmax(axis=-1)
        groups, cur = [], None   # "simple" aggregation: a B- tag, or a change of type, starts a group
        for i, (special, (s, t)) in enumerate(zip(enc["special_tokens_mask"], enc["offset_mapping"])):
            if special:
                cur = None
                continue
            label = self.id2label[int(picks[i])]
            if label == "O":
                cur = None
                continue
            prefix, _, tag = label.partition("-") if label[:2] in ("B-", "I-") else ("I", "", label)
            score = float(probs[i, picks[i]])
            if cur is not None and cur["entity_group"] == tag and prefix != "B":
                cur["end"] = t
                cur["scores"].append(score)
            else:
                cur = {"entity_group": tag, "start": s, "end": t, "scores": [score]}
                groups.append(cur)
        return [{"entity_group": g["entity_group"], "score": sum(g["scores"]) / len(g["scores"]),
                 "word": text[g["start"]:g["end"]], "start": g["start"], "end": g["end"]} for g in groups]
