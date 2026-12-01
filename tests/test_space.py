"""The Gradio demo's redact function, with the model stubbed: synthetic text only, no Hub download."""
import os, sys, types

import pytest

pytest.importorskip("gradio")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "space"))
import app  # noqa: E402  (importing it does not load the model)


class FakeServer(types.SimpleNamespace):
    class TextTooLong(Exception):
        pass


def fake_server(needles):
    def mask(text):
        out, pos, found = [], 0, []
        hits = sorted((text.find(n), n, t) for n, t in needles.items() if n in text)
        for a, n, t in hits:
            out += [text[pos:a], f"[{t}]"]
            found.append({"type": t, "start": a, "end": a + len(n)})
            pos = a + len(n)
        out.append(text[pos:])
        return "".join(out), found
    return FakeServer(mask=mask)


@pytest.fixture
def stub(monkeypatch):
    srv = fake_server({"יוסי כהן": "PERSON", "054-7812345": "PHONE", "Dana Levi": "PERSON", "dana.levi@example.com": "EMAIL"})
    monkeypatch.setattr(app, "_server", lambda: srv)


def test_tagged_output_and_spans(stub):
    text = "Dana Levi: 054-7812345, dana.levi@example.com"
    masked, hl, rows = app.redact(text)
    assert masked == "[PERSON]: [PHONE], [EMAIL]"
    assert rows == [["PERSON", 0, 9], ["PHONE", 11, 22], ["EMAIL", 24, 45]]
    assert hl["text"] == text and [e["entity"] for e in hl["entities"]] == ["PERSON", "PHONE", "EMAIL"]
    assert all(text[e["start"]:e["end"]] for e in hl["entities"])


def test_hebrew_synthetic(stub):
    masked, _hl, rows = app.redact("קוראים לי יוסי כהן, הטלפון 054-7812345")
    assert masked == "קוראים לי [PERSON], הטלפון [PHONE]" and [r[0] for r in rows] == ["PERSON", "PHONE"]


def test_empty_text_does_not_load_the_model(monkeypatch):
    monkeypatch.setattr(app, "_server", lambda: pytest.fail("model loaded for empty input"))
    assert app.redact("  ") == ("", {"text": "", "entities": []}, [])


def test_errors_never_echo_the_text(monkeypatch, capsys):
    def boom(_t):
        raise RuntimeError("could not read: Dana Levi 054-7812345")
    monkeypatch.setattr(app, "_server", lambda: FakeServer(mask=boom))
    with pytest.raises(Exception) as e:
        app.redact("Dana Levi 054-7812345")
    cap = capsys.readouterr()
    seen = str(e.value) + cap.err + cap.out
    assert "Dana" not in seen and "054" not in seen


def test_examples_are_invented_and_ui_builds():
    assert len(app.EXAMPLES) == 3
    assert any("example.com" in e[0] for e in app.EXAMPLES)
    app.build_ui()


def test_pin_defaults():
    if "SETER_MODEL" not in os.environ.get("_SETER_TEST_PRESET", ""):
        assert os.environ["SETER_MODEL"] == "shoresh-labs/seter-pii-he-ar-fast@v1.1.2"
        assert os.environ["SETER_ONNX_FILE"] == "onnx/model_quantized.onnx"
    assert os.environ["GRADIO_ANALYTICS_ENABLED"] == "False"
