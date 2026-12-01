"""Seter Guard demo: a CPU Gradio app (Hebrew, Arabic, English) on the fast model, v1.1.2, int8 ONNX.

Detection is server.mask / server.scan from this repo; nothing is reimplemented here. The pasted text is
never logged, written to disk or sent anywhere: it is held in memory for the length of one request.
MIT licence.
"""
import os, sys

# Defaults stay on the pin. Set before `server` is imported (it reads these at import time).
os.environ.setdefault("SETER_MODEL", "shoresh-labs/seter-pii-he-ar-fast@v1.1.2")
os.environ.setdefault("SETER_ONNX_FILE", "onnx/model_quantized.onnx")
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"   # no usage telemetry
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):   # server.py and entities.py: next to this file, or in the repo root
    if p not in sys.path:
        sys.path.append(p)

MAX_CHARS = 20_000

# Invented people, numbers and addresses only.
EXAMPLES = [
    ["שלום, קוראים לי יוסי כהן, הטלפון שלי 054-7812345 והמייל yossi.cohen@example.com. אני גר ברחוב הרצל 12, תל אביב."],
    ["مرحبا، اسمي سامر خليل، رقم هاتفي 0559023417 وبريدي samer.khalil@example.com. أسكن في شارع الجلاء 5، حيفا."],
    ["Hi, this is Dana Levi. Call me on 054-7812345 or write to dana.levi@example.com. I live at 12 Herzl Street, Tel Aviv."],
]


def _server():
    import server   # loads the model on first use
    return server


def redact(text):
    """-> (redacted text, {"text", "entities"} for HighlightedText, rows of [type, start, end]). Never logs `text`."""
    text = text or ""
    if not text.strip():
        return "", {"text": "", "entities": []}, []
    if len(text) > MAX_CHARS:
        import gradio as gr
        raise gr.Error(f"Text is too long for this demo (limit {MAX_CHARS:,} characters).")
    srv = _server()
    try:
        masked, found = srv.mask(text)
    except srv.TextTooLong:
        import gradio as gr
        raise gr.Error("Text is too long for this demo.") from None
    except Exception as e:   # the class name only: the message could quote the text
        print(f"redact failed: {type(e).__name__}", file=sys.stderr)
        import gradio as gr
        raise gr.Error("Something went wrong while redacting. Please try again.") from None
    highlight = {"text": text, "entities": [{"entity": f["type"], "start": f["start"], "end": f["end"]} for f in found]}
    rows = [[f["type"], f["start"], f["end"]] for f in found]
    return masked, highlight, rows


def build_ui():
    import gradio as gr
    with gr.Blocks(title="Seter Guard — PII redaction (HE / AR / EN)", analytics_enabled=False) as demo:
        gr.Markdown("# 🛡️ Seter Guard — PII redaction (HE / AR / EN)\n"
                    "Paste Hebrew, Arabic or English text. Names, phones, emails, IDs and addresses are replaced by tags. "
                    "Seter Fast v1.1.2 (int8 ONNX) runs on this Space's CPU; your text is not logged or stored.")
        box = gr.Textbox(label="Text", lines=6, max_lines=20, rtl=False, placeholder="Paste text here…")
        btn = gr.Button("Redact", variant="primary")
        out = gr.Textbox(label="Redacted text", lines=6, interactive=False, buttons=["copy"])
        hl = gr.HighlightedText(label="Detected spans in the original text", show_legend=True)
        table = gr.Dataframe(headers=["type", "start", "end"], label="Spans (character offsets)", interactive=False)
        gr.Examples(EXAMPLES, inputs=box, label="Examples (names, numbers and addresses are invented)")
        gr.Markdown("*The examples are synthetic: every name, number and address in them is made up.*")
        btn.click(redact, box, [out, hl, table], api_name=False)
    return demo


if __name__ == "__main__":
    _server()   # load the model before the first visitor
    build_ui().queue(max_size=16).launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")),
                                         show_api=False, share=False)
