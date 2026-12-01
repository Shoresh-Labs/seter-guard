---
title: Seter Guard — PII redaction (HE / AR / EN)
emoji: 🛡️
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.17.3
app_file: app.py
pinned: false
license: mit
short_description: Paste Hebrew, Arabic or English text; redact names, phones, IDs and addresses locally on CPU.
models:
- shoresh-labs/seter-pii-he-ar-fast
---

# Seter Guard — PII redaction demo

Paste Hebrew, Arabic or English text and get it back with names, phones, emails, IDs and addresses replaced by
`[PERSON]`, `[PHONE]`, `[EMAIL]`, `[ID]`, `[ADDRESS]`, plus the same spans highlighted in the original with their
type and character offsets.

This is a demo of the recommended default model, **Seter Fast v1.1.2** (`shoresh-labs/seter-pii-he-ar-fast`,
revision `v1.1.2`, int8 ONNX file `onnx/model_quantized.onnx`). It runs on **CPU only**. Detection is
`server.mask` from [Seter Guard](https://github.com/Shoresh-Labs/seter-guard); this app only adds the UI.

## Privacy

- Your text stays on this Space's CPU. It is not sent to any other service.
- Input text is not logged, saved to disk or used for analytics. Gradio analytics are switched off
  (`analytics_enabled=False`, `GRADIO_ANALYTICS_ENABLED=False`), the API page is hidden, and the app never prints
  what you paste. Errors are logged by exception class only.
- The model is public: no `HF_TOKEN` or other secret is needed or stored.

The three examples are **synthetic**: every name, number and address in them is invented.

## Files and settings

`app.py` imports `server.py` and `entities.py` from the Seter Guard repository root. Deploy the whole repo, or copy
those two files next to `app.py`.

Optional environment overrides (the defaults stay on the pin): `SETER_MODEL` (default
`shoresh-labs/seter-pii-he-ar-fast@v1.1.2`), `SETER_ONNX_FILE` (default `onnx/model_quantized.onnx`). Run locally:
`pip install -r space/requirements.txt && python space/app.py`.

MIT licence.
