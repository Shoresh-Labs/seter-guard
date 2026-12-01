"""Tests for cli.py. Synthetic text only; the engine is a stand-in, so none of this depends on model output."""
import io, json, re
from types import SimpleNamespace

import pytest
import cli

NAME, PHONE, ORDER = "Dana Levi", "054-7812345", "הזמנה 2291847"
SECRET = re.compile(r"Dana Levi|054-7812345")


class TooLong(Exception):
    pass


def _fake_server():
    def scan(text):
        if "TOOLONG" in text:
            raise TooLong("text is 99999 tokens; the limit is SETER_MAX_TOKENS=16000")
        return sorted((m.start(), m.end(), "PERSON" if m.group() == NAME else "PHONE") for m in SECRET.finditer(text)), []

    def render(text, to_mask):
        out, pos, found = [], 0, []
        for a, b, t in to_mask:
            out += [text[pos:a], f"[{t}]"]
            found.append({"type": t, "start": a, "end": b})
            pos = b
        return "".join(out + [text[pos:]]), found
    return SimpleNamespace(scan=scan, _render=render, release_reason=lambda *a: "il_id_check", TextTooLong=TooLong)


@pytest.fixture(autouse=True)
def engine(monkeypatch):
    plans = []
    monkeypatch.setattr(cli, "_load_server", lambda env: plans.append(env) or _fake_server())
    for v in ("SETER_MODEL", "SETER_ONNX_FILE", "SETER_DECODER", "SETER_ENTITY_PRESET"):
        monkeypatch.delenv(v, raising=False)
    return plans


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def test_jsonl_custom_field(tmp_path, capsys):
    src, dst = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    src.write_text("\n".join(json.dumps({"id": i, "body": f"{NAME} {PHONE} {ORDER}", "text": NAME}, ensure_ascii=False) for i in (1, 2)) + "\n", encoding="utf-8")
    assert cli.main(["redact", "--in", str(src), "--out", str(dst), "--field", "body"]) == 0
    rows = read_jsonl(dst)
    assert [r["id"] for r in rows] == [1, 2]
    assert rows[0]["body"] == f"[PERSON] [PHONE] {ORDER}" and rows[0]["text"] == NAME   # only the chosen field changes


def test_csv_custom_column_with_quoted_commas(tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    src.write_text(f'id,note,who\n1,"hi, {NAME}, call {PHONE}","a ""b"", c"\n', encoding="utf-8")
    assert cli.main(["redact", "--in", str(src), "--out", str(dst), "--column", "note"]) == 0
    import csv
    rows = list(csv.reader(dst.open(encoding="utf-8", newline="")))
    assert rows[0] == ["id", "note", "who"]
    assert rows[1] == ["1", "hi, [PERSON], call [PHONE]", 'a "b", c']
    assert '"hi, [PERSON], call [PHONE]"' in dst.read_text(encoding="utf-8")   # still quoted


def test_folder_of_txt_files(tmp_path):
    src, dst = tmp_path / "texts", tmp_path / "texts-redacted"
    src.mkdir()
    (src / "a.txt").write_text(f"{NAME}\n{ORDER}", encoding="utf-8")
    (src / "b.txt").write_text("nothing here", encoding="utf-8")
    (src / "skip.md").write_text(NAME, encoding="utf-8")
    assert cli.main(["redact", "--in", str(src), "--out", str(dst)]) == 0
    assert sorted(p.name for p in dst.iterdir()) == ["a.txt", "b.txt"]
    assert (dst / "a.txt").read_text(encoding="utf-8") == f"[PERSON]\n{ORDER}"


def test_stdin_to_stdout_jsonl_and_text_and_progress_stays_off_stdout(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"text": f"{NAME} {PHONE}"}) + "\n" + json.dumps({"text": "ok"}) + "\n"))
    assert cli.main(["redact", "--in", "-", "--out", "-", "--progress-every", "1"]) == 0
    cap = capsys.readouterr()
    assert [json.loads(l)["text"] for l in cap.out.splitlines()] == ["[PERSON] [PHONE]", "ok"]   # stdout: data only
    assert "seter-guard:" in cap.err and "seter-guard" not in cap.out
    monkeypatch.setattr("sys.stdin", io.StringIO(f"call {NAME} at {PHONE}\nsecond line"))
    assert cli.main(["redact", "--in", "-", "--out", "-", "-q"]) == 0
    assert capsys.readouterr().out == "call [PERSON] at [PHONE]\nsecond line"


def test_report_is_written_when_asked(tmp_path):
    src, rep = tmp_path / "in.jsonl", tmp_path / "report.json"
    src.write_text(json.dumps({"id": "r1", "text": f"{NAME} {PHONE}"}) + "\n", encoding="utf-8")
    assert cli.main(["redact", "--in", str(src), "--out", str(tmp_path / "o.jsonl"), "--report", str(rep), "--id-field", "id", "-q"]) == 0
    rec = json.loads(rep.read_text(encoding="utf-8"))["records"][0]
    assert rec["source"] == str(src) and rec["line"] == 1 and rec["id"] == "r1"
    assert rec["entities"] == [{"type": "PERSON", "start": 0, "end": 9}, {"type": "PHONE", "start": 10, "end": 21}] and rec["kept"] == []
    assert (rep.stat().st_mode & 0o077) == 0
    assert not (tmp_path / "nope.json").exists()


def test_bad_line_is_named_skipped_and_never_written_unredacted(tmp_path, capsys):
    src, dst = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    src.write_text(f'{{"text": "{NAME}"}}\n{{not json\n{{"other": "{NAME}"}}\n{{"text": "TOOLONG {NAME}"}}\n{{"text": "fine"}}\n', encoding="utf-8")
    assert cli.main(["redact", "--in", str(src), "--out", str(dst)]) == 1      # went on, and says so
    err = capsys.readouterr().err
    assert "line 2" in err and "not valid JSON" in err and "line 3" in err and "no field 'text'" in err and "line 4" in err
    assert [r["text"] for r in read_jsonl(dst)] == ["[PERSON]", "fine"]
    assert NAME not in dst.read_text(encoding="utf-8")
    assert cli.main(["redact", "--in", str(src), "--out", str(dst), "--fail-fast", "-q"]) == 2


def test_missing_column_and_missing_input_fail_clearly(tmp_path, capsys):
    src = tmp_path / "in.csv"
    src.write_text("id,note\n1,x\n", encoding="utf-8")
    assert cli.main(["redact", "--in", str(src), "--out", str(tmp_path / "o.csv")]) == 2
    assert "no column 'text'" in capsys.readouterr().err
    assert cli.main(["redact", "--in", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "o")]) == 2
    assert "input not found" in capsys.readouterr().err
    assert cli.main(["redact", "--in", str(tmp_path), "--out", str(tmp_path / "o")]) == 2     # a folder with no .txt files
    assert ".txt" in capsys.readouterr().err


# ---- model, decoder and preset: what is handed to server.py ----

def test_defaults_are_fast_v112_onnx_strict_decoder(engine, tmp_path):
    src = tmp_path / "in.txt"
    src.write_text("x", encoding="utf-8")
    assert cli.main(["redact", "--in", str(src), "--out", str(tmp_path / "o.txt"), "-q"]) == 0
    assert engine[0] == {"SETER_MODEL": "shoresh-labs/seter-pii-he-ar-fast@v1.1.2", "SETER_ONNX_FILE": "onnx/model_quantized.onnx",
                         "SETER_DECODER": "none", "SETER_ENTITY_PRESET": "default"}


def plan(*argv, env=None):
    return cli.plan_engine(cli.build_parser().parse_args(["redact", *argv]), env or {})


def test_model_large_and_baked_model():
    large = plan("--model", "large")
    assert large["SETER_MODEL"] == "shoresh-labs/seter-pii-he-ar@v1.2" and large["SETER_ONNX_FILE"] == ""
    baked = plan(env={"SETER_MODEL": "shoresh-labs/seter-pii-he-ar-fast@v1.1.1"})      # the Docker image: its own weights, no download
    assert baked["SETER_MODEL"].endswith("@v1.1.1") and baked["SETER_ONNX_FILE"] == ""
    assert plan("--backend", "onnx", env={"SETER_MODEL": "some/model@v1"})["SETER_ONNX_FILE"] == "onnx/model_quantized.onnx"
    assert plan("--model", "fast", env={"SETER_MODEL": "x/y@z"})["SETER_MODEL"].endswith("fast@v1.1.2")


def test_decoder_none_is_default_and_default_cleanup_are_accepted(monkeypatch):
    import entities
    monkeypatch.setattr(entities, "ACCOUNT_BIAS", 1.0, raising=False)
    assert plan()["SETER_DECODER"] == "none"
    assert plan("--decoder", "none")["SETER_DECODER"] == "none"
    assert plan("--decoder", "default")["SETER_DECODER"] == "default"
    assert plan("--decoder", "cleanup")["SETER_DECODER"] == "default"
    assert plan(env={"SETER_DECODER": "cleanup"})["SETER_DECODER"] == "default"
    assert plan("--decoder", "none", env={"SETER_DECODER": "default"})["SETER_DECODER"] == "none"   # the flag wins
    with pytest.raises(cli.CliError):
        plan("--decoder", "strict-ids")


def test_decoder_default_without_account_bias_fails_clearly(monkeypatch):
    import entities
    monkeypatch.delattr(entities, "ACCOUNT_BIAS", raising=False)
    with pytest.raises(cli.CliError, match="ACCOUNT_BIAS"):
        plan("--decoder", "default")


def test_entity_preset_flag_and_env():
    assert plan()["SETER_ENTITY_PRESET"] == "default"
    assert plan(env={"SETER_ENTITY_PRESET": "strict-ids"})["SETER_ENTITY_PRESET"] == "strict-ids"
    assert plan("--entity-preset", "default", env={"SETER_ENTITY_PRESET": "strict-ids"})["SETER_ENTITY_PRESET"] == "default"
    with pytest.raises(cli.CliError):
        plan("--entity-preset", "cleanup")
