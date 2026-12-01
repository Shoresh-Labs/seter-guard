"""seter-guard redact: batch redaction of JSONL, CSV, a folder of .txt files, or stdin.

    python cli.py redact --in data.jsonl --out data.redacted.jsonl
    python cli.py redact --in data.csv --column text --out data.redacted.csv
    python cli.py redact --in ./texts --out ./texts-redacted
    python cli.py redact --in - --out -

Detection is server.py's (windowing, _trim, the IL checks, SETER_ENTITY_PRESET): this file only reads and
writes files. Records are processed one at a time, nothing leaves the machine, progress goes to stderr and
never to stdout. A record that cannot be redacted is never written out unredacted: it is skipped, named on
stderr (and in --report), and the exit code is 1 at the end.
"""
import argparse, csv, json, os, sys
from pathlib import Path

FAST_MODEL = "shoresh-labs/seter-pii-he-ar-fast@v1.1.2"   # int8 file corrected in v1.1.2; do not use v1.1.1's
LARGE_MODEL = "shoresh-labs/seter-pii-he-ar@v1.2"
ONNX_FILE = "onnx/model_quantized.onnx"
EXT = {".jsonl": "jsonl", ".ndjson": "jsonl", ".csv": "csv", ".txt": "txt"}


class CliError(Exception):
    """A problem that stops the run; shown without a traceback, exit code 2."""


class RecordError(Exception):
    """One record that cannot be redacted; it is skipped (or stops the run with --fail-fast)."""


def build_parser():
    p = argparse.ArgumentParser(prog="seter-guard", description="Seter Guard batch tools")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("redact", help="redact JSONL, CSV, a folder of .txt files, or stdin",
                       description="Writes a redacted copy in the same format. Everything runs on this machine.")
    r.add_argument("--in", dest="inp", help="input file, folder of .txt files, or - for stdin (default: stdin when it is not a terminal)")
    r.add_argument("--out", help="output file or folder, or - for stdout (default: stdout when input is stdin or stdout is a pipe)")
    r.add_argument("--format", choices=("jsonl", "csv", "txt"), help="input format (default: from the extension; stdin: sniffed, jsonl or txt)")
    r.add_argument("--field", default="text", help="JSONL: the field to redact (default: text)")
    r.add_argument("--column", default="text", help="CSV: the column to redact (default: text)")
    r.add_argument("--delimiter", default=",", help="CSV: field delimiter (default: ,)")
    r.add_argument("--id-field", help="JSONL: a field copied into --report as the record's id")
    r.add_argument("--recursive", action="store_true", help="folder: also read .txt files in sub-folders (the layout is kept)")
    r.add_argument("--report", help="write a JSON report (per record: entities and kept, as /v1/redact). It holds the ORIGINAL offsets, "
                                    "and with --id-field ids: treat it as sensitive")
    r.add_argument("--model", help=f"fast (default: {FAST_MODEL}, int8 ONNX), large ({LARGE_MODEL}), or a repo@version / folder. "
                                   "Without it SETER_MODEL is honoured when set")
    r.add_argument("--backend", choices=("auto", "onnx", "transformers"), default="auto",
                   help="auto: ONNX for the default fast model or when SETER_ONNX_FILE is set, transformers otherwise")
    r.add_argument("--decoder", help="none (default, strict masking) or default / cleanup (account clean-up). Also SETER_DECODER")
    r.add_argument("--entity-preset", help="default or strict-ids. Also SETER_ENTITY_PRESET")
    r.add_argument("--fail-fast", action="store_true", help="stop at the first record that cannot be redacted")
    r.add_argument("--progress-every", type=int, default=100, metavar="N", help="progress on stderr every N records (0: off; default 100)")
    r.add_argument("-q", "--quiet", action="store_true", help="no progress and no summary on stderr")
    return p


def plan_engine(args, environ):
    """Settings for server.py as environment variables, from the flags and the environment (flags win).
    Raises CliError for a value the server would refuse."""
    from onnx_ner import parse_decoder
    try:
        decoder = parse_decoder(args.decoder if args.decoder is not None else environ.get("SETER_DECODER"))
    except ValueError as e:
        raise CliError(str(e))
    preset = (args.entity_preset if args.entity_preset is not None else environ.get("SETER_ENTITY_PRESET", "")).strip().lower() or "default"
    from entities import PRESETS
    if preset not in PRESETS:
        raise CliError(f"entity preset {preset!r}: use one of {', '.join(PRESETS)}")
    model = args.model
    if model in (None, "fast", "large"):
        explicit = {"fast": FAST_MODEL, "large": LARGE_MODEL}.get(model)
        model = explicit or environ.get("SETER_MODEL", "").strip() or FAST_MODEL   # SETER_BAKED_MODEL images set SETER_MODEL
    onnx = environ.get("SETER_ONNX_FILE", "").strip()
    if args.backend == "onnx":
        onnx = onnx or ONNX_FILE
    elif args.backend == "transformers":
        onnx = ""
    elif not onnx and model == FAST_MODEL and args.model != "large":
        onnx = ONNX_FILE
    if decoder == "default" and onnx:
        import entities
        if not hasattr(entities, "ACCOUNT_BIAS"):
            raise CliError("--decoder default needs entities.py 1.1.0 or newer (ACCOUNT_BIAS), which arrives with the SETER_DECODER change (#17)")
    env = {"SETER_MODEL": model, "SETER_ONNX_FILE": onnx, "SETER_DECODER": decoder, "SETER_ENTITY_PRESET": preset}
    return env


def _load_server(env):
    """Import server.py (this loads the model) with `env` applied. Tests replace this."""
    os.environ.update(env)
    import server
    if env["SETER_DECODER"] == "default" and not env["SETER_ONNX_FILE"] and getattr(server, "DECODER", "none") not in ("default", "cleanup"):
        raise CliError("--decoder default on the transformers backend needs the SETER_DECODER change (#17); use the ONNX backend or drop the flag")
    return server


class Run:
    """The state of one run: the engine, the report, the counts and the progress line."""

    def __init__(self, server, args, report):
        self.server, self.args, self.report = server, args, report
        self.done = self.failed = 0
        self.first_report = True

    def redact(self, text, source):
        """(redacted text, report entry) or RecordError."""
        try:
            to_mask, kept = self.server.scan(text)
        except self.server.TextTooLong as e:
            raise RecordError(str(e))
        masked, found = self.server._render(text, to_mask)
        kept_out = [{"type": s[2], "start": s[0], "end": s[1], "reason": self.server.release_reason(text, s[0], s[1], s)} for s in kept]
        return masked, {**source, "entities": found, "kept": kept_out}

    def log(self, entry):
        if self.report:
            self.report.write(("" if self.first_report else ",\n") + json.dumps(entry, ensure_ascii=False))
            self.first_report = False

    def ok(self, entry):
        self.done += 1
        self.log(entry)
        every = self.args.progress_every
        if not self.args.quiet and every > 0 and self.done % every == 0:
            print(f"seter-guard: {self.done} records done", file=sys.stderr, flush=True)

    def skip(self, source, error):
        self.failed += 1
        where = ", ".join(f"{k} {v}" for k, v in source.items())
        print(f"seter-guard: skipped ({where}): {error}", file=sys.stderr, flush=True)
        self.log({**source, "error": str(error)})
        if self.args.fail_fast:
            raise CliError(f"stopped at the first failed record ({where}): {error}")


def _jsonl(run, lines, out, label):
    args = run.args
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        src = {"source": label, "line": n}
        try:
            try:
                obj = json.loads(line)
            except ValueError as e:
                raise RecordError(f"not valid JSON ({e})")
            if not isinstance(obj, dict):
                raise RecordError("not a JSON object")
            if args.id_field and args.id_field in obj:
                src["id"] = obj[args.id_field]
            if args.field not in obj:
                raise RecordError(f"no field {args.field!r}")
            if not isinstance(obj[args.field], str):
                raise RecordError(f"field {args.field!r} is not a string")
            obj[args.field], entry = run.redact(obj[args.field], src)
        except RecordError as e:
            run.skip(src, e)
            continue
        out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        run.ok(entry)


def _csv(run, fh, out, label):
    args = run.args
    reader = csv.reader(fh, delimiter=args.delimiter)
    header = next(reader, None)
    if header is None:
        return
    if args.column not in header:
        raise CliError(f"{label}: no column {args.column!r} (columns: {', '.join(header)})")
    idx = header.index(args.column)
    writer = csv.writer(out, delimiter=args.delimiter, lineterminator="\n")
    writer.writerow(header)
    for row in reader:
        src = {"source": label, "row": reader.line_num}
        try:
            if idx >= len(row):
                raise RecordError(f"row has {len(row)} columns, no {args.column!r}")
            row[idx], entry = run.redact(row[idx], src)
        except RecordError as e:
            run.skip(src, e)
            continue
        writer.writerow(row)
        run.ok(entry)


def _txt_files(root, recursive):
    return sorted(root.rglob("*.txt") if recursive else root.glob("*.txt"))


def _folder(run, root, out_root):
    if out_root.resolve() == root.resolve():
        raise CliError("--out must be a different folder from --in")
    files = [f for f in _txt_files(root, run.args.recursive) if f.is_file()]
    if not files:
        raise CliError(f"{root}: no .txt files" + ("" if run.args.recursive else " (use --recursive for sub-folders)"))
    out_root.mkdir(parents=True, exist_ok=True)
    for f in files:
        src = {"source": str(f)}
        try:
            try:
                text = f.read_text(encoding="utf-8")
            except UnicodeDecodeError as e:
                raise RecordError(f"not UTF-8 text ({e})")
            masked, entry = run.redact(text, src)
        except RecordError as e:
            run.skip(src, e)
            continue
        dest = out_root / f.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(masked, encoding="utf-8")
        run.ok(entry)


def _sniff(first):
    """jsonl when the first non-blank line is a JSON object, otherwise plain text."""
    try:
        return "jsonl" if isinstance(json.loads(first), dict) else "txt"
    except ValueError:
        return "txt"


def _open_report(path):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # it holds original offsets: owner only
    fh = os.fdopen(fd, "w", encoding="utf-8")
    fh.write('{"version": 1, "records": [\n')
    return fh


def _close_report(fh):
    fh.write("\n]}\n")
    fh.close()


def cmd_redact(args):
    stdin_given = args.inp == "-" or (args.inp is None and not sys.stdin.isatty())
    if args.inp is None and not stdin_given:
        raise CliError("no input: use --in PATH, or pipe text in (--in -)")
    to_stdout = args.out == "-" or (args.out is None and (stdin_given or not sys.stdout.isatty()))
    if args.out is None and not to_stdout:
        raise CliError("no output: use --out PATH (or - for stdout)")
    root = None
    if not stdin_given:
        root = Path(args.inp)
        if not root.exists():
            raise CliError(f"input not found: {root}")
        if not root.is_dir() and args.out and args.out != "-" and Path(args.out).resolve() == root.resolve():
            raise CliError("--out must not be the input file")
    if root is not None and root.is_dir():
        if to_stdout:
            raise CliError("a folder needs --out FOLDER (not stdout)")
        if args.format not in (None, "txt"):
            raise CliError("a folder holds .txt files; --format must be txt")
    env = plan_engine(args, os.environ)          # validates the flags before the slow model load
    report = _open_report(args.report) if args.report else None
    try:
        server = _load_server(env)
        run = Run(server, args, report)
        fmt = args.format or ("txt" if root is not None and root.is_dir() else EXT.get(root.suffix.lower()) if root is not None else None)
        if root is not None and root.is_dir():
            _folder(run, root, Path(args.out))
        else:
            out = sys.stdout if to_stdout else open(args.out, "w", encoding="utf-8", newline="")
            if hasattr(out, "reconfigure"):
                out.reconfigure(encoding="utf-8")
            try:
                if stdin_given:
                    stream, label = sys.stdin, "-"
                    if hasattr(stream, "reconfigure"):
                        stream.reconfigure(encoding="utf-8")
                else:
                    stream, label = open(root, "r", encoding="utf-8-sig", newline=""), str(root)
                try:
                    _stream(run, args, fmt, stream, out, label, stdin_given)
                finally:
                    if not stdin_given:
                        stream.close()
            finally:
                if not to_stdout:
                    out.close()
                else:
                    out.flush()
    finally:
        if report:
            _close_report(report)
    if not args.quiet:
        print(f"seter-guard: {run.done} redacted, {run.failed} skipped", file=sys.stderr, flush=True)
    return 1 if run.failed else 0


def _stream(run, args, fmt, stream, out, label, is_stdin):
    if fmt is None:
        if not is_stdin:
            raise CliError(f"{label}: unknown extension; use --format jsonl|csv|txt")
        first = ""
        while True:
            line = stream.readline()
            if not line or line.strip():
                first = line
                break
        fmt = _sniff(first) if first else "txt"
        if fmt == "jsonl":
            import itertools
            stream = itertools.chain([first], stream)
        else:
            stream = iter([first + stream.read()])
            fmt = "txt-text"
    if fmt == "jsonl":
        _jsonl(run, stream, out, label)
    elif fmt == "csv":
        _csv(run, stream, out, label)
    else:                                         # one text, redacted whole (long texts are windowed by the server)
        text = next(stream) if fmt == "txt-text" else stream.read()
        src = {"source": label}
        try:
            masked, entry = run.redact(text, src)
        except RecordError as e:
            run.skip(src, e)
            return
        out.write(masked)
        run.ok(entry)


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return cmd_redact(args)
    except CliError as e:
        print(f"seter-guard: error: {e}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 1


if __name__ == "__main__":
    sys.exit(main())
