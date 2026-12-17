"""Command-line interface for one standalone UniG2P ONNX file."""

import argparse
from pathlib import Path
import sys

from unig2p_ort import OverrideRule, UniG2POnnx, load_overrides


def parse_rule(value):
    surface, sep, reading = value.partition("=")
    if not sep or not surface or not reading:
        raise argparse.ArgumentTypeError("Expected a non-empty SURFACE=READING pair")
    return OverrideRule(surface, reading)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--lang", required=True, help="Target language, e.g. ja or en")
    parser.add_argument("--fmt", required=True, help="Output format, e.g. kana_pron or ipa")
    parser.add_argument("--override", action="append", default=[], type=parse_rule, metavar="SURFACE=READING")
    parser.add_argument(
        "--dict",
        dest="dicts",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help="Override dictionary file (.json, .tsv, or .txt); repeatable",
    )
    parser.add_argument("--stdin", action="store_true", help="Read one utterance per line from stdin")
    parser.add_argument("text", nargs="?", help="Omit to read one utterance per line from stdin")
    args = parser.parse_args()
    if args.stdin and args.text is not None:
        parser.error("Provide either TEXT or --stdin, not both")
    for stream in (sys.stdin, sys.stdout):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass
    overrides = []
    for path in args.dicts:
        try:
            overrides.extend(load_overrides(path))
        except (OSError, ValueError) as exc:
            parser.error(f"Failed to load override dictionary {path}: {exc}")
    overrides.extend(args.override)
    try:
        engine = UniG2POnnx.from_file(args.model)
        if args.lang not in engine.langs or args.fmt not in engine.formats:
            parser.error("Unknown control. Languages: " + ", ".join(engine.langs) +
                         ". Formats: " + ", ".join(engine.formats))
        lines = sys.stdin if (args.stdin or args.text is None) else [args.text]
        for i, line in enumerate(lines, start=1):
            text = line.rstrip("\r\n")
            try:
                result = engine.predict(text, args.lang, args.fmt, overrides) if text else ""
            except ValueError as exc:
                parser.error(f"Line {i}: {exc}")
            print(result, flush=True)
    except FileNotFoundError as exc:
        parser.error(f"Missing model file: {exc}")


if __name__ == "__main__":
    main()
