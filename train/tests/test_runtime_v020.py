"""Unit tests for runtime v0.2.0 practicality upgrades (chunking, batch, CLI)."""

from __future__ import annotations

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime" / "python"))

from unig2p_cli import main as cli_main
from unig2p_ort import OverrideRule, UniG2POnnx

SPEC_PATH = ROOT / "spec" / "spec.json"


class StubEngine(UniG2POnnx):
    """Lightweight engine that echoes input while recording encoded requests."""

    def __init__(self) -> None:
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        self.spec = spec
        self.meta = {}
        self.single = None
        self.is_nar = False
        self.norm_form = spec.get("normalization", "NFC")
        enc = spec["encoder"]
        self.enc_byte_offset = int(enc["byte_offset"])
        self.bytes_per_char = int(enc["bytes_per_char"])
        self.enc_max_len = int(enc["max_len"])
        self.langs = dict(enc["langs"])
        self.formats = dict(enc["formats"])
        special = enc["special"]
        self.enc_pad = special["<pad>"]
        self.enc_bos = special["<bos>"]
        self.enc_eos = special["<eos>"]
        self.ovr_start = special["<ovr_start>"]
        self.ovr_sep = special["<ovr_sep>"]
        self.ovr_end = special["<ovr_end>"]
        dec = spec["decoder"]
        dsp = dec["special"]
        self.dec_pad = dsp["<pad>"]
        self.dec_bos = dsp["<bos>"]
        self.dec_eos = dsp["<eos>"]
        self.dec_unk = dsp["<unk>"]
        self.dec_byte_offset = int(dec["byte_fallback_offset"])
        self.id_to_token = list(dec["id_to_token"])
        self.calls: list[tuple[str, object, tuple[OverrideRule, ...]]] = []

    def _echo_with_overrides(self, text: str, overrides):
        if not overrides:
            return text
        rules = sorted(
            [
                OverrideRule(self._norm(r.surface), self._norm(r.reading))
                for r in overrides
                if r.surface
            ],
            key=lambda r: len(r.surface),
            reverse=True,
        )
        out: list[str] = []
        i = 0
        while i < len(text):
            hit = next((r for r in rules if text.startswith(r.surface, i)), None)
            if hit is not None:
                out.append(hit.reading)
                i += len(hit.surface)
            else:
                out.append(text[i])
                i += 1
        return "".join(out)

    def generate_ids(
        self,
        text: str,
        lang: str,
        fmt: str,
        overrides=None,
        max_len: int | None = None,
        repeat_guard: bool = True,
    ) -> list[int]:
        src = self._encode_input(text, lang, fmt, overrides=overrides)
        normalized = self._norm(text)
        self.calls.append((normalized, src, tuple(overrides or ())))
        output = self._echo_with_overrides(normalized, overrides)
        return [ord(ch) for ch in output]

    def _decode_ids(self, ids) -> str:
        return "".join(chr(tid) for tid in ids)


def _slot_cost(engine: StubEngine, text: str, overrides=None) -> int:
    return sum(cost for _, cost, _ in engine._build_chunk_units(text, overrides))


class ChunkingTests(unittest.TestCase):
    def assert_chunks_valid(self, engine: StubEngine) -> None:
        budget = engine.enc_max_len - 4
        for text, src, overrides in engine.calls:
            self.assertLessEqual(_slot_cost(engine, text, overrides), budget)
            self.assertLessEqual(src.shape[1], engine.enc_max_len)

    def test_long_japanese_sentence_chunking(self):
        engine = StubEngine()
        base = "今日は晴れです。明日は雨が降るでしょう。\n"
        text = (base * (500 // len(base) + 1))[:500]
        self.assertEqual(len(text), 500)
        out = engine.predict(text, "ja", "kana_pron")
        self.assertEqual(out, engine._norm(text))
        self.assertGreater(len(engine.calls), 1)
        self.assert_chunks_valid(engine)
        self.assertTrue(engine.calls[0][0].endswith("。"))

    def test_long_english_text_chunking_preserves_spaces(self):
        engine = StubEngine()
        base = "The quick brown fox jumps over the lazy dog. "
        text = (base * (600 // len(base) + 1))[:600]
        self.assertEqual(len(text), 600)
        out = engine.predict(text, "en", "ipa")
        self.assertEqual(out, engine._norm(text))
        self.assertGreater(len(engine.calls), 1)
        self.assert_chunks_valid(engine)

    def test_long_chinese_text_chunking(self):
        engine = StubEngine()
        base = "今天天气很好，我们去公园散步。\n"
        text = (base * (400 // len(base) + 1))[:400]
        self.assertEqual(len(text), 400)
        out = engine.predict(text, "zh", "pinyin")
        self.assertEqual(out, engine._norm(text))
        self.assertGreater(len(engine.calls), 1)
        self.assert_chunks_valid(engine)

    def test_newline_boundary_preferred(self):
        engine = StubEngine()
        text = "a" * 100 + "\n" + "b" * 100
        out = engine.predict(text, "en", "ipa")
        self.assertEqual(out, text)
        self.assertEqual(engine.calls[0][0], "a" * 100)
        self.assertGreater(len(engine.calls), 1)

    def test_override_span_preserved_near_boundary(self):
        engine = StubEngine()
        padding = "あ" * 185
        text = padding + "東京タワー" + "へ行く。" + "い" * 250
        rules = [OverrideRule("東京タワー", "とうきょうたわー")]
        out = engine.predict(text, "ja", "kana_pron", rules)
        expected = padding + "とうきょうたわー" + "へ行く。" + "い" * 250
        self.assertEqual(out, expected)
        self.assertGreater(len(engine.calls), 1)
        self.assert_chunks_valid(engine)

        # Every non-override chunk must not contain a torn piece of the span.
        for chunk, _, _ in engine.calls:
            if "東" in chunk or "京" in chunk:
                self.assertIn("東京タワー", chunk)
        override_chunks = [call for call in engine.calls if "東京タワー" in call[0]]
        self.assertEqual(len(override_chunks), 1)
        values = [row[0] for row in override_chunks[0][1][0].tolist()]
        self.assertEqual(values.count(engine.ovr_start), 1)
        self.assertEqual(values.count(engine.ovr_sep), 1)
        self.assertEqual(values.count(engine.ovr_end), 1)

    def test_short_input_fast_path_unchanged(self):
        engine = StubEngine()
        text = "短い文章です。"
        out = engine.predict(text, "ja", "kana_pron")
        self.assertEqual(out, text)
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(engine.calls[0][0], text)

    def test_korean_ipa_text_segments_compatibility(self):
        engine = StubEngine()
        for text in [" 국가  사람  ", "가" * 401, "가" + " " * 300]:
            out = engine.predict(text, "ko", "ipa")
            self.assertEqual(out, text)
        self.assert_chunks_valid(engine)


class BatchAndEdgeTests(unittest.TestCase):
    def test_predict_batch_order_and_empty_strings(self):
        engine = StubEngine()
        texts = ["", "alpha", "", "beta gamma", "   ", "delta"]
        out = engine.predict_batch(texts, "en", "ipa")
        self.assertEqual(out, ["", "alpha", "", "beta gamma", "   ", "delta"])
        self.assertEqual([call[0] for call in engine.calls], ["alpha", "beta gamma", "   ", "delta"])

    def test_predict_batch_with_overrides(self):
        engine = StubEngine()
        rules = [OverrideRule("cat", "kat")]
        out = engine.predict_batch(["cat", "", "a cat"], "en", "ipa", rules)
        self.assertEqual(out, ["kat", "", "a kat"])

    def test_empty_and_whitespace_only(self):
        engine = StubEngine()
        self.assertEqual(engine.predict("", "en", "ipa"), "")
        self.assertEqual(engine.calls, [])
        self.assertEqual(engine.predict(" \t\n ", "en", "ipa"), " \t\n ")
        long_spaces = " " * 250
        self.assertEqual(engine.predict(long_spaces, "en", "ipa"), long_spaces)

    def test_single_ultra_long_word_hard_split(self):
        engine = StubEngine()
        word = "x" * 250
        out = engine.predict(word, "en", "ipa")
        self.assertEqual(out, word)
        self.assertGreater(len(engine.calls), 1)
        for chunk, src, overrides in engine.calls:
            self.assertLessEqual(len(chunk), engine.enc_max_len - 4)
            self.assertLessEqual(src.shape[1], engine.enc_max_len)


class CliTests(unittest.TestCase):
    def run_cli(self, argv, stdin_text=""):
        engine = StubEngine()
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch("sys.argv", ["unig2p_cli.py", *argv]), \
                mock.patch("sys.stdin", io.StringIO(stdin_text)), \
                redirect_stdout(stdout), redirect_stderr(stderr), \
                mock.patch("unig2p_cli.UniG2POnnx.from_file", return_value=engine):
            cli_main()
        return stdout.getvalue().splitlines(), stderr.getvalue(), engine

    def test_all_spec_languages_work_with_stdin(self):
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        languages = list(spec["encoder"]["langs"])
        self.assertTrue(
            {"ja", "en", "zh", "ko", "es", "pt", "fr", "de", "nl", "vi", "fi", "ro", "sv", "sw", "yue", "is"}.issubset(set(languages)),
        )
        for lang in languages:
            lines, _, _ = self.run_cli(
                ["--model", "fake.onnx", "--lang", lang, "--fmt", "ipa", "--stdin"],
                stdin_text="hello\n\nworld\n",
            )
            self.assertEqual(lines, ["hello", "", "world"], msg=lang)

    def test_positional_text_and_stdin_conflict(self):
        lines, _, _ = self.run_cli(
            ["--model", "fake.onnx", "--lang", "nl", "--fmt", "ipa", "hallo"],
        )
        self.assertEqual(lines, ["hallo"])
        with self.assertRaises(SystemExit):
            self.run_cli(
                ["--model", "fake.onnx", "--lang", "vi", "--fmt", "ipa", "--stdin", "xin chào"],
                stdin_text="",
            )


if __name__ == "__main__":
    unittest.main()
