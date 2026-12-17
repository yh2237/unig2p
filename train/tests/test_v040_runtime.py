"""Unit tests for runtime v0.4.0 usability upgrades (overrides, batching, streaming)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime" / "python"))

from unig2p_cli import main as cli_main
from unig2p_ort import OverrideRule, UniG2POnnx, load_overrides

SPEC_PATH = ROOT / "spec" / "spec.json"


def _init_engine_attrs(engine: UniG2POnnx, meta: dict, is_nar: bool) -> None:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    engine.spec = spec
    engine.meta = meta
    engine.single = None
    engine.is_nar = is_nar
    engine.norm_form = spec.get("normalization", "NFC")
    enc = spec["encoder"]
    engine.enc_byte_offset = int(enc["byte_offset"])
    engine.bytes_per_char = int(enc["bytes_per_char"])
    engine.enc_max_len = int(enc["max_len"])
    engine.langs = dict(enc["langs"])
    engine.formats = dict(enc["formats"])
    special = enc["special"]
    engine.enc_pad = special["<pad>"]
    engine.enc_bos = special["<bos>"]
    engine.enc_eos = special["<eos>"]
    engine.ovr_start = special["<ovr_start>"]
    engine.ovr_sep = special["<ovr_sep>"]
    engine.ovr_end = special["<ovr_end>"]
    dec = spec["decoder"]
    dsp = dec["special"]
    engine.dec_pad = dsp["<pad>"]
    engine.dec_bos = dsp["<bos>"]
    engine.dec_eos = dsp["<eos>"]
    engine.dec_unk = dsp["<unk>"]
    engine.dec_byte_offset = int(dec["byte_fallback_offset"])
    engine.id_to_token = list(dec["id_to_token"])


class EchoEngine(UniG2POnnx):
    """Lightweight engine that echoes normalized input with overrides applied."""

    def __init__(self) -> None:
        _init_engine_attrs(self, {}, False)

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
        output = self._echo_with_overrides(self._norm(text), overrides)
        return [ord(ch) for ch in output]

    def _decode_ids(self, ids) -> str:
        return "".join(chr(tid) for tid in ids)


class FakeNarSession:
    """Deterministic batched CTC session that records every input tensor."""

    def __init__(
        self,
        upsample: int,
        enc_byte_offset: int,
        enc_eos: int,
        dec_byte_offset: int,
        dec_eos: int,
    ) -> None:
        self.upsample = upsample
        self.enc_byte_offset = enc_byte_offset
        self.enc_eos = enc_eos
        self.dec_byte_offset = dec_byte_offset
        self.dec_eos = dec_eos
        self.inputs: list[np.ndarray] = []

    def run(self, output_names, feeds):
        if output_names != ["ctc_ids"]:
            raise AssertionError(f"Unexpected outputs: {output_names}")
        src = np.asarray(feeds["src_bytes"])
        self.inputs.append(src.copy())
        batch, seq_len, _ = src.shape
        out = np.zeros((batch, (seq_len - 3) * self.upsample), dtype=np.int64)
        for row in range(batch):
            for slot in range(seq_len - 3):
                value = int(src[row, 3 + slot, 0])
                if value == 0:
                    token = self.dec_byte_offset + ord("@")
                elif value == self.enc_eos:
                    token = self.dec_eos
                elif value >= self.enc_byte_offset:
                    token = self.dec_byte_offset + (value - self.enc_byte_offset)
                else:
                    token = self.dec_byte_offset + ord("?")
                out[row, slot * self.upsample] = token
        return [out]


class FakeNarEngine(UniG2POnnx):
    def __init__(self, *, upsample: int = 4, batched: bool = True, include_upsample: bool = True) -> None:
        meta = {"arch": "nar_ctc"}
        if include_upsample:
            meta["nar_config"] = {"upsample": upsample}
        if batched:
            meta["batched_nar"] = True
        _init_engine_attrs(self, meta, True)
        self.single = FakeNarSession(
            upsample,
            self.enc_byte_offset,
            self.enc_eos,
            self.dec_byte_offset,
            self.dec_eos,
        )


class LoadOverridesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_json_dict(self):
        path = self.dir / "dict.json"
        path.write_text(
            json.dumps({"東京": "とうきょう", "大阪": "おおさか"}, ensure_ascii=False),
            encoding="utf-8",
        )
        self.assertEqual(
            load_overrides(path),
            [OverrideRule("東京", "とうきょう"), OverrideRule("大阪", "おおさか")],
        )

    def test_json_list(self):
        path = self.dir / "dict.json"
        path.write_text(
            json.dumps(
                [
                    {"surface": "ABC", "reading": "a b c"},
                    {"surface": "VIP", "reading": "v i p"},
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.assertEqual(
            load_overrides(path),
            [OverrideRule("ABC", "a b c"), OverrideRule("VIP", "v i p")],
        )

    def test_tsv_and_equals_with_comments_and_blanks(self):
        path = self.dir / "dict.tsv"
        path.write_text(
            "# comment line\n\n東京\tとうきょう\n  大阪 = おおさか  \n"
            "   # indented comment\nNew York\tニューヨーク\n",
            encoding="utf-8",
        )
        self.assertEqual(
            load_overrides(path),
            [
                OverrideRule("東京", "とうきょう"),
                OverrideRule("大阪", "おおさか"),
                OverrideRule("New York", "ニューヨーク"),
            ],
        )

    def test_txt_equals_default(self):
        path = self.dir / "dict.txt"
        path.write_text("cat=kat\ndog=dawg\n", encoding="utf-8")
        self.assertEqual(
            load_overrides(path),
            [OverrideRule("cat", "kat"), OverrideRule("dog", "dawg")],
        )

    def test_missing_file_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            load_overrides(self.dir / "missing.tsv")

    def test_invalid_content_raises_value_error(self):
        bad_json = self.dir / "bad.json"
        bad_json.write_text("[1, 2, 3]", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_overrides(bad_json)
        bad_line = self.dir / "bad.tsv"
        bad_line.write_text("no separator here\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_overrides(bad_line)


class CliDictTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def run_cli(self, argv, stdin_text=""):
        engine = EchoEngine()
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch("sys.argv", ["unig2p_cli.py", *argv]), \
                mock.patch("sys.stdin", io.StringIO(stdin_text)), \
                redirect_stdout(stdout), redirect_stderr(stderr), \
                mock.patch("unig2p_cli.UniG2POnnx.from_file", return_value=engine):
            cli_main()
        return stdout.getvalue().splitlines(), stderr.getvalue()

    def test_dict_files_and_cli_override_combine(self):
        tsv = self.dir / "rules.tsv"
        tsv.write_text("# comment\ncat\tkat\n", encoding="utf-8")
        js = self.dir / "rules.json"
        js.write_text(json.dumps({"dog": "dawg"}), encoding="utf-8")
        lines, stderr = self.run_cli(
            [
                "--model", "fake.onnx",
                "--lang", "en",
                "--fmt", "ipa",
                "--dict", str(tsv),
                "--dict", str(js),
                "--override", "bird=berd",
                "cat dog bird",
            ]
        )
        self.assertEqual(stderr, "")
        self.assertEqual(lines, ["kat dawg berd"])

    def test_dict_works_with_stdin_multiple_lines(self):
        dct = self.dir / "rules.txt"
        dct.write_text("hello=helo\n", encoding="utf-8")
        lines, _ = self.run_cli(
            ["--model", "fake.onnx", "--lang", "en", "--fmt", "ipa", "--dict", str(dct), "--stdin"],
            stdin_text="hello world\n\nhello again\n",
        )
        self.assertEqual(lines, ["helo world", "", "helo again"])

    def test_missing_dict_file_errors(self):
        with self.assertRaises(SystemExit):
            self.run_cli(
                [
                    "--model", "fake.onnx", "--lang", "en", "--fmt", "ipa",
                    "--dict", str(self.dir / "missing.tsv"), "hello",
                ]
            )


class PredictStreamTests(unittest.TestCase):
    def test_empty_input_yields_nothing(self):
        engine = EchoEngine()
        stream = engine.predict_stream("", "en", "ipa")
        with self.assertRaises(StopIteration):
            next(stream)

    def test_japanese_multi_sentence_and_multiline(self):
        engine = EchoEngine()
        text = "今日は晴れです。明日は雨が降るでしょう。\n明後日は雪です。"
        parts = list(engine.predict_stream(text, "ja", "kana_pron"))
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0], "今日は晴れです。")
        self.assertEqual(" ".join(part.strip() for part in parts), (
            "今日は晴れです。 明日は雨が降るでしょう。 明後日は雪です。"
        ))
        self.assertEqual("".join(parts), engine.predict(text, "ja", "kana_pron"))

    def test_english_multi_sentence_and_newlines(self):
        engine = EchoEngine()
        text = "Hello world. How are you?\nFine, thanks!"
        parts = list(engine.predict_stream(text, "en", "ipa"))
        self.assertEqual(parts, ["Hello world.", " How are you?", "\nFine, thanks!"])
        self.assertEqual("".join(parts), text)

    def test_overrides_and_quotes(self):
        engine = EchoEngine()
        rules = [OverrideRule("東京タワー", "とうきょうたわー")]
        text = '「東京タワーへ行く。」東京タワーは高い。'
        parts = list(engine.predict_stream(text, "ja", "kana_pron", overrides=rules))
        expected = "「とうきょうたわーへ行く。」とうきょうたわーは高い。"
        self.assertEqual("".join(parts), expected)
        self.assertEqual("".join(parts), engine.predict(text, "ja", "kana_pron", rules))
        self.assertTrue(all("東京タワー" not in part for part in parts))

    def test_yields_incrementally(self):
        engine = EchoEngine()
        calls: list[str] = []
        original = engine.generate_ids

        def spy(text, *args, **kwargs):
            calls.append(text)
            return original(text, *args, **kwargs)

        engine.generate_ids = spy
        stream = engine.predict_stream("One. Two. Three.", "en", "ipa")
        first = next(stream)
        self.assertEqual(first, "One.")
        self.assertEqual(calls, ["One."])
        rest = list(stream)
        self.assertEqual("".join([first, *rest]), "One. Two. Three.")
        self.assertEqual(len(calls), 3)


class BatchedInferenceTests(unittest.TestCase):
    def test_generate_ids_batch_pads_and_slices_like_single(self):
        engine = FakeNarEngine(upsample=4, batched=True)
        texts = ["alpha", "beta gamma", "東京", ""]
        expected = [engine.generate_ids(text, "en", "ipa") for text in texts]
        engine.single.inputs.clear()

        actual = engine._generate_ids_batch(texts, "en", "ipa")
        self.assertEqual(actual, expected)
        self.assertEqual(len(engine.single.inputs), 1)
        batch_src = engine.single.inputs[0]
        max_len = max(engine._encode_input(text, "en", "ipa").shape[1] for text in texts)
        self.assertEqual(batch_src.shape, (len(texts), max_len, 4))
        for row, text in enumerate(texts):
            src = engine._encode_input(text, "en", "ipa")
            valid_len = src.shape[1]
            self.assertTrue(np.array_equal(batch_src[row, :valid_len], src[0]))
            self.assertTrue(np.all(batch_src[row, valid_len:] == 0))
        leaked_pad = engine.dec_byte_offset + ord("@")
        self.assertNotIn(leaked_pad, [token for ids in actual for token in ids])

    def test_generate_ids_batch_default_upsample_is_six(self):
        engine = FakeNarEngine(upsample=6, batched=True, include_upsample=False)
        texts = ["alpha", "beta"]
        expected = [engine.generate_ids(text, "en", "ipa") for text in texts]
        engine.single.inputs.clear()
        self.assertEqual(engine._generate_ids_batch(texts, "en", "ipa"), expected)
        self.assertEqual(engine.single.inputs[0].shape[0], 2)

    def test_generate_ids_batch_validates_max_len(self):
        engine = FakeNarEngine()
        with self.assertRaises(ValueError):
            engine._generate_ids_batch(["alpha"], "en", "ipa", max_len=0)

    def test_predict_batch_uses_batched_session_and_preserves_order(self):
        engine = FakeNarEngine(upsample=4, batched=True)
        texts = ["alpha", "", "beta gamma", "alpha beta gamma delta"]
        expected = [engine.predict(text, "en", "ipa") for text in texts]
        engine.single.inputs.clear()

        actual = engine.predict_batch(texts, "en", "ipa", exact=False)
        self.assertEqual(actual, expected)
        self.assertEqual(actual, ["alpha", "", "beta gamma", "alpha beta gamma delta"])
        self.assertEqual([inp.shape[0] for inp in engine.single.inputs], [3])

        engine.single.inputs.clear()
        actual_small = engine.predict_batch(texts, "en", "ipa", batch_size=2, exact=False)
        self.assertEqual(actual_small, expected)
        self.assertEqual([inp.shape[0] for inp in engine.single.inputs], [2, 1])

        engine.single.inputs.clear()
        actual_exact = engine.predict_batch(texts, "en", "ipa", exact=True)
        self.assertEqual(actual_exact, expected)
        self.assertEqual([inp.shape[0] for inp in engine.single.inputs], [1, 1, 1])

    def test_predict_batch_chunks_long_text_and_overrides(self):
        engine = FakeNarEngine(upsample=4, batched=True)
        long_text = "The quick brown fox jumps over the lazy dog. " * 6
        rules = [OverrideRule("cat", "kat")]
        texts = [long_text, "short", "a cat sat", ""]

        expected = [
            engine.predict(text, "en", "ipa", overrides=rules) for text in texts
        ]
        engine.single.inputs.clear()
        actual = engine.predict_batch(texts, "en", "ipa", overrides=rules, exact=False)
        self.assertEqual(actual, expected)
        self.assertGreater(len(engine.single.inputs), 0)
        self.assertTrue(any(inp.shape[0] > 1 for inp in engine.single.inputs))

    def test_predict_batch_ko_ipa_segments_parity(self):
        engine = FakeNarEngine(upsample=4, batched=True)
        texts = ["국가 사람", "가" * 401, ""]
        expected = [engine.predict(text, "ko", "ipa") for text in texts]
        engine.single.inputs.clear()
        actual = engine.predict_batch(texts, "ko", "ipa", exact=False)
        self.assertEqual(actual, expected)
        self.assertTrue(any(inp.shape[0] > 1 for inp in engine.single.inputs))

    def test_predict_chunks_batches_multiple_chunks(self):
        engine = FakeNarEngine(upsample=4, batched=True)
        out = engine._predict_chunks(
            ["alpha", "beta", "gamma"],
            [" ", " ", ""],
            "en",
            "ipa",
            None,
            None,
            exact=False,
        )
        self.assertEqual(out, "alpha beta gamma")
        self.assertEqual(len(engine.single.inputs), 1)
        self.assertEqual(engine.single.inputs[0].shape[0], 3)

    def test_fallback_when_batched_nar_absent(self):
        engine = FakeNarEngine(upsample=4, batched=False)
        texts = ["alpha", "beta gamma"]
        expected = ["alpha", "beta gamma"]
        self.assertEqual(engine.predict_batch(texts, "en", "ipa"), expected)
        self.assertEqual([inp.shape[0] for inp in engine.single.inputs], [1, 1])

        engine.single.inputs.clear()
        with mock.patch.object(
            engine, "_generate_ids_batch", side_effect=AssertionError("batching disabled")
        ):
            self.assertEqual(engine.predict_batch(texts, "en", "ipa"), expected)
            self.assertEqual(
                engine._predict_chunks(
                    ["alpha", "beta"], [" ", ""], "en", "ipa", None, None
                ),
                "alpha beta",
            )
        self.assertEqual([inp.shape[0] for inp in engine.single.inputs], [1, 1, 1, 1])

    def test_predict_batch_rejects_invalid_batch_size(self):
        engine = FakeNarEngine()
        with self.assertRaises(ValueError):
            engine.predict_batch(["alpha"], "en", "ipa", batch_size=0)


if __name__ == "__main__":
    unittest.main()
