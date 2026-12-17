"""Unit tests for runtime v0.3.0 upgrades (Hub loader, JA normalization, accent eval)."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime" / "python"))
sys.path.insert(0, str(ROOT / "train" / "scripts"))

from eval_ja_accent import evaluate_pairs, parse_accent_label
from unig2p_ort import UniG2POnnx


class FromPretrainedTests(unittest.TestCase):
    def test_from_pretrained_downloads_and_opens_default_model(self):
        downloaded = Path("C:/cache/unig2p.int8.onnx")
        hf_hub_download = mock.Mock(return_value=str(downloaded))
        fake_hub = types.SimpleNamespace(hf_hub_download=hf_hub_download)
        engine = object()
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}), \
                mock.patch.object(UniG2POnnx, "from_file", return_value=engine) as from_file:
            result = UniG2POnnx.from_pretrained()

        self.assertIs(result, engine)
        hf_hub_download.assert_called_once_with(
            repo_id="0yh/unig2p",
            filename="unig2p.int8.onnx",
            revision=None,
        )
        from_file.assert_called_once_with(str(downloaded), intra_op_threads=1)

    def test_from_pretrained_forwards_custom_options(self):
        hf_hub_download = mock.Mock(return_value="/models/custom.onnx")
        fake_hub = types.SimpleNamespace(hf_hub_download=hf_hub_download)
        engine = object()
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}), \
                mock.patch.object(UniG2POnnx, "from_file", return_value=engine) as from_file:
            result = UniG2POnnx.from_pretrained(
                repo_id="me/unig2p",
                filename="fp32.onnx",
                revision="v0.3.0",
                intra_op_threads=4,
            )

        self.assertIs(result, engine)
        hf_hub_download.assert_called_once_with(
            repo_id="me/unig2p",
            filename="fp32.onnx",
            revision="v0.3.0",
        )
        from_file.assert_called_once_with("/models/custom.onnx", intra_op_threads=4)

    def test_from_pretrained_missing_dependency_has_clear_message(self):
        with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
            with self.assertRaises(ImportError) as ctx:
                UniG2POnnx.from_pretrained()
        message = str(ctx.exception)
        self.assertIn("huggingface_hub", message)
        self.assertIn("pip install huggingface_hub", message)


class JapaneseAccentEvaluationTests(unittest.TestCase):
    def test_parse_accent_label_groups_small_kana_moras(self):
        phrases = parse_accent_label("きょ'う / です.")
        self.assertEqual(len(phrases), 2)
        self.assertEqual(phrases[0]["moras"], ["きょ", "う"])
        self.assertEqual(phrases[0]["accents"], [True, False])
        self.assertEqual(phrases[1]["moras"], ["で", "す"])

    def test_phrase_boundary_and_nucleus_metrics(self):
        ref = "わたしは / いきます."
        pred = "わたしは / いき / ます."
        metrics = evaluate_pairs([(ref, pred)])
        boundary = metrics["phrase_boundary"]
        self.assertEqual(boundary["tp"], 1)
        self.assertEqual(boundary["pred_boundaries"], 2)
        self.assertEqual(boundary["ref_boundaries"], 1)
        self.assertAlmostEqual(boundary["precision"], 0.5)
        self.assertAlmostEqual(boundary["recall"], 1.0)
        self.assertAlmostEqual(boundary["f1"], 2.0 / 3.0, places=5)

    def test_nucleus_exact_rate_and_kana_cer(self):
        ref = "たのし'い / です."
        pred = "たのしい / ですよ."
        metrics = evaluate_pairs([(ref, pred)])
        self.assertEqual(metrics["phrase_boundary"]["tp"], 1)
        nucleus = metrics["nucleus"]
        self.assertEqual(nucleus["phrases"], 2)
        self.assertEqual(nucleus["exact_phrases"], 1)
        self.assertAlmostEqual(nucleus["exact_per_phrase"], 0.5)
        self.assertEqual(nucleus["moras"], 6)
        self.assertEqual(nucleus["exact_moras"], 5)
        self.assertAlmostEqual(nucleus["exact_per_mora"], 5.0 / 6.0, places=5)
        self.assertEqual(metrics["kana_cer"]["edits"], 1)
        self.assertGreater(metrics["kana_cer"]["cer"], 0.0)

    def test_cer_strips_separators_and_nuclei_and_whitespace(self):
        metrics = evaluate_pairs([("たのし'い / です.", "たのしい/です.")])
        self.assertEqual(metrics["kana_cer"]["cer"], 0.0)
        self.assertEqual(metrics["nucleus"]["exact_phrases"], 1)
        self.assertEqual(metrics["phrase_boundary"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
