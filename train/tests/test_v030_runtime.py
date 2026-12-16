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
from unig2p_norm import normalize_for_g2p
from unig2p_ort import OverrideRule, UniG2POnnx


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


class JapaneseNormalizationV030Tests(unittest.TestCase):
    def norm(self, text, fmt="kana_pron"):
        return normalize_for_g2p(text, "ja", fmt)

    def test_numeric_units_get_clean_phrase_boundary(self):
        self.assertEqual(self.norm("容量は500mlです。"), "容量は 500ミリリットルです。")
        self.assertEqual(self.norm("容量は 500ml です。"), "容量は 500ミリリットル です。")
        self.assertEqual(self.norm("500ml"), "500ミリリットル")
        self.assertEqual(
            self.norm("距離は3.5kmあります。"),
            "距離は 3てん5キロメートルあります。",
        )
        self.assertIn("2てん5キログラム", self.norm("重さは2.5kgです。"))
        self.assertEqual(
            self.norm("周波数は2.4GHzです。"),
            "周波数は 2てん4ギガヘルツです。",
        )
        self.assertEqual(
            self.norm("容量は1,500mlです。"),
            "容量は 1,500ミリリットルです。",
        )

    def test_unit_does_not_rewrite_network_generation(self):
        self.assertEqual(self.norm("通信は5Gです。"), "通信は5Gです。")
        self.assertEqual(self.norm("回線は5Gで接続する。"), "回線は5Gで接続する。")

    def test_email_and_url_symbol_spelling(self):
        email = self.norm("user_name+tag@example.comに送る。")
        self.assertNotIn("@", email)
        self.assertNotIn("_", email)
        self.assertNotIn("+", email)
        self.assertIn("アンダーバー", email)
        self.assertIn("プラス", email)
        self.assertIn("アット", email)
        self.assertIn("ドット", email)

        url = self.norm("https://example.com/a#topを見る。")
        self.assertTrue(url.startswith("エイチティーティーピーエス"))
        self.assertNotIn("://", url)
        self.assertNotIn("#", url)
        self.assertIn("シャープ", url)
        self.assertIn("スラッシュ", url)
        self.assertIn("ドット", url)

        url_with_unit_like_path = self.norm("https://example.com/500mlを見る。")
        self.assertNotIn("ミリリットル", url_with_unit_like_path)
        self.assertIn("500ml", url_with_unit_like_path)

    def test_fast_path_and_override_safety_remain_intact(self):
        plain = "今日はいい天気ですね。"
        out = self.norm(plain)
        self.assertIs(out, plain)

        rules = [OverrideRule("500ml", "ごひゃく")]
        self.assertEqual(
            normalize_for_g2p("容量は500mlです。", "ja", "kana_pron", overrides=rules),
            "容量は500mlです。",
        )
        url_rule = [OverrideRule("https://example.com", "テスト")]
        self.assertEqual(
            normalize_for_g2p(
                "https://example.comを見る。", "ja", "kana_pron", overrides=url_rule
            ),
            "https://example.comを見る。",
        )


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
