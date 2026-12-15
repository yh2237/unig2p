"""Unit tests for lightweight real-world text normalization (UniG2P v0.2.0)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime" / "python"))

from unig2p_norm import normalize_for_g2p
from unig2p_ort import OverrideRule, UniG2POnnx

SPEC_PATH = ROOT / "spec" / "spec.json"


class FastPathAndOverrideTests(unittest.TestCase):
    def test_plain_texts_return_unchanged(self):
        cases = [
            ("银行行长去重庆旅行。", "zh", "pinyin"),
            ("今日は図書館に行く。", "ja", "kana_pron"),
            ("The quick brown fox jumps over the lazy dog.", "en", "ipa"),
            ("사람", "ko", "ipa"),
            ("¿Qué tal?", "es", "ipa"),
        ]
        for text, lang, fmt in cases:
            out = normalize_for_g2p(text, lang, fmt)
            self.assertEqual(out, text)
            self.assertIs(out, text)

    def test_zh_fullwidth_punctuation_only_is_fast_path(self):
        text = "今天天气很好，我们去公园散步。"
        self.assertIs(normalize_for_g2p(text, "zh", "pinyin"), text)

    def test_override_surface_is_never_modified(self):
        rules = [OverrideRule("VIP", "vi4 ai1 pi1")]
        text = "价格是$50，VIP 100元。"
        out = normalize_for_g2p(text, "zh", "pinyin", overrides=rules)
        self.assertIn("VIP", out)
        self.assertNotIn("100", out)
        self.assertIn("一百元", out)
        self.assertIn("五十美元", out)

    def test_override_containing_digits_preserved(self):
        rules = [OverrideRule("$50", "custom")]
        out = normalize_for_g2p("价格是$50，另外$20。", "zh", "pinyin", overrides=rules)
        self.assertEqual(out, "价格是$50，另外二十美元。")

    def test_longest_override_wins_and_japanese_digits_preserved(self):
        rules = [
            OverrideRule("4567", "よん"),
            OverrideRule("123-4567", "たんご"),
        ]
        text = "郵便番号は123-4567です。"
        out = normalize_for_g2p(text, "ja", "kana_pron", overrides=rules)
        self.assertEqual(out, text)


class ChineseNormalizationTests(unittest.TestCase):
    def norm(self, text, fmt="pinyin"):
        return normalize_for_g2p(text, "zh", fmt)

    def test_year_and_date(self):
        self.assertEqual(self.norm("2026年我们发布了新产品。"), "二零二六年我们发布了新产品。")
        self.assertEqual(self.norm("今天是2026年12月15日。"), "今天是二零二六年十二月十五日。")

    def test_percentages(self):
        self.assertEqual(self.norm("价格上涨了10%。"), "价格上涨了百分之十。")
        self.assertEqual(self.norm("利率是35.5%。"), "利率是百分之三十五点五。")
        self.assertEqual(self.norm("今年销售额增长了50%!"), "今年销售额增长了百分之五十！")

    def test_decimals_and_currency(self):
        self.assertEqual(self.norm("圆周率约为3.14。"), "圆周率约为三点一四。")
        self.assertEqual(self.norm("价格是19.99元。"), "价格是十九点九九元。")
        self.assertEqual(self.norm("这件衣服100元。"), "这件衣服一百元。")
        self.assertEqual(self.norm("美元汇率是$50。"), "美元汇率是五十美元。")
        self.assertEqual(self.norm("一共需要1,500元。"), "一共需要一千五百元。")
        self.assertEqual(self.norm("价格是¥100。"), "价格是一百元。")
        self.assertEqual(self.norm("价格是￥100。"), "价格是一百元。")
        self.assertEqual(self.norm("价格是€20。"), "价格是二十欧元。")

    def test_time(self):
        self.assertEqual(self.norm("会议在12:30开始。"), "会议在十二点三十分开始。")
        self.assertEqual(self.norm("火车在08:05出发。"), "火车在八点零五分出发。")
        self.assertEqual(self.norm("14:00"), "十四点")

    def test_standalone_integers(self):
        self.assertEqual(self.norm("50"), "五十")
        self.assertEqual(self.norm("100"), "一百")
        self.assertEqual(self.norm("1500"), "一千五百")

    def test_ascii_punctuation(self):
        self.assertEqual(self.norm("你好, 世界! 今天天气怎么样?"), "你好，世界！今天天气怎么样？")
        self.assertEqual(self.norm("这个名字是: 测试; 完毕."), "这个名字是：测试；完毕。")

    def test_mixed_latin_preserved(self):
        for text in (
            "使用AI和iPhone以及WiFi测试。",
            "OpenAI的CPU很快。",
            "请打开WiFi设置。",
            "这个API返回JSON数据。",
            "我用5G网络。",
        ):
            self.assertEqual(self.norm(text), text)

    def test_zh_pron_format(self):
        self.assertEqual(self.norm("50%", fmt="pinyin_pron"), "百分之五十")


class JapaneseNormalizationTests(unittest.TestCase):
    def norm(self, text, fmt="kana_pron"):
        return normalize_for_g2p(text, "ja", fmt)

    def test_postal_codes(self):
        out = self.norm("郵便番号は123-4567です。")
        self.assertNotIn("123", out)
        self.assertIn("いちにさん", out)
        self.assertIn("の", out)
        self.assertIn("よんごろくなな", out)
        out2 = self.norm("郵便番号は100-0001です。")
        self.assertNotIn("100", out2)
        self.assertIn("いちまる", out2)
        self.assertIn("の", out2)

    def test_phone_numbers(self):
        out = self.norm("電話番号は03-1234-5678です。")
        self.assertNotIn("03-1234-5678", out)
        self.assertIn("ぜろさん", out)
        self.assertIn("の", out)
        self.assertIn("いちにさんよん", out)
        self.assertIn("ごろくななはち", out)

    def test_percentages(self):
        out = self.norm("10%引きのセール中です。")
        self.assertNotIn("%", out)
        self.assertIn("パーセント", out)
        out2 = self.norm("全品20%引きです。")
        self.assertNotIn("%", out2)
        self.assertIn("パーセント", out2)
        out3 = self.norm("25.5%")
        self.assertIn("パーセント", out3)
        self.assertIn("にじゅうごてんご", out3)

    def test_units_after_numbers(self):
        cases = {
            "容量は500mlです。": "ミリリットル",
            "距離は3.5kmあります。": "キロメートル",
            "長さは10cmです。": "センチメートル",
            "厚さは5mmです。": "ミリメートル",
            "重さは2.5kgです。": "キログラム",
            "容量は8GBです。": "ギガバイト",
            "容量は4MBです。": "メガバイト",
            "周波数は60Hzです。": "ヘルツ",
        }
        for text, unit in cases.items():
            out = self.norm(text)
            self.assertIn(unit, out, msg=text)
        self.assertIn("キログラム", self.norm("重さは2.5kgです。"))
        self.assertIn("2てん5キログラム", self.norm("重さは2.5kgです。"))

    def test_email_and_url(self):
        out = self.norm("a@b.cに送る。")
        self.assertIn("アット", out)
        self.assertIn("ドット", out)
        self.assertNotIn("@", out)
        url = self.norm("https://example.com/pathを見る。")
        self.assertTrue(url.startswith("エイチティーティーピーエス"))
        self.assertIn("ドット", url)
        self.assertNotIn("://", url)
        self.assertNotIn(".", url.split("を見る")[0])

    def test_dates_times_and_yen_left_alone(self):
        for text in (
            "2026年12月15日に会議があります。",
            "時間は14時30分です。",
            "価格は1,500円です。",
        ):
            self.assertEqual(self.norm(text), text)

    def test_version_decimal_points(self):
        out = self.norm("バージョン1.2.3を公開しました。")
        self.assertEqual(out, "バージョン1てん2てん3を公開しました。")

    def test_kana_accent_format(self):
        out = self.norm("10%引きのセールです。", fmt="kana_accent")
        self.assertIn("パーセント", out)


class EnglishNormalizationTests(unittest.TestCase):
    def norm(self, text):
        return normalize_for_g2p(text, "en", "ipa")

    def test_currency(self):
        out = self.norm("It costs $50 today.")
        self.assertEqual(out, "It costs 50 dollars today.")
        out2 = self.norm("It costs $19.99 today.")
        self.assertNotIn("$", out2)
        self.assertIn("dollars", out2)
        self.assertIn("19 point 9 9", out2)
        self.assertEqual(self.norm("It costs $1."), "It costs 1 dollar.")

    def test_percent_and_decimal(self):
        self.assertEqual(self.norm("Growth reached 10%."), "Growth reached 10 percent.")
        out = self.norm("Rate is 35.5%.")
        self.assertNotIn("%", out)
        self.assertIn("percent", out)
        self.assertIn("35 point 5", out)
        self.assertEqual(self.norm("Pi is 3.14."), "Pi is 3 point 1 4.")

    def test_time_and_email(self):
        self.assertEqual(self.norm("Meet at 14:30."), "Meet at 14 30.")
        self.assertEqual(self.norm("Mail a@b.c now."), "Mail a at b dot c now.")


class _NarEchoEngine(UniG2POnnx):
    """Minimal NAR stub that records normalized input and echoes it."""

    def __init__(self) -> None:
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        self.spec = spec
        self.meta = {}
        self.single = None
        self.is_nar = True
        self.norm_form = spec.get("normalization", "NFC")
        self.enc_max_len = int(spec["encoder"]["max_len"])
        self.seen: list[str] = []

    def generate_ids(self, text, lang, fmt, overrides=None, max_len=None, repeat_guard=True):
        self.seen.append(self._norm(text))
        return [ord(ch) for ch in text]

    def _decode_ids(self, ids):
        return "".join(chr(i) for i in ids)


class RuntimeIntegrationTests(unittest.TestCase):
    def test_nar_predict_normalizes_by_default(self):
        engine = _NarEchoEngine()
        out = engine.predict("2026年测试。", "zh", "pinyin")
        self.assertEqual(out, "二零二六年测试。")
        self.assertEqual(engine.seen[-1], "二零二六年测试。")

    def test_nar_predict_can_disable_normalize(self):
        engine = _NarEchoEngine()
        out = engine.predict("2026年测试。", "zh", "pinyin", normalize=False)
        self.assertEqual(out, "2026年测试。")
        self.assertEqual(engine.seen[-1], "2026年测试。")

    def test_nar_predict_batch_forwards_normalize_flag(self):
        engine = _NarEchoEngine()
        out = engine.predict_batch(["10%", "", "3.14"], "zh", "pinyin")
        self.assertEqual(out, ["百分之十", "", "三点一四"])
        out2 = engine.predict_batch(["10%"], "zh", "pinyin", normalize=False)
        self.assertEqual(out2, ["10%"])

    def test_nar_predict_with_overrides_keeps_surface(self):
        engine = _NarEchoEngine()
        rule = OverrideRule("VIP", "vi4 ai1 pi1")
        out = engine.predict("价格$50 VIP", "zh", "pinyin", overrides=[rule])
        self.assertIn("VIP", out)
        self.assertIn("五十美元", out)


if __name__ == "__main__":
    unittest.main()
