"""Self-contained protocol and leakage checks. No external test labels are needed."""

import gzip
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train" / "scripts"))
sys.path.insert(0, str(ROOT / "runtime" / "python"))

from bench_splits import Holdout, cmu_partition, english_words, key, stable_bucket
from build_extended_benchmarks import kana_pair
from eval_extended import combine, compare, cpp_target, inputs, kana, summarize, us_phones
from eval_override_stress import in_order
from pack_v4 import group_for
from unig2p_ort import text_segments


class HoldoutTests(unittest.TestCase):
    def test_cross_format_gate(self):
        blocked = Holdout(["明日は晴れ。", "Water‐proof", "café"], ["cat", "warp-drive"])
        for t in ["明日 は、晴れ！", "waterproof", "ＣＡＦＥ\u0301", "ＡＣ！ Cat’s", "A warp-drive",
                  "The CAT!", "\t"]:
            self.assertTrue(blocked.excludes(t), t)
        self.assertFalse(blocked.excludes("cats and dogs"))
        self.assertFalse(blocked.excludes("明後日は晴れ"))
        self.assertEqual(english_words("It’s cold!"), {"it", "s", "its", "cold"})
        self.assertEqual(stable_bucket("ＡＢＣ。"), stable_bucket("abc"))
        self.assertNotEqual(key("。。。"), key("...!"))

    def test_cmu_rebuild_does_not_shift_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            bench = Path(tmp)
            src = bench / "test.gz"
            with gzip.open(src, "wt", encoding="utf-8") as stream:
                for i in range(26):
                    for j in range(26):
                        stream.write(f"{chr(97+i)}{chr(97+j)} B AH1\n")
                stream.write("cat(1) K AE1 T\n")
            excluded = set()
            train, held = cmu_partition(src, bench, excluded, key, 12)
            self.assertEqual(len(held), 12)
            self.assertEqual(len(train) + len(held), 676)
            self.assertTrue({key(x["text"]) for x in held} <= excluded)
            self.assertTrue(all(key(w) not in excluded for w, _ in train))
            self.assertEqual(cmu_partition(src, bench, excluded, key, 1), (train, held))

    def test_mixed_shards_are_not_a_blanket_allowlist(self):
        for lang in ("ja", "en", "ko", "zh", "es", "pt"):
            row = dict(lang=lang, fmt="ipa", group=lang + ":ipa:word")
            self.assertEqual(group_for("romance", row), lang + "_word" if lang in {"es", "pt"} else None)
        with self.assertRaises(ValueError):
            group_for("zh_lex", dict(lang="zh", fmt="pinyin", group="zh:pinyin:cpp"))
        with self.assertRaises(ValueError):
            group_for("zh_dictionary", dict(lang="zh", fmt="ipa", group="ja:ipa:lexical"))

    def test_no_ruby_on_surface(self):
        self.assertEqual(kana_pair("A000:山(やま)へ行(い)く,ヤマエイク"), ("A000", "山へ行く", "やまえいく"))
        with self.assertRaises(ValueError):
            kana_pair("A000:山(やま2)へ行く,ヤマエイク")


class MetricTests(unittest.TestCase):
    def test_kana_phonetic_and_strict_are_distinct(self):
        self.assertEqual(kana("キョウ、セイヅを", sound=True), kana("きょーせーずお。", sound=True))
        for a, b in [("さか", "さっか"), ("ほ", "ほー"), ("つ", "づ"), ("こ", "ご")]:
            self.assertNotEqual(kana(a, sound=True), kana(b, sound=True))
        score, _ = summarize("ja_ita", [dict(id="1", expected="おう")], ["オー"])
        self.assertEqual(score["exact_pct"], 100.)
        self.assertLess(score["strict_score"], 100.)

    def test_per_token_units_and_pronunciations(self):
        self.assertEqual(us_phones("ˈdʒədʒɝ"), ["d͡ʒ", "ʌ", "d͡ʒ", "ɚ"])
        self.assertEqual(us_phones("ˈt͡ʃɝɫ"), ["t͡ʃ", "ɝ", "l"])
        score, rows = summarize("en_sig21", [dict(id="1", expected="k"), dict(id="2", expected="t e ɪ")],
                                ["", "teɪ"])
        self.assertEqual(score["score"], 75.)
        self.assertEqual(score["exact_pct"], 50.)
        self.assertEqual(len(rows), 2)

    def test_no_silent_missing_rows(self):
        with self.assertRaises(ValueError):
            summarize("ja_rohan", [], [])
        with self.assertRaises(ValueError):
            summarize("ja_rohan", [dict(id=1, expected="か")], [])
        with self.assertRaises(ValueError):
            compare("ja_rohan", dict(id="3", expected=" "), "な")

    def test_cpp_correct_syllable_in_wrong_place_does_not_count(self):
        r = dict(id="example", text="行人行走。", target_marked="行人▁行▁走。", expected="xing2")
        self.assertEqual(cpp_target(r, "xing2 ren2 hang2 zou3 ."), (False, True))
        self.assertEqual(cpp_target(r, "xing2 ren2 xing2 ."), (False, False))
        self.assertEqual(cpp_target(r, "xing2 ren2 xing2 zou3 ."), (True, True))
        r = dict(id="u", text="吕。", target_marked="▁吕▁。", expected="lu:3")
        self.assertEqual(cpp_target(r, "lü3"), (True, True))
        self.assertEqual(cpp_target(r, "lv2"), (False, True))

    def test_tones_and_spaces(self):
        s, _ = summarize("zh_aishell3", [dict(id="1", expected="jian1 chi2")], ["jian2 chi2"])
        self.assertEqual((s["score"], s["atonal_score"]), (50., 100.))
        s, _ = summarize("ko_ugtphon", [dict(id="1", expected="pʰa k")], ["pʰak"])
        self.assertEqual((s["score"], s["space_em_pct"]), (100., 0.))

    def test_lossless_korean_segments(self):
        for t in [" 국가  사람  ", "가"*401, "나무ㅏㅏㅏㅏㅏㅏ나 " + "ㅋ"*27,
                  " 가\t나  다 빨리" * 4, " ", ""]:
            parts = text_segments(t, "ko", "ipa")
            self.assertEqual("".join(sep+part for sep, part in parts), t)
            self.assertLessEqual(max(len(p.strip()) for _, p in parts), 16)
            rows = [dict(text=t, lang="ko", fmt="ipa")]
            jobs = inputs(rows)
            self.assertEqual(combine(rows, jobs, [j[2] for j in jobs]), [t])
        self.assertEqual(text_segments("ㄱ"*24, "en", "ipa"), [("", "ㄱ"*24)])

    def test_override_occurrences_must_be_ordered_and_disjoint(self):
        rules = [dict(reading=x) for x in ("foo", "foo", "bar")]
        self.assertEqual(in_order("foo bar", rules), 2)
        self.assertEqual(in_order("foofoo bar", rules), 3)
        self.assertEqual(in_order("bar foo", rules), 1)


if __name__ == "__main__":
    unittest.main()
