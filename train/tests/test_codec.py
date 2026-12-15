"""Unit tests for UniG2PCodec (UTF-8 4-byte encoding, byte fallback, inline overrides)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train"))

from unig2p_train.codec import OverrideRule, UniG2PCodec

SPEC_PATH = ROOT / "spec" / "spec.json"
EVAL_CASES_PATH = ROOT / "spec" / "eval_cases.jsonl"


class TestCodec(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.codec = UniG2PCodec.from_file(SPEC_PATH)

    def test_eval_cases_roundtrip(self) -> None:
        lines = EVAL_CASES_PATH.read_text(encoding="utf-8").strip().splitlines()
        self.assertGreaterEqual(len(lines), 15)
        for line in lines:
            row = json.loads(line)
            overrides = [
                OverrideRule(o["surface"], o["reading"]) for o in row.get("overrides", [])
            ]
            enc = self.codec.encode_input(row["text"], row["lang"], row["fmt"], overrides=overrides)
            self.assertEqual(enc[0], [self.codec.enc_bos_id, 0, 0, 0])
            self.assertEqual(enc[-1], [self.codec.enc_eos_id, 0, 0, 0])
            for slot in enc:
                self.assertEqual(len(slot), 4)
                for v in slot:
                    self.assertGreaterEqual(v, 0)
                    self.assertLess(v, self.codec.enc_vocab_size)

            tgt_ids = self.codec.encode_target(row["expected"])
            decoded = self.codec.decode_target(tgt_ids)
            self.assertEqual(decoded, self.codec.normalize(row["expected"]), msg=row["id"])

    def test_byte_fallback_lossless_hangul_and_emoji(self) -> None:
        samples = [
            "안녕하세요 세계",
            "ˈɛs.ta ˈɛ ˈu.ma mẽ.sˈa.ʒẽj dʒi tˈɛs.tʃi",
            "🚀✨テスト漢字𠮷野家",
        ]
        for s in samples:
            ids = self.codec.encode_target(s)
            self.assertEqual(self.codec.decode_target(ids), self.codec.normalize(s))

    def test_override_longest_match_no_double_replace(self) -> None:
        rules = [
            OverrideRule("東京", "とんとん"),
            OverrideRule("東京タワー", "とうきょうたわー"),
        ]
        segs = self.codec.split_with_overrides("東京タワーと東京", rules)
        self.assertEqual(
            segs,
            [("東京タワー", "とうきょうたわー"), ("と", None), ("東京", "とんとん")],
        )


if __name__ == "__main__":
    unittest.main()
