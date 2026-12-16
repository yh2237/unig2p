"""Unit tests for UniG2P-NAR (4x/6x-CTC + Token-Level Sparse MoE) and UniG2POnnx auto-detection."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime/python"))

from unig2p_ort import OverrideRule, UniG2POnnx
from unig2p_train.codec import UniG2PCodec
from unig2p_train.nar_model import ctc_greedy_decode, export_nar_onnx, NarConfig, UniG2PNarModel, upcycle_nar_state_dict


class TestNarModel(unittest.TestCase):
    def test_ctc_greedy_decode(self):
        self.assertEqual(ctc_greedy_decode([0, 5, 5, 0, 7, 7, 7, 0, 5]), [5, 7, 5])
        self.assertEqual(ctc_greedy_decode([0, 0, 0]), [])

    def test_forward_export_and_ort_parity(self):
        spec = json.loads((ROOT / "spec/spec.json").read_text("utf-8"))
        codec = UniG2PCodec(spec)
        cfg = NarConfig(d_model=64, n_heads=4, n_layers=2, n_experts=4, d_expert=64, d_shared=32, upsample=4, d_refiner=48, n_refiner=1)
        model = UniG2PNarModel(cfg).eval()

        ids = codec.encode_input("今日は図書館に行く。", "ja", "kana_pron")
        x = torch.tensor([ids], dtype=torch.int64)
        with torch.no_grad():
            logits, _, routes = model(x, None)
        self.assertEqual(logits.shape, (1, (len(ids) - 3) * cfg.upsample, cfg.dec_vocab))
        self.assertEqual(len(routes), 1)
        pt_tokens = ctc_greedy_decode(logits[0].argmax(-1).tolist(), blank_id=0)
        pt_str = codec.decode_target(pt_tokens)

        with tempfile.TemporaryDirectory() as td:
            fp32_onnx = export_nar_onnx(model, spec, Path(td) / "nar_fp32.onnx", quantize_int8=False)
            g_fp32 = UniG2POnnx.from_file(fp32_onnx)
            self.assertTrue(g_fp32.is_nar)
            self.assertEqual(g_fp32.predict("今日は図書館に行く。", "ja", "kana_pron"), pt_str)

            int8_onnx = export_nar_onnx(model, spec, Path(td) / "nar_int8.onnx", quantize_int8=True)
            g_int8 = UniG2POnnx.from_file(int8_onnx)
            self.assertTrue(g_int8.is_nar)
            out_ovr = g_int8.predict("今日は図書館に行く。", "ja", "kana_pron", [OverrideRule("図書館", "ほんのいえ")])
            self.assertIsInstance(out_ovr, str)

    def test_self_cond_ctc_and_upcycling(self):
        spec = json.loads((ROOT / "spec/spec.json").read_text("utf-8"))
        codec = UniG2PCodec(spec)
        small_cfg = NarConfig(d_model=64, n_heads=4, n_layers=4, n_experts=4, d_expert=64, d_shared=32, upsample=4, d_refiner=48, n_refiner=1, self_cond_ctc=False)
        big_cfg = NarConfig(d_model=64, n_heads=4, n_layers=4, n_experts=8, d_expert=64, d_shared=32, upsample=4, d_refiner=48, n_refiner=1, self_cond_ctc=True, self_cond_layer=1)
        m_small = UniG2PNarModel(small_cfg).eval()
        m_big = UniG2PNarModel(big_cfg).eval()

        copied, upcycled = upcycle_nar_state_dict(m_small.state_dict(), m_big, noise_std=0.0, seed=42)
        self.assertGreater(copied, 0)
        self.assertGreater(upcycled, 0)

        ids = codec.encode_input("今日は図書館に行く。", "ja", "kana_pron")
        x = torch.tensor([ids], dtype=torch.int64)
        with torch.no_grad():
            logits_s, _, _ = m_small(x, None)
            logits_b, _, _, inter_b = m_big(x, None, return_inter=True)
        self.assertIsNotNone(inter_b)
        self.assertEqual(inter_b.shape, logits_b.shape)
        # With noise_std=0 and zero-init cond_proj, upcycled output must match source model tightly
        self.assertLess((logits_s - logits_b).abs().max().item(), 1e-4)

        with tempfile.TemporaryDirectory() as td:
            fp32_onnx = export_nar_onnx(m_big, spec, Path(td) / "nar_v030.onnx", quantize_int8=False)
            g = UniG2POnnx.from_file(fp32_onnx)
            pt_str = codec.decode_target(ctc_greedy_decode(logits_b[0].argmax(-1).tolist(), blank_id=0))
            self.assertEqual(g.predict("今日は図書館に行く。", "ja", "kana_pron"), pt_str)


if __name__ == "__main__":
    unittest.main()
