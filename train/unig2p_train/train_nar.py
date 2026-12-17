"""Production trainer for UniG2P-NAR (64-expert Token-Level Sparse MoE + 6x-CTC, ~51 MB INT8, ~14 ms CPU)."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import copy
import json
import os
from pathlib import Path
import queue
import re
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F

from unig2p_train.codec import OverrideRule, UniG2PCodec
from unig2p_train.nar_model import ctc_greedy_decode, export_nar_onnx, NarConfig, UniG2PNarModel, upcycle_nar_state_dict
from unig2p_train.data_utils import factor, Packed, save_atomic

ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = ROOT / "spec/spec.json"


class MultiPackNarStream:
    """Balanced multi-source sampler across all 6 languages, overrides, modern EN, ZH 107K, PT, and cross-lingual data."""

    _ARPABET_POOL = (
        "AA0 AA1 AE0 AE1 AH0 AH1 AO0 AO1 AW1 AY1 B CH D DH EH0 EH1 ER0 ER1 EY1 F G HH "
        "IH0 IH1 IY0 IY1 JH K L M N NG OW0 OW1 OY1 P R S SH T TH UH1 UW0 UW1 V W Y Z ZH"
    ).split()
    _IPA_POOL = list("pbtdkɡfvθðszʃʒhmnŋlɹjwiɪeɛæɑɔoʊuʌəɝɚˈˌ")
    _PINYIN_POOL = (
        "ba1 ba2 ba3 ba4 pa1 ma1 ma2 ma3 ma4 fa1 da1 da4 ta1 na2 la1 ga1 ka1 ha1 "
        "ji1 qi1 xi1 zhi1 chi1 shi1 ri4 zi1 ci2 si4 zhong1 guo2 yin2 hang2 xing2 "
        "zhang3 chu1 xi2 hui4 yi4 qiu4 cui4 li4 zun1 mai3 wan2 xue2 jie3 nian2"
    ).split()
    _KANA_POOL = list("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんー")

    def __init__(
        self,
        codec: UniG2PCodec,
        upsample: int,
        batch_size: int,
        seed: int,
        data_root: str | Path | None = None,
        verbose: bool = True,
    ):
        self.codec = codec
        self.upsample = upsample
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.sources: list[tuple[str, str, object, float]] = []
        data_root = Path(data_root).resolve() if data_root is not None else ROOT
        self.data_root = data_root
        manifest_path = data_root / "data/benchmarks/extended/manifest.json"
        log = (lambda *a, **k: print(*a, **k)) if verbose else (lambda *a, **k: None)

        # 1. Clean v4 / v41 packed datasets (6 languages + overrides + senses)
        pack_specs = [
            ("data/v4/pack_base", 0.14),
            ("data/v4/pack_supplement", 0.05),
            ("data/v4/pack_context", 0.08),
            ("data/v4/pack_families", 0.02),
            ("data/v41/pack_repair", 0.02),
            ("data/v41/pack_senses", 0.10),
        ]
        ovr_buckets: dict[tuple[int, int], list[tuple[Packed, int]]] = {}
        en_word_sources: list[tuple[Packed, np.ndarray]] = []
        en_ctx_sources: list[tuple[str, Packed, np.ndarray]] = []
        for rel, w in pack_specs:
            pdir = data_root / rel
            if not pdir.exists():
                continue
            if data_root != ROOT:
                p = Packed(pdir, manifest_path=manifest_path)
            else:
                p = Packed(pdir)
            # Filter rows valid for upsample-x CTC: (src_len - 3) * upsample >= tgt_len + 2
            valid = np.flatnonzero(((p.meta[:, 1] - 3) * upsample) >= (p.meta[:, 3] + 2))
            if len(valid):
                self.sources.append((rel, "pack", (p, valid), w))
                log(f"  [stream] {rel:26s}: {len(valid):9,} rows (w={w:.2f})", flush=True)
            s0s = p.meta[:, 0]
            sls = p.meta[:, 1]
            l_ids = p.src[s0s + 1, 0]
            f_ids = p.src[s0s + 2, 0]
            if rel in ("data/v4/pack_base", "data/v4/pack_context", "data/v41/pack_repair"):
                pos = np.flatnonzero(p.src[:, 0] == 4)  # <ovr_start>
                if len(pos):
                    rows = np.unique(np.searchsorted(s0s, pos, side="right") - 1)
                    valid_set = set(valid.tolist())
                    for r in rows.tolist():
                        if r not in valid_set:
                            continue
                        key = (int(l_ids[r]), int(f_ids[r]))
                        ovr_buckets.setdefault(key, []).append((p, r))
            if rel in ("data/v4/pack_base", "data/v4/pack_supplement"):
                en_w = valid[(l_ids[valid] == 17) & (f_ids[valid] == 27) & (sls[valid] <= 22)]
                if len(en_w):
                    en_word_sources.append((p, en_w))
            if rel in ("data/v4/pack_base", "data/v4/pack_context"):
                for fmt_name, fid in (("arpabet", 28), ("ipa", 27)):
                    cands = valid[(l_ids[valid] == 17) & (f_ids[valid] == fid) & (sls[valid] >= 20)]
                    if len(cands):
                        sent_r = [
                            int(r)
                            for r in cands
                            if (64 in p.src[s0s[r] + 3 : s0s[r] + sls[r] - 1, 0])
                            and (4 not in p.src[s0s[r] + 3 : s0s[r] + sls[r] - 1, 0])
                        ]
                        if sent_r:
                            en_ctx_sources.append((fmt_name, p, np.array(sent_r, dtype=np.int64)))

        # 2. Modern English news + Gutenberg homographs (55K)
        en_npz = data_root / "data/v77/en_modern_plus_gut.npz"
        if en_npz.exists():
            d = np.load(en_npz)
            s, t = d["src"], d["tgt"]
            sl = (s[:, :, 0] != 0).sum(axis=1)
            tl = (t >= 4).sum(axis=1)
            ok = np.flatnonzero(((sl - 3) * upsample) >= (tl + 2))
            self.sources.append(("en_modern_55k", "npz", (s[ok], t[ok]), 0.30))
            log(f"  [stream] {'en_modern_55k':26s}: {len(ok):9,} rows (w=0.30)", flush=True)

        # 3. Clean Apache-2.0 Mainland Chinese g2pW ∩ pypinyin (107K full sentences)
        zh_npz = data_root / "data/v78/zh_g2pw_full_100k.npz"
        zh_ctx_payload = None
        if zh_npz.exists():
            d = np.load(zh_npz)
            s, t = d["src"], d["tgt"]
            sl = (s[:, :, 0] != 0).sum(axis=1)
            tl = (t >= 4).sum(axis=1)
            ok = np.flatnonzero(((sl - 3) * upsample) >= (tl + 2))
            zh_ctx_payload = (s[ok], t[ok])
            self.sources.append(("zh_g2pw_107k", "npz", zh_ctx_payload, 0.32))
            log(f"  [stream] {'zh_g2pw_107k':26s}: {len(ok):9,} rows (w=0.32)", flush=True)

        # 3b. Clean Apache-2.0 Google Mecari JA distillation (300K: kana, kana_pron, kana_accent)
        ja_mecari = data_root / "data/mecari_v2/ja_mecari_300k.npz"
        if ja_mecari.exists():
            d = np.load(ja_mecari)
            s, t = d["src"], d["tgt"]
            sl = (s[:, :, 0] != 0).sum(axis=1)
            tl = (t >= 4).sum(axis=1)
            ok = np.flatnonzero(((sl - 3) * upsample) >= (tl + 2))
            self.sources.append(("ja_mecari_300k", "npz", (s[ok], t[ok]), 0.32))
            log(f"  [stream] {'ja_mecari_300k':26s}: {len(ok):9,} rows (w=0.32)", flush=True)

        # 3c. v0.2.0 / v0.3.0 / v0.4.0 targeted Pillar 1, Pillar 2 & Practicality NPZ packs
        v020_specs = [
            ("data/v040/s6_end2end_tn.npz", "v040_s6_e2e_tn", 0.30),
            ("data/v040/s5_all_fixes.npz", "v040_s5_fixes", 0.24),
            ("data/v040/en_s4_oov_homo.npz", "v040_s4_en_oov", 0.20),
            ("data/v040/ja_s4_heteronym_accent.npz", "v040_s4_ja_het_acc", 0.22),
            ("data/v040/en_v040_boost.npz", "v040_en_boost", 0.14),
            ("data/v040/ja_v040_boost.npz", "v040_ja_boost", 0.18),
            ("data/v040/zh_yue_v040_boost.npz", "v040_zh_yue", 0.14),
            ("data/v030/new_langs_v030.npz", "v030_new_langs6", 0.10),
            ("data/v030/es_punct_v030.npz", "v030_es_punct", 0.05),
            ("data/v020/new_langs_train.npz", "v020_new_langs", 0.08),
            ("data/v020/zh_ipa_boost.npz", "v020_zh_ipa", 0.04),
            ("data/v020/ko_boost.npz", "v020_ko_boost", 0.08),
            ("data/v020/en_lex_boost.npz", "v020_en_lex", 0.08),
            ("data/v020/zh_tone_boost.npz", "v020_zh_tone", 0.08),
            ("data/v020/pt_ovr_boost.npz", "v020_pt_ovr", 0.04),
            ("data/v020/ja_homograph_norm.npz", "v020_ja_homo", 0.22),
            ("data/v020/en_practical.npz", "v020_en_prac", 0.08),
            ("data/v020/zh_practical.npz", "v020_zh_prac", 0.05),
            ("data/v020/ja_practical_norm.npz", "v020_ja_prac", 0.04),
            ("data/v020/es_stress_boost.npz", "v020_es_stress", 0.03),
        ]
        for rel, label, w in v020_specs:
            p_npz = data_root / rel
            if not p_npz.exists():
                continue
            d = np.load(p_npz)
            s, t = d["src"], d["tgt"]
            sl = (s[:, :, 0] != 0).sum(axis=1)
            tl = (t >= 4).sum(axis=1)
            ok = np.flatnonzero(((sl - 3) * upsample) >= (tl + 2))
            if len(ok):
                self.sources.append((label, "npz", (s[ok], t[ok]), w))
                log(f"  [stream] {label:26s}: {len(ok):9,} rows (w={w:.2f})", flush=True)

        # 4. Clean MIT Brazilian Portuguese (91K)
        pt_dir = data_root / "data/v54/pt"
        if (pt_dir / "src0.npy").exists():
            s0, t0 = np.load(pt_dir / "src0.npy"), np.load(pt_dir / "tgt0.npy")
            sl = (s0[:, :, 0] != 0).sum(axis=1)
            tl = (t0 >= 4).sum(axis=1)
            ok = np.flatnonzero(((sl - 3) * upsample) >= (tl + 2))
            self.sources.append(("pt_mit_91k", "npz", (s0[ok], t0[ok]), 0.04))
            log(f"  [stream] {'pt_mit_91k':26s}: {len(ok):9,} rows (w=0.04)", flush=True)

        # 5. Cross-lingual / code-switching (67K)
        xl_npz = data_root / "data/xling_v010/xling_train.npz"
        if xl_npz.exists():
            d = np.load(xl_npz)
            s, t = d["src"], d["tgt"]
            sl = (s[:, :, 0] != 0).sum(axis=1)
            tl = (t >= 4).sum(axis=1)
            ok = np.flatnonzero(((sl - 3) * upsample) >= (tl + 2))
            self.sources.append(("xling_67k", "npz", (s[ok], t[ok]), 0.06))
            log(f"  [stream] {'xling_67k':26s}: {len(ok):9,} rows (w=0.06)", flush=True)

        # 6. Balanced dynamic-random override augmentation across all (lang, fmt)
        if ovr_buckets:
            bucket_list = list(ovr_buckets.items())
            total_ovr = sum(len(v) for _, v in bucket_list)
            self.sources.append(("override_aug", "ovr", bucket_list, 0.06))
            log(f"  [stream] {'override_aug':26s}: {total_ovr:9,} rows across {len(bucket_list)} pairs (w=0.06)", flush=True)

        # 7. English single-word lexicon boost (en_sig21)
        if en_word_sources:
            tot_w = sum(len(v) for _, v in en_word_sources)
            self.sources.append(("en_word_lex", "pack_multi", en_word_sources, 0.14))
            log(f"  [stream] {'en_word_lex':26s}: {tot_w:9,} rows (w=0.14)", flush=True)

        # 8. English contextual in-sentence override synthesis (en/arpabet + en/ipa)
        if en_ctx_sources:
            tot_c = sum(len(v) for _, _, v in en_ctx_sources)
            self.sources.append(("en_ctx_ovr", "en_ctx_ovr", en_ctx_sources, 0.07))
            log(f"  [stream] {'en_ctx_ovr':26s}: {tot_c:9,} rows (w=0.07)", flush=True)

        # 9. Chinese contextual in-sentence override synthesis (zh/pinyin)
        if zh_ctx_payload is not None:
            self.sources.append(("zh_ctx_ovr", "zh_ctx_ovr", zh_ctx_payload, 0.06))
            log(f"  [stream] {'zh_ctx_ovr':26s}: {len(zh_ctx_payload[0]):9,} rows (w=0.06)", flush=True)

        probs = np.array([x[3] for x in self.sources], dtype=np.float64)
        self.probs = probs / probs.sum()

    def _rand_reading(self, lang_id: int, fmt_id: int) -> str:
        # fmt_id: 28=arpabet, 29/7=pinyin, 24/25=kana, 27=ipa
        if fmt_id == 28:
            n = int(self.rng.integers(2, 8))
            return " ".join(self.rng.choice(self._ARPABET_POOL, size=n).tolist())
        if fmt_id in (29, 7):
            n = int(self.rng.integers(1, 4))
            return " ".join(self.rng.choice(self._PINYIN_POOL, size=n).tolist())
        if fmt_id in (24, 25):
            n = int(self.rng.integers(2, 7))
            return "".join(self.rng.choice(self._KANA_POOL, size=n).tolist())
        n = int(self.rng.integers(3, 10))
        return "".join(self.rng.choice(self._IPA_POOL, size=n).tolist())

    def _expand_511(self, s_row: np.ndarray, t_ids: list[int]) -> list[int]:
        """Expand legacy AR inline_copy_id (511) tokens into actual override reading target tokens."""
        if 511 not in t_ids:
            return t_ids
        col0 = s_row[:, 0]
        seps = np.flatnonzero(col0 == 5)
        ends = np.flatnonzero(col0 == 6)
        off = self.codec.enc_byte_offset
        spans: list[list[int]] = []
        for sep in seps.tolist():
            ec = ends[ends > sep]
            if len(ec) == 0:
                continue
            end = int(ec[0])
            bs = [int(b) - off for row in s_row[sep + 1 : end] for b in row if off <= int(b) < off + 256]
            r_str = bytes(bs).decode("utf-8", "ignore")
            spans.append([int(x) for x in self.codec.encode_target(r_str) if int(x) >= 4])
        out: list[int] = []
        si = 0
        for tid in t_ids:
            if tid == 511:
                if si < len(spans):
                    out.extend(spans[si])
                    si += 1
            else:
                out.append(tid)
        return out if out else [4]

    def _mutate_override_row(self, s_row: np.ndarray, t_row: np.ndarray) -> tuple[np.ndarray, list[int]]:
        """With 50% prob, replace an inline override reading in both src and tgt with a random OOD reading."""
        t_ids = self._expand_511(s_row, [int(x) for x in t_row if int(x) >= 4])
        if self.rng.random() >= 0.55:
            return s_row, t_ids
        col0 = s_row[:, 0]
        seps = np.flatnonzero(col0 == 5)  # <ovr_sep>
        ends = np.flatnonzero(col0 == 6)  # <ovr_end>
        if len(seps) == 0 or len(ends) == 0:
            return s_row, t_ids
        sep = int(seps[0])
        end_cands = ends[ends > sep]
        if len(end_cands) == 0:
            return s_row, t_ids
        end = int(end_cands[0])
        off = self.codec.enc_byte_offset
        old_bs = [int(b) - off for row in s_row[sep + 1 : end] for b in row if off <= int(b) < off + 256]
        old_read = bytes(old_bs).decode("utf-8", "ignore")
        if not old_read:
            return s_row, t_ids
        tgt_str = self.codec.decode_target(t_ids)
        if old_read not in tgt_str:
            return s_row, t_ids
        rand_read = self._rand_reading(int(s_row[1, 0]), int(s_row[2, 0]))
        new_tgt_str = tgt_str.replace(old_read, rand_read, 1)
        new_t_ids = [int(x) for x in self.codec.encode_target(new_tgt_str) if int(x) >= 4]
        # Build new src_row with rand_read bytes between <ovr_sep> and <ovr_end>
        read_chars = []
        for ch in rand_read:
            cb = ch.encode("utf-8")[:4]
            row4 = [0, 0, 0, 0]
            for k, b in enumerate(cb):
                row4[k] = b + off
            read_chars.append(row4)
        new_s = np.concatenate(
            [s_row[: sep + 1], np.array(read_chars, dtype=np.int64), s_row[end:]],
            axis=0,
        )
        if len(new_s) <= 192 and (len(new_s) - 3) * self.upsample >= len(new_t_ids) + 2:
            return new_s, new_t_ids
        return s_row, t_ids

    def _synth_en_ctx_override(self, fmt: str, s_row: np.ndarray, t_row: np.ndarray) -> tuple[np.ndarray, list[int]]:
        """Synthesize 1-2 in-sentence random overrides for en/arpabet or en/ipa using exact codec.encode_input."""
        t_ids = [int(x) for x in t_row if int(x) >= 4]
        if 4 in s_row[:, 0]:
            return s_row, t_ids
        off = self.codec.enc_byte_offset
        bs = [int(b) - off for row in s_row[3 : len(s_row) - 1] for b in row if off <= int(b) < off + 256]
        text = bytes(bs).decode("utf-8", "ignore").strip()
        tgt_str = self.codec.decode_target(t_ids)
        if not text or not tgt_str:
            return s_row, t_ids

        src_toks = re.findall(r"[A-Za-z][A-Za-z'-]*|[.,!?;:]", text)
        if fmt == "arpabet":
            # Split ARPAbet target into word chunks and punctuation tokens preserving separators
            parts = re.split(r"(\s*/\s*|\s+[.,!?;:]|[.,!?;:]\s+)", tgt_str)
            # Extract non-separator tokens with their positions in parts
            tgt_idx = [i for i, tok in enumerate(parts) if tok.strip() and tok.strip() != "/"]
            # Handle trailing punct attached like "S OW1 ," -> split cleanly
            if len(tgt_idx) != len(src_toks):
                # Fallback: simple space-word alignment when no internal punctuation
                w_src = text.split()
                w_tgt = [x.strip() for x in tgt_str.split(" / ")]
                if len(w_src) == len(w_tgt) and len(w_src) >= 3:
                    cands = []
                    for i, w in enumerate(w_src):
                        m = re.fullmatch(r"([A-Za-z]{2,})([.,!?;:]?)", w)
                        if m:
                            cands.append((i, m.group(1), m.group(2)))
                    if cands:
                        k = min(len(cands), int(self.rng.integers(1, 3)))
                        pick_i = self.rng.choice(len(cands), size=k, replace=False).tolist()
                        rules = []
                        seen_w = set()
                        for pi in pick_i:
                            idx, core, punct = cands[pi]
                            if core in seen_w or sum(1 for x in w_src if x.strip(".,!?;:") == core) != 1:
                                continue
                            seen_w.add(core)
                            rr = self._rand_reading(17, 28)
                            w_tgt[idx] = f"{rr} {punct}" if punct else rr
                            rules.append(OverrideRule(core, rr))
                        if rules:
                            new_s = np.array(self.codec.encode_input(text, "en", "arpabet", rules), dtype=np.int64)
                            new_t = [int(x) for x in self.codec.encode_target(" / ".join(w_tgt)) if int(x) >= 4]
                            if len(new_s) <= 192 and (len(new_s) - 3) * self.upsample >= len(new_t) + 2:
                                return new_s, new_t
                return s_row, t_ids
            cands = [i for i, w in enumerate(src_toks) if re.fullmatch(r"[A-Za-z]{2,}", w) and src_toks.count(w) == 1]
            if not cands:
                return s_row, t_ids
            k = min(len(cands), int(self.rng.integers(1, 3)))
            picks = self.rng.choice(cands, size=k, replace=False).tolist()
            rules = []
            for ci in picks:
                w = src_toks[ci]
                rr = self._rand_reading(17, 28)
                parts[tgt_idx[ci]] = rr
                rules.append(OverrideRule(w, rr))
            new_s = np.array(self.codec.encode_input(text, "en", "arpabet", rules), dtype=np.int64)
            new_t = [int(x) for x in self.codec.encode_target("".join(parts)) if int(x) >= 4]
            if len(new_s) <= 192 and (len(new_s) - 3) * self.upsample >= len(new_t) + 2:
                return new_s, new_t
            return s_row, t_ids
        else:
            # en/ipa: space-separated tokens
            tgt_toks = tgt_str.split()
            if len(tgt_toks) != len(src_toks) or len(src_toks) < 3:
                return s_row, t_ids
            cands = [i for i, w in enumerate(src_toks) if re.fullmatch(r"[A-Za-z]{2,}", w) and src_toks.count(w) == 1]
            if not cands:
                return s_row, t_ids
            k = min(len(cands), int(self.rng.integers(1, 3)))
            picks = self.rng.choice(cands, size=k, replace=False).tolist()
            rules = []
            for ci in picks:
                w = src_toks[ci]
                rr = self._rand_reading(17, 27)
                tgt_toks[ci] = rr
                rules.append(OverrideRule(w, rr))
            new_s = np.array(self.codec.encode_input(text, "en", "ipa", rules), dtype=np.int64)
            new_t = [int(x) for x in self.codec.encode_target(" ".join(tgt_toks)) if int(x) >= 4]
            if len(new_s) <= 192 and (len(new_s) - 3) * self.upsample >= len(new_t) + 2:
                return new_s, new_t
            return s_row, t_ids

    def _synth_zh_ctx_override(self, s_row: np.ndarray, t_row: np.ndarray) -> tuple[np.ndarray, list[int]]:
        """Synthesize 1-2 in-sentence random pinyin overrides on zh_g2pw_107k."""
        t_ids = [int(x) for x in t_row if int(x) >= 4]
        sl = int((s_row[:, 0] != 0).sum())
        if sl < 8:
            return s_row[:sl], t_ids
        off = self.codec.enc_byte_offset
        bs = [int(b) - off for row in s_row[3 : sl - 1] for b in row if off <= int(b) < off + 256]
        text = bytes(bs).decode("utf-8", "ignore").strip()
        tgt_str = self.codec.decode_target(t_ids)
        chars = [c for c in text if not c.isspace()]
        py_toks = tgt_str.split()
        if len(chars) != len(py_toks) or len(chars) < 6 or text != "".join(chars):
            return s_row[:sl], t_ids
        # Pick 1-2 disjoint 2-3 CJK char spans that occur uniquely in text
        n = len(chars)
        k = int(self.rng.integers(1, 3))
        used = [False] * n
        rules: list[OverrideRule] = []
        new_py = list(py_toks)
        for _ in range(k * 4):
            if len(rules) >= k:
                break
            span_len = int(self.rng.integers(2, 4))
            a = int(self.rng.integers(0, n - span_len + 1))
            b = a + span_len
            if any(used[a:b]):
                continue
            sub = text[a:b]
            if not all("\u4e00" <= c <= "\u9fff" for c in sub) or text.count(sub) != 1:
                continue
            rand_pys = self.rng.choice(self._PINYIN_POOL, size=span_len).tolist()
            for idx in range(a, b):
                used[idx] = True
                new_py[idx] = rand_pys[idx - a]
            rules.append(OverrideRule(sub, " ".join(rand_pys)))
        if not rules:
            return s_row[:sl], t_ids
        new_s = np.array(self.codec.encode_input(text, "zh", "pinyin", rules), dtype=np.int64)
        new_t = [int(x) for x in self.codec.encode_target(" ".join(new_py)) if int(x) >= 4]
        if len(new_s) <= 192 and (len(new_s) - 3) * self.upsample >= len(new_t) + 2:
            return new_s, new_t
        return s_row[:sl], t_ids

    def sample(self):
        _, kind, payload, _ = self.sources[int(self.rng.choice(len(self.sources), p=self.probs))]
        B = self.batch_size
        if kind == "zh_ctx_ovr":
            s_arr, t_arr = payload
            idxs = self.rng.integers(0, len(s_arr), size=B)
            s_rows = []
            t_lists = []
            for idx in idxs.tolist():
                sr, tl_ids = self._synth_zh_ctx_override(s_arr[idx].astype(np.int64), t_arr[idx])
                if not tl_ids:
                    tl_ids = [4]
                s_rows.append(sr)
                t_lists.append(tl_ids)
            ms = max(len(x) for x in s_rows)
            src_np = np.zeros((B, ms, 4), dtype=np.int64)
            src_lens = np.zeros(B, dtype=np.int64)
            flat_tgts: list[int] = []
            tgt_lens: list[int] = []
            for j, (sr, tl_ids) in enumerate(zip(s_rows, t_lists)):
                src_np[j, : len(sr)] = sr
                src_lens[j] = len(sr)
                flat_tgts.extend(tl_ids)
                tgt_lens.append(len(tl_ids))
            return (
                torch.from_numpy(src_np),
                torch.from_numpy((src_lens - 3).clip(min=1) * self.upsample),
                torch.tensor(flat_tgts, dtype=torch.long),
                torch.tensor(tgt_lens, dtype=torch.long),
            )
        if kind == "en_ctx_ovr":
            s_rows = []
            t_lists = []
            for _ in range(B):
                fmt, p, valid = payload[int(self.rng.integers(0, len(payload)))]
                r = int(valid[int(self.rng.integers(0, len(valid)))])
                s0, sl, t0_, tl, _ = p.meta[r]
                sr, tl_ids = self._synth_en_ctx_override(fmt, p.src[s0 : s0 + sl].astype(np.int64), p.tgt[t0_ : t0_ + tl])
                if not tl_ids:
                    tl_ids = [4]
                s_rows.append(sr)
                t_lists.append(tl_ids)
            ms = max(len(x) for x in s_rows)
            src_np = np.zeros((B, ms, 4), dtype=np.int64)
            src_lens = np.zeros(B, dtype=np.int64)
            flat_tgts: list[int] = []
            tgt_lens: list[int] = []
            for j, (sr, tl_ids) in enumerate(zip(s_rows, t_lists)):
                src_np[j, : len(sr)] = sr
                src_lens[j] = len(sr)
                flat_tgts.extend(tl_ids)
                tgt_lens.append(len(tl_ids))
            return (
                torch.from_numpy(src_np),
                torch.from_numpy((src_lens - 3).clip(min=1) * self.upsample),
                torch.tensor(flat_tgts, dtype=torch.long),
                torch.tensor(tgt_lens, dtype=torch.long),
            )
        if kind == "pack_multi":
            p, valid = payload[int(self.rng.integers(0, len(payload)))]
            kind = "pack"
            payload = (p, valid)
        if kind == "ovr":
            bucket_list = payload
            s_rows = []
            t_lists = []
            for _ in range(B):
                _, rows = bucket_list[int(self.rng.integers(0, len(bucket_list)))]
                p, r = rows[int(self.rng.integers(0, len(rows)))]
                s0, sl, t0_, tl, _ = p.meta[r]
                sr, tl_ids = self._mutate_override_row(p.src[s0 : s0 + sl].astype(np.int64), p.tgt[t0_ : t0_ + tl])
                if not tl_ids:
                    tl_ids = [4]
                s_rows.append(sr)
                t_lists.append(tl_ids)
            ms = max(len(x) for x in s_rows)
            src_np = np.zeros((B, ms, 4), dtype=np.int64)
            src_lens = np.zeros(B, dtype=np.int64)
            flat_tgts: list[int] = []
            tgt_lens: list[int] = []
            for j, (sr, tl_ids) in enumerate(zip(s_rows, t_lists)):
                src_np[j, : len(sr)] = sr
                src_lens[j] = len(sr)
                flat_tgts.extend(tl_ids)
                tgt_lens.append(len(tl_ids))
            return (
                torch.from_numpy(src_np),
                torch.from_numpy((src_lens - 3).clip(min=1) * self.upsample),
                torch.tensor(flat_tgts, dtype=torch.long),
                torch.tensor(tgt_lens, dtype=torch.long),
            )
        if kind == "pack":
            p, valid = payload
            chosen = self.rng.choice(valid, size=B, replace=True)
            ms = int(p.meta[chosen, 1].max())
            mt = int(p.meta[chosen, 3].max())
            src_np = np.zeros((B, ms, 4), dtype=np.int64)
            tgt_np = np.zeros((B, mt), dtype=np.int64)
            src_lens = np.zeros(B, dtype=np.int64)
            for j, r in enumerate(chosen):
                s0, sl, t0_, tl, _ = p.meta[r]
                src_np[j, :sl] = p.src[s0 : s0 + sl]
                tgt_np[j, :tl] = p.tgt[t0_ : t0_ + tl]
                src_lens[j] = sl
        else:
            s_arr, t_arr = payload
            idx = self.rng.integers(0, len(s_arr), size=B)
            src_np = s_arr[idx].astype(np.int64)
            tgt_np = t_arr[idx].astype(np.int64)
            src_lens = (src_np[:, :, 0] != 0).sum(axis=1)
            ms = int(src_lens.max())
            src_np = src_np[:, :ms, :]

        flat_tgts = []
        tgt_lens = []
        for j in range(B):
            toks = self._expand_511(src_np[j, : src_lens[j]], [int(t) for t in tgt_np[j] if int(t) >= 4])
            if not toks:
                toks = [4]
            flat_tgts.extend(toks)
            tgt_lens.append(len(toks))

        return (
            torch.from_numpy(src_np),
            torch.from_numpy((src_lens - 3).clip(min=1) * self.upsample),
            torch.tensor(flat_tgts, dtype=torch.long),
            torch.tensor(tgt_lens, dtype=torch.long),
        )


class PrefetchStream:
    """Async CPU background prefetcher with pinned memory so GPU never waits on numpy sampling."""

    def __init__(self, stream: MultiPackNarStream, buf_size: int = 8):
        self._stream = stream
        self._q: queue.Queue = queue.Queue(maxsize=buf_size)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            batch = self._stream.sample()
            pinned = tuple(t.pin_memory() for t in batch)
            while not self._stop.is_set():
                try:
                    self._q.put(pinned, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def sample(self):
        return self._q.get()

    def close(self) -> None:
        self._stop.set()


def log_samples(model: UniG2PNarModel, codec: UniG2PCodec, device: str | torch.device = "cuda"):
    model.eval()
    samples = [
        ("ja", "kana_pron", "今日は図書館に行く。", []),
        ("ja", "kana_pron", "2026年12月15日に3冊買った。", []),
        ("ja", "kana_accent", "今日は図書館に行く。", []),
        ("ja", "kana_pron", "今日は図書館に行く。", [("図書館", "ほんのいえ")]),
        ("ja", "kana_pron", "hello", []),
        ("ja", "kana_pron", "今日は你好と言った。", []),
        ("ja", "kana_pron", "안녕하세요", []),
        ("en", "ipa", "He read the book yesterday.", []),
        ("en", "arpabet", "What you sow, you have to reap.", [("reap", "AH0 AY1 Z IH0")]),
        ("zh", "pinyin", "中国银行行长出席会议。", []),
        ("zh", "pinyin", "山西戴氏心意拳名人", [("山西戴", "qiu4 cui4 li4")]),
        ("ko", "ipa", "안녕하세요", []),
        ("pt", "ipa", "fornos", []),
        ("zh", "ipa", "中国", []),
        ("fr", "ipa", "bonjour le monde", []),
        ("de", "ipa", "guten tag", []),
        ("nl", "ipa", "goedemorgen", []),
        ("vi", "ipa", "xin chào", []),
        ("fi", "ipa", "hyvää päivää", []),
        ("yue", "ipa", "你好", []),
    ]
    with torch.no_grad():
        for lang, fmt, text, ovs in samples:
            if lang not in codec.langs:
                continue
            rules = [OverrideRule(s, r) for s, r in ovs]
            x = torch.tensor([codec.encode_input(text, lang, fmt, rules)], dtype=torch.int64, device=device)
            logits, _, routes = model(x, None)
            pred = codec.decode_target(ctc_greedy_decode(logits[0].argmax(-1).cpu().tolist(), blank_id=0))
            top_e = Counter(routes[-1][0].cpu().tolist()).most_common(2)
            print(f"    {lang}/{fmt:9s} | {text:18s} {('OVR' if ovs else '   ')} -> {pred} | e={top_e}", flush=True)
    model.train()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "runs/nar_v2_prod"))
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--aux-weight", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.998)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--resume", default="")
    p.add_argument("--warm-start", default="", help="Initialize model+ema from EMA weights of a prior checkpoint with fresh optimizer & step=0.")
    p.add_argument("--upcycle-from", default="", help="Sparse-upcycle from a smaller MoE checkpoint (e.g. 16->32 experts + Self-Cond CTC).")
    p.add_argument("--n-experts", type=int, default=16, help="Number of routed experts per MoE layer (16=64 total, 32=128 total).")
    p.add_argument("--n-refiner", type=int, default=2, help="Number of Refiner blocks after upsampling.")
    p.add_argument("--self-cond-ctc", action="store_true", help="Enable Layer-4 Self-Conditioned CTC + Intermediate CTC loss.")
    p.add_argument("--self-cond-layer2", type=int, default=-1, help="Optional 2nd self-conditioning encoder layer index (e.g. 5 for Layer 6).")
    p.add_argument("--inter-ctc-weight", type=float, default=0.3, help="Weight for intermediate CTC loss when --self-cond-ctc is enabled.")
    p.add_argument("--stage-cosine", action="store_true")
    p.add_argument("--seed", type=int, default=202602)
    p.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16", help="Autocast precision mode (bf16/fp16/none=FP32).")
    p.add_argument("--data-root", default=str(ROOT), help="Root directory containing data/ packs, NPZ files, and benchmarks manifest.")
    p.add_argument("--spec", default=str(SPEC_PATH), help="Path to spec.json.")
    p.add_argument("--no-onnx", action="store_true", help="Skip final INT8 ONNX export.")
    p.add_argument("--max-minutes", type=float, default=0.0, help="Gracefully stop, save, and export after this many minutes (0 = disabled).")
    p.add_argument("--prefetch", type=int, default=8, help="Async CPU prefetch queue depth (0 = synchronous).")
    args = p.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world_size > 1
    if ddp:
        torch.distributed.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed + rank)

    data_root = Path(args.data_root).resolve()
    spec = json.loads(Path(args.spec).read_text("utf-8"))
    codec = UniG2PCodec(spec)
    cfg = NarConfig(
        d_model=384, n_heads=6, n_layers=8,
        n_experts=args.n_experts, d_expert=768, d_shared=256,
        upsample=6, d_refiner=256, n_refiner=args.n_refiner, dropout=0.08,
        self_cond_ctc=args.self_cond_ctc,
        self_cond_layer2=args.self_cond_layer2,
    )
    raw_model = UniG2PNarModel(cfg).to(device)
    ema = copy.deepcopy(raw_model).eval().requires_grad_(False)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            raw_model,
            device_ids=[local_rank],
            find_unused_parameters=True,
        )
    else:
        model = raw_model
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.wd, fused=True)

    start_step = 0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_step = int(ck.get("step", 0))
        if rank == 0:
            print(f"Resumed from {args.resume} at step {start_step}", flush=True)
    elif args.warm_start and Path(args.warm_start).exists():
        ck = torch.load(args.warm_start, map_location=device, weights_only=False)
        src_sd = ck.get("ema", ck["model"])
        raw_model.load_state_dict(src_sd)
        ema.load_state_dict(src_sd)
        if rank == 0:
            print(f"Warm-started model+ema from {args.warm_start} (prior step={ck.get('step', '?')}) with fresh optimizer at step 0", flush=True)
    elif args.upcycle_from and Path(args.upcycle_from).exists():
        ck = torch.load(args.upcycle_from, map_location="cpu", weights_only=False)
        src_sd = ck.get("ema", ck["model"])
        copied, upcycled = upcycle_nar_state_dict(src_sd, raw_model, noise_std=1e-3, seed=args.seed)
        ema.load_state_dict(raw_model.state_dict())
        if rank == 0:
            print(
                f"Sparse-upcycled from {args.upcycle_from} (prior step={ck.get('step', '?')}) -> "
                f"n_experts={cfg.n_experts} self_cond_ctc={cfg.self_cond_ctc} (copied={copied}, upcycled={upcycled})",
                flush=True,
            )

    params = list(model.parameters())
    ema_params = list(ema.parameters())
    if rank == 0:
        print(
            f"UniG2P-NAR prod: params={sum(x.numel() for x in params):,} steps={start_step}->{args.steps} "
            f"batch={args.batch}x{args.grad_accum}={args.batch * args.grad_accum}",
            flush=True,
        )

    base_stream = MultiPackNarStream(
        codec,
        cfg.upsample,
        args.batch,
        args.seed + start_step + rank,
        data_root=data_root,
        verbose=(rank == 0),
    )
    stream = PrefetchStream(base_stream, buf_size=args.prefetch) if args.prefetch > 0 else base_stream
    t0 = time.perf_counter()
    tot_ctc = tot_aux = 0.0
    ema_alpha = 1.0 - args.ema ** 4
    accum = max(1, int(args.grad_accum))
    max_secs = args.max_minutes * 60.0 if args.max_minutes > 0 else 0.0

    if args.amp == "bf16":
        autocast_ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
    elif args.amp == "fp16":
        autocast_ctx = lambda: torch.autocast("cuda", dtype=torch.float16, cache_enabled=False)
    else:
        autocast_ctx = nullcontext
    scaler = torch.amp.GradScaler("cuda") if args.amp == "fp16" else None

    for step in range(start_step + 1, args.steps + 1):
        if args.stage_cosine and args.steps > start_step:
            lr_now = args.lr * factor(step - start_step - 1, args.steps - start_step, args.warmup, 0.10, 0.04)
        else:
            lr_now = args.lr * factor(step - 1, args.steps, args.warmup, 0.10, 0.04)
        opt.param_groups[0]["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        step_ctc = step_aux = 0.0
        for _ in range(accum):
            src_c, in_lens_c, tgts_c, tgt_lens_c = stream.sample()
            src = src_c.to(device, non_blocking=True)
            in_lens = in_lens_c.to(device, non_blocking=True)
            tgts = tgts_c.to(device, non_blocking=True)
            tgt_lens = tgt_lens_c.to(device, non_blocking=True)
            pad_mask = src[:, :, 0] == 0

            with autocast_ctx():
                if cfg.self_cond_ctc:
                    logits, aux_loss, _, inter_logits = model(src, pad_mask, return_inter=True)
                else:
                    logits, aux_loss, _ = model(src, pad_mask)
                    inter_logits = None
                log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
                ctc = F.ctc_loss(log_probs, tgts, in_lens, tgt_lens, blank=0, zero_infinity=True)
                if inter_logits is not None and args.inter_ctc_weight > 0:
                    inter_list = inter_logits if isinstance(inter_logits, list) else [inter_logits]
                    inter_ctc = sum(
                        F.ctc_loss(F.log_softmax(il.float(), dim=-1).transpose(0, 1), tgts, in_lens, tgt_lens, blank=0, zero_infinity=True)
                        for il in inter_list
                    ) / len(inter_list)
                    loss = (ctc + args.inter_ctc_weight * inter_ctc + args.aux_weight * aux_loss) / accum
                else:
                    loss = (ctc + args.aux_weight * aux_loss) / accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_ctc += float(ctc.detach()) / accum
            step_aux += float(aux_loss.detach()) / accum

        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        if rank == 0 and step % 4 == 0:
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, params, ema_alpha)

        tot_ctc += step_ctc
        tot_aux += step_aux

        if rank == 0 and (step % 500 == 0 or step == args.steps):
            dt = time.perf_counter() - t0
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            sps = ((step - start_step) * args.batch * accum * world_size) / max(dt, 1e-6)
            print(f"[{step:6d}/{args.steps}] {dt:6.1f}s ({sps:6.1f} ex/s) lr={lr_now:.5f} ctc={tot_ctc/500:.4f} aux={tot_aux/500:.4f} vram={vram_gb:.2f}GB", flush=True)
            tot_ctc = tot_aux = 0.0

        should_stop = False
        if max_secs > 0 and step % 100 == 0:
            flag = torch.tensor([1 if (rank == 0 and (time.perf_counter() - t0) >= max_secs) else 0], device=device)
            if ddp:
                torch.distributed.broadcast(flag, src=0)
            should_stop = bool(flag.item())

        if rank == 0 and (step % args.save_every == 0 or step == args.steps or should_stop):
            save_atomic(
                {"step": step, "cfg": cfg, "model": raw_model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict()},
                out / "latest.pt",
            )
            log_samples(ema, codec, device=device)

        if should_stop:
            if rank == 0:
                print(f"Reached --max-minutes={args.max_minutes:.1f}m cleanly at step {step}.", flush=True)
            break

    if isinstance(stream, PrefetchStream):
        stream.close()

    if rank == 0 and not args.no_onnx:
        try:
            onnx_path = export_nar_onnx(ema, spec, out / "unig2p_nar.int8.onnx", quantize_int8=True)
            print(f"Exported {onnx_path}: {onnx_path.stat().st_size:,} bytes ({onnx_path.stat().st_size/1e6:.2f} MB)", flush=True)
        except ImportError as e:
            print(f"Skipping ONNX export: missing dependency ({e}). Install onnx and onnxruntime.", flush=True)

    if ddp:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
