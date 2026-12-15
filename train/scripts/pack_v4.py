"""Pack the approved training sources into fixed, auditable binary arrays.

Mixed historical shards are never included wholesale. Only Spanish and
Brazilian Portuguese from multi_full may enter this experiment. Never
read the old CPP/EDICT/Korean Wiktionary or bootstrapped EN targets.
"""

from __future__ import annotations

import argparse
import array
import json
import random
import re
import struct
import sys
from collections import Counter
from pathlib import Path

from bench_splits import DATA, EXT, ROOT, Holdout, read_rows
from fetch_extended_benchmarks import sha256

sys.path.insert(0, str(ROOT / "train"))
from unig2p_train.codec import UniG2PCodec, OverrideRule
try:
    from unig2p_train.dataset import _random_fake_reading
except ImportError:
    _random_fake_reading = None

SPEC = ROOT / "spec/spec.json"
V4 = DATA / "v4"
# Fixed source map: the user can point a cache at another directory, but
# not accidentally add all files in data/clean via a wildcard.
BASE = {
    "v4/modern_ja": "modern", "v4/ko_ugt": "ko_spoken",
    "v4/zh_speech": "zh_spoken", "v4/zh_lexical": "zh_lex",
    "clean/ja_clean_noconflict": "literary", "clean/ja_context_heteronyms_verified": "ja_het",
    "clean/ja_targeted_stage2": "ja_het", "clean/ja_numerals_hardneg": "ja_het",
    "clean/ja_hardneg_l4": "ja_contrast", "clean/ja_hardneg_stage3": "ja_contrast",
    "clean/ja_hardneg_stage4": "ja_contrast",
    "clean/en_clean_noconflict": "english", "clean/en_homographs_clean": "en_pos",
    "clean/en_homographs_stage2": "en_sense", "clean/en_numbers_clean": "en_num",
    "clean/xling_clean": "mixed", "full/multi_full": "romance",
}
SUPPLEMENT = {
    "v4/ja_lexicon": "ja_dictionary",
    "v4/ja_numbers": "ja_numbers",
    "v4/zh_words": "zh_dictionary",
    "v4/zh_transcript": "zh_text",
    "v4/en_extra": "en_extended",
    "v4/ko_synth": "ko_generated",
}
COPY = {"v4/copy_train": "copy"}
CONTEXT = {
    "v4/ja_context": "ja_context", "v4/zh_context": "zh_context",
    "v4/en_context": "en_context", "v4/copy_en_context": "copy_context",
}
FAMILIES = {"v4/zh_natural": "zh_natural", "v4/en_analogy": "en_analogy"}
REPAIR = {"v41/repair": "repair"}
SETS = {"senses": {"v41/senses":"senses"}, "repair": REPAIR, "base": BASE, "supplement": SUPPLEMENT, "copy": COPY, "context": CONTEXT, "families": FAMILIES}
COPY_GROUPS = {"inline_copy", "inline_context"}
APPROVED_GROUPS = {
    "senses": {"en:ipa:sense":"en_new_sense", "ja:kana:compound":"ja_contextual_word"},
    "repair": {"en:ipa:focus":"en_focus", "en:ipa:context":"en_diverse",
               "ja:kana:focus":"ja_focus", "ja:kana:context":"ja_diverse",
               "ja:ipa:broad":"ja_broad", "zh:ipa:broad":"zh_broad"},
    "zh_natural": {"zh:pinyin:natural": "zh_natural"},
    "en_analogy": {f"en:{fmt}:analogy": "en_analogy" for fmt in ("ipa","arpabet")},
    "ja_dictionary": {
        "ja:ipa:lexical": "ja_ipa_word", "ja:ipa:lexical_sequence": "ja_ipa_seq",
        "ja:kana:lexical": "ja_lex_kana", "ja:kana_pron:lexical": "ja_lex_pron",
    },
    "ja_numbers": {"ja:kana:numeric": "ja_num", "ja:kana_pron:numeric": "ja_num"},
    "zh_dictionary": {
        "zh:ipa:lexicon": "zh_ipa_word", "zh:pinyin:lexicon": "zh_lex_word",
        "zh:pinyin_pron:lexicon": "zh_pron_word",
    },
    "zh_text": {
        "zh:pinyin:transcript": "zh_asr", "zh:pinyin:mixed": "zh_mixed",
        "zh:ipa:transcript": "zh_ipa_sent",
    },
    "en_extended": {f"en:{fmt}:{kind}": f"en_{kind}"
                    for fmt in ("ipa", "arpabet") for kind in ("moby", "libri", "inflect", "compound")},
    "ko_generated": {"ko:ipa:phonotactics": "ko_phonotactics", "ko:ipa:noisy": "ko_noisy"},
    "ja_context": {f"ja:{fmt}:{kind}": f"ja_{kind}" for fmt in ("kana", "kana_pron")
                   for kind in ("letters","phrase","count")},
    "zh_context": {"zh:pinyin:phrases": "zh_phrases", "zh:pinyin:contrast": "zh_contrast",
                   "zh:ipa:phrases": "zh_ipa_phrases"},
    "en_context": {"en:ipa:grammar":"en_grammar", "en:ipa:morphology":"en_morph",
                   "en:arpabet:morphology":"en_morph"},
}


def group_for(base, row):
    lang, fmt, orig = row["lang"], row["fmt"], row["group"]
    if base in ("copy", "copy_context"):
        if orig != "copy" or not row.get("overrides"):
            raise ValueError("Only explicit copy examples belong here")
        if base == "copy_context":
            if lang != "en" or fmt not in ("ipa","arpabet"):
                raise ValueError("Unexpected English override source")
            return "inline_context"
        return "inline_copy"
    if base in APPROVED_GROUPS:
        if orig not in APPROVED_GROUPS[base] or not orig.startswith(f"{lang}:{fmt}:"):
            raise ValueError(f"Incompatible group {orig} for {base}")
        return APPROVED_GROUPS[base][orig]
    if base == "romance":
        if (lang, fmt) not in (("es", "ipa"), ("pt", "ipa")) or orig not in (
                f"{lang}:ipa:word", f"{lang}:ipa:sent"):
            return None
        return orig.replace(":ipa:", "_")
    if base == "english":
        return orig.replace(":", "_")
    if base in ("literary", "modern"):
        if base == "literary" and re.search("[0-9０-９]", row["text"]):
            # Earlier Sudachi-only labels often omit numbers.
            return None
        return base + "_" + fmt
    if base in ("ko_spoken", "zh_lex", "zh_spoken") and orig != {
            "ko_spoken": "ko:ipa:ugt", "zh_lex": "zh:pinyin:lexical",
            "zh_spoken": "zh:pinyin_pron:aishell3"}[base]:
        raise ValueError(f"Unexpected source {orig}")
    return base


def augment(row, rng):
    text, target, fmt = row["text"], row["reading"], row["fmt"]
    if fmt == "kana_accent":
        return
    if "spans" in row:
        spans = [(s["surface"], s["reading"]) for s in row["spans"]]
    elif row["lang"] == "zh" and len(text) == len(target.split()):
        spans = list(zip(text, target.split()))
    elif row["lang"] == "ko" and len(text.split()) == len(target.split()):
        spans = list(zip(text.split(), target.split()))
    else:
        return
    rng.shuffle(spans)
    rules = []
    count = 2 if rng.random() < 0.25 else 1
    for s, phone in spans:
        if (not s or not phone or text.count(s) != 1 or target.count(phone) != 1
                or any(r.surface in s or s in r.surface for r in rules)):
            continue
        replacement = _random_fake_reading(fmt, rng) if rng.random() < 0.80 else phone
        target = target.replace(phone, replacement, 1)
        rules.append(OverrideRule(s, replacement))
        if len(rules) >= count:
            break
    if rules:
        return target, rules


def contrast_focus(row):
    if "focus" in row:
        return row["focus"]
    if "alt" not in row:
        return []
    a, b = row["reading"], row["alt"]
    left = right = 0
    while left < min(len(a), len(b)) and a[left] == b[left]:
        left += 1
    while right < min(len(a), len(b))-left and a[len(a)-right-1] == b[len(b)-right-1]:
        right += 1
    return [[max(0, left-1), min(len(a), len(a)-right+1)]]


def pack(root, sources, seed, override_prob):
    if sys.byteorder != "little":
        raise RuntimeError("packed format requires little-endian uint16")
    codec = UniG2PCodec.from_file(SPEC)
    from unig2p_train.model_v4 import COPY_NEXT
    gate = Holdout.from_dir()
    manifest = json.loads((EXT / "manifest.json").read_text("utf-8"))
    for name in ("inputs", "oov"):
        if sha256(EXT / f"_{name}.txt") != manifest[f"{name}_sha256"]:
            raise ValueError(f"Changed holdout {name}")
    root.mkdir(parents=True, exist_ok=True)
    groups, stats, files = {}, Counter(), {}
    rng = random.Random(seed)
    src_pos = tgt_pos = 0
    sfile, tfile, wfile, mfile = paths = [root / (name + ".tmp") for name in ["source", "target", "weight", "meta"]]
    with sfile.open("wb") as sf, tfile.open("wb") as tf, wfile.open("wb") as wf, mfile.open("wb") as mf:
        def record(group, row, target, rules=(), focus=()):
            nonlocal src_pos, tgt_pos
            src = codec.encode_input(row["text"], row["lang"], row["fmt"], overrides=rules, max_len=10000)
            if group in COPY_GROUPS:
                pieces = target.split("\ufffc")
                if len(pieces) != len(rules)+1 or sum(s[0] == codec.ovr_start_id for s in src) != len(rules):
                    raise ValueError("Inconsistent copy count")
                tgt = [codec.dec_bos_id]
                for j, piece in enumerate(pieces):
                    if j:
                        tgt.append(COPY_NEXT)
                    tgt.extend(codec.encode_target(piece, max_len=10000)[1:-1])
                tgt.append(codec.dec_eos_id)
            else:
                tgt = codec.encode_target(target, max_len=10000)
            if len(src) > codec.enc_max_len or len(tgt) > codec.dec_max_len or len(tgt) <= 2:
                stats["_length_or_empty"] += 1
                return
            g = groups.setdefault(group, len(groups))
            weights = bytearray([1] * (len(tgt)-1))
            if group in COPY_GROUPS:
                for j, token in enumerate(tgt[1:]):
                    if token == COPY_NEXT:
                        weights[j] = 4
            for a, b in focus:
                if not (0 <= a < b <= len(target)):
                    raise ValueError((a, b, target))
                lo = len(codec.encode_target(target[:a], max_len=10000))-2
                hi = len(codec.encode_target(target[:b], max_len=10000))-2
                weights[lo:hi] = bytes([8]) * (hi-lo)
            sf.write(array.array("H", (v for slot in src for v in slot)))
            tf.write(array.array("H", tgt))
            wf.write(weights + b"\0")
            mf.write(struct.pack("<5I", src_pos, len(src), tgt_pos, len(tgt)-1, g))
            stats[group] += 1
            src_pos += len(src)
            tgt_pos += len(tgt)
        for name, base in sources.items():
            path = DATA / (name+".jsonl")
            cnt = Counter()
            for row in read_rows(path):
                group = group_for(base, row)
                if not group:
                    cnt["source_or_quality_filtered"] += 1
                    continue
                if gate.excludes(row["text"]):
                    cnt["blocked"] += 1
                    continue
                cnt["eligible"] += 1
                if group in COPY_GROUPS:
                    rules = [OverrideRule(**o) for o in row["overrides"]]
                    record(group, row, row["reading"], rules=rules)
                    continue
                record(group, row, row["reading"], focus=contrast_focus(row))
                if rng.random() < override_prob:
                    override = augment(row, rng)
                    if override:
                        record("override", row, *override)
            files[name] = {**cnt, "sha256": sha256(path)}
            print(name, dict(cnt), flush=True)
    for p in paths:
        p.replace(p.with_suffix(".bin"))
    metadata = {"schema": 1, "seed": seed, "override_probability": override_prob, "groups": groups,
                "counts": stats, "sources": files, "spec_sha256": sha256(SPEC),
                "manifest_sha256": sha256(EXT / "manifest.json"),
                "files": {p.stem: sha256(p.with_suffix(".bin")) for p in paths}}
    (root / "index.json").write_text(json.dumps(metadata, indent=2) + "\n", "utf-8")
    print("Packed", dict(stats), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--source", choices=tuple(SETS), default="base")
    ap.add_argument("--seed", type=int, default=421)
    ap.add_argument("--override-prob", type=float, default=0.21)
    opts = ap.parse_args()
    pack(opts.out or V4 / ("pack_"+opts.source), SETS[opts.source], opts.seed, opts.override_prob)
