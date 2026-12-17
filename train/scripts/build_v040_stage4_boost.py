"""Build zero-leak v0.4.0 Stage 4 targeted boost datasets for EN OOV/homographs and JA heteronyms/pitch-accent."""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "train" / "scripts"))
sys.path.insert(0, str(ROOT / "runtime" / "python"))

from build_v040_boost import label_with_mecari, load_blocked_inputs, norm_key, pack_rows_to_npz
from tn_teacher import normalize_for_g2p
from unig2p_train.codec import UniG2PCodec

SPEC_PATH = ROOT / "spec" / "spec.json"
OUT_DIR = ROOT / "data" / "v040"
SEED = 20260417

VALID_ARPA = {
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH",
    "EH", "ER", "EY",
    "F", "G", "HH",
    "IH", "IY",
    "JH", "K", "L", "M", "N", "NG",
    "OW", "OY",
    "P", "R", "S", "SH", "T", "TH",
    "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
}
ARPA_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
PUNCT_TOKENS = {".", ",", "!", "?", ";", ":", "-", "'", '"'}


def is_valid_arpabet(reading: str) -> bool:
    toks = reading.strip().split()
    if not toks:
        return False
    has_phone = False
    for tok in toks:
        if tok in PUNCT_TOKENS:
            continue
        if tok[-1] in "012":
            base = tok[:-1]
            if base not in ARPA_VOWELS:
                return False
        else:
            if tok not in VALID_ARPA or tok in ARPA_VOWELS:
                return False
        has_phone = True
    return has_phone


def load_strict_blocked() -> set[str]:
    blocked = load_blocked_inputs()
    excl = ROOT / "data" / "benchmarks" / "_exclude_texts.txt"
    if excl.is_file():
        for line in excl.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                blocked.add(norm_key(line))
    return blocked


def build_en_s4_oov_homo(blocked: set[str], rng: random.Random) -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []
    seen_word_fmt: set[tuple[str, str]] = set()
    kept_counts: dict[str, int] = {}

    # 1. Public-domain Moby Pronunciator + CMUdict-derived inflections & compounds (strictly excluding libri)
    allowed_extra_groups = {
        "en:arpabet:moby",
        "en:ipa:moby",
        "en:arpabet:inflect",
        "en:ipa:inflect",
        "en:arpabet:compound",
        "en:ipa:compound",
    }
    p_extra = ROOT / "data" / "v4" / "en_extra.jsonl"
    if p_extra.is_file():
        with p_extra.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                grp = r.get("group", "")
                if grp not in allowed_extra_groups:
                    continue
                text = (r.get("text") or "").strip()
                fmt = (r.get("fmt") or "").strip()
                reading = (r.get("reading") or "").strip()
                if not text or not reading or fmt not in ("arpabet", "ipa"):
                    continue
                nk = norm_key(text)
                if nk in blocked or (nk, fmt) in seen_word_fmt:
                    continue
                if fmt == "arpabet" and not is_valid_arpabet(reading):
                    continue
                seen_word_fmt.add((nk, fmt))
                rows.append((text, "en", fmt, reading))
                kept_counts[grp] = kept_counts.get(grp, 0) + 1

    # 2. Morphological OOV analogies (CMUdict-derived)
    p_analogy = ROOT / "data" / "v4" / "en_analogy.jsonl"
    if p_analogy.is_file():
        with p_analogy.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                text = (r.get("text") or "").strip()
                fmt = (r.get("fmt") or "").strip()
                reading = (r.get("reading") or "").strip()
                if not text or not reading or fmt not in ("arpabet", "ipa"):
                    continue
                nk = norm_key(text)
                if nk in blocked or (nk, fmt) in seen_word_fmt:
                    continue
                if fmt == "arpabet" and not is_valid_arpabet(reading):
                    continue
                seen_word_fmt.add((nk, fmt))
                rows.append((text, "en", fmt, reading))
                kept_counts["analogy_" + fmt] = kept_counts.get("analogy_" + fmt, 0) + 1

    # 3. Contextual English homographs & morphological context sentences (upsampled 2x for strong context signal)
    ctx_files = [
        (ROOT / "data" / "clean" / "en_homographs_clean.jsonl", 2, "homographs_clean"),
        (ROOT / "data" / "clean" / "en_homographs_stage2.jsonl", 3, "homographs_s2"),
        (ROOT / "data" / "v4" / "en_context.jsonl", 1, "en_context"),
    ]
    seen_ctx: set[tuple[str, str]] = set()
    for path, mult, tag in ctx_files:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                text = (r.get("text") or "").strip()
                fmt = (r.get("fmt") or "").strip()
                reading = (r.get("reading") or "").strip()
                if not text or not reading or fmt not in ("arpabet", "ipa"):
                    continue
                nk = norm_key(text)
                if nk in blocked or (nk, fmt) in seen_ctx:
                    continue
                if fmt == "arpabet" and not is_valid_arpabet(reading):
                    continue
                seen_ctx.add((nk, fmt))
                for _ in range(mult):
                    rows.append((text, "en", fmt, reading))
                kept_counts[tag] = kept_counts.get(tag, 0) + mult

    print("[en_s4] breakdown:", json.dumps(kept_counts, indent=2), flush=True)
    return rows


def build_ja_s4_heteronym_accent(blocked: set[str], rng: random.Random) -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []
    kept_counts: dict[str, int] = {}

    # 1. Verified JA context heteronyms & hard negatives (upsampled 3x)
    het_files = [
        (ROOT / "data" / "clean" / "ja_context_heteronyms_verified.jsonl", 3, "ja_het_verified"),
        (ROOT / "data" / "clean" / "ja_hardneg_l4.jsonl", 4, "ja_hardneg_l4"),
        (ROOT / "data" / "clean" / "ja_hardneg_stage3.jsonl", 4, "ja_hardneg_s3"),
        (ROOT / "data" / "clean" / "ja_hardneg_stage4.jsonl", 4, "ja_hardneg_s4"),
        (ROOT / "data" / "clean" / "ja_targeted_stage2.jsonl", 3, "ja_targeted_s2"),
    ]
    seen_het: set[tuple[str, str]] = set()
    het_texts_for_accent: list[str] = []
    seen_het_text: set[str] = set()
    for path, mult, tag in het_files:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                text = (r.get("text") or "").strip()
                fmt = (r.get("fmt") or "").strip()
                reading = (r.get("reading") or "").strip()
                if not text or not reading or fmt not in ("kana", "kana_pron"):
                    continue
                nk = norm_key(text)
                if nk in blocked:
                    continue
                if (nk, fmt) not in seen_het:
                    seen_het.add((nk, fmt))
                    for _ in range(mult):
                        rows.append((text, "ja", fmt, reading))
                    kept_counts[tag] = kept_counts.get(tag, 0) + mult
                if nk not in seen_het_text:
                    seen_het_text.add(nk)
                    het_texts_for_accent.append(text)

    # 2. Sample 55,000 diverse Japanese sentences for fresh Apache-2.0 Mecari kana_accent + kana_pron distillation
    ja_pool: list[str] = []
    seen_pool: set[str] = set(seen_het_text)
    for src_file in [
        ROOT / "data" / "clean" / "ja_multisent_clean.jsonl",
        ROOT / "data" / "clean" / "ja_clean_noconflict.jsonl",
    ]:
        if not src_file.is_file():
            continue
        with src_file.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                text = (r.get("text") or "").strip()
                if not (8 <= len(text) <= 85):
                    continue
                if "\n" in text or "\t" in text:
                    continue
                # Must contain at least one Kanji/Kana
                if not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text):
                    continue
                nk = norm_key(text)
                if nk in blocked or nk in seen_pool:
                    continue
                seen_pool.add(nk)
                ja_pool.append(text)

    rng.shuffle(ja_pool)
    selected_pool = ja_pool[:40_000]
    all_mecari_texts = het_texts_for_accent + selected_pool
    print(
        f"[ja_s4] labeling {len(all_mecari_texts):,} sentences via Apache-2.0 Mecari WASM "
        f"({len(het_texts_for_accent):,} heteronyms + {len(selected_pool):,} general)...",
        flush=True,
    )

    # Parallelize Mecari WASM calls across 6 workers for fast labeling
    from concurrent.futures import ThreadPoolExecutor

    labeled_map: dict[str, dict] = {}
    chunk_size = 5_000
    chunks = [all_mecari_texts[i : i + chunk_size] for i in range(0, len(all_mecari_texts), chunk_size)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        for out in ex.map(label_with_mecari, chunks):
            for item in out:
                t = item.get("text", "")
                if t:
                    labeled_map[t] = item

    het_set = set(het_texts_for_accent)
    for text in all_mecari_texts:
        item = labeled_map.get(text)
        if not item:
            continue
        ka = (item.get("kana_accent") or "").strip()
        kp = (item.get("kana_pron") or "").strip()
        kn = (item.get("kana") or "").strip()
        if not ka or not kp:
            continue
        if text in het_set:
            # Add kana_accent (2x) for heteronym sentences
            rows.append((text, "ja", "kana_accent", ka))
            rows.append((text, "ja", "kana_accent", ka))
            kept_counts["het_mecari_accent"] = kept_counts.get("het_mecari_accent", 0) + 2
        else:
            # Emphasize kana_accent (100%) + kana_pron (35%) + kana (25%)
            rows.append((text, "ja", "kana_accent", ka))
            kept_counts["pool_kana_accent"] = kept_counts.get("pool_kana_accent", 0) + 1
            if rng.random() < 0.35:
                rows.append((text, "ja", "kana_pron", kp))
                kept_counts["pool_kana_pron"] = kept_counts.get("pool_kana_pron", 0) + 1
            if kn and rng.random() < 0.25:
                rows.append((text, "ja", "kana", kn))
                kept_counts["pool_kana"] = kept_counts.get("pool_kana", 0) + 1

    # Synthetic percentage/discount readings (strictly distinct from eval sentences)
    unit_samples = [
        ("会員は15%引きです。", "かいいんわじゅーごぱーせんとびきです."),
        ("本日限定で30%引きでした。", "ほんじつげんてーでさんじゅっぱーせんとびきでした."),
        ("50%引きのセールです。", "ごじゅっぱーせんとびきのせーるです."),
        ("消費税は8%です。", "しょーひぜーわはちぱーせんとです."),
    ]
    for raw, pron in unit_samples:
        normed = normalize_for_g2p(raw, "ja", "kana_pron")
        for s in {raw, normed}:
            if norm_key(s) not in blocked:
                for _ in range(15):
                    rows.append((s, "ja", "kana_pron", pron))

    print("[ja_s4] breakdown:", json.dumps(kept_counts, indent=2), flush=True)
    return rows


def main() -> None:
    only_ja = "--only-ja" in sys.argv
    rng = random.Random(SEED)
    codec = UniG2PCodec(json.loads(SPEC_PATH.read_text(encoding="utf-8")))
    blocked = load_strict_blocked()
    print(f"Loaded {len(blocked):,} strict blocked benchmark keys.", flush=True)

    en_out = OUT_DIR / "en_s4_oov_homo.npz"
    if not only_ja:
        en_rows = build_en_s4_oov_homo(blocked, rng)
        n_en, sk_en = pack_rows_to_npz(en_rows, codec, en_out, rng)
        print(f"Saved {en_out}: {n_en:,} rows (skipped={sk_en:,}), {en_out.stat().st_size / 1e6:.2f} MB", flush=True)
    else:
        import numpy as np
        d = np.load(en_out)
        print(f"Keeping existing {en_out}: {len(d['src']):,} rows, {en_out.stat().st_size / 1e6:.2f} MB", flush=True)

    ja_rows = build_ja_s4_heteronym_accent(blocked, rng)
    ja_out = OUT_DIR / "ja_s4_heteronym_accent.npz"
    n_ja, sk_ja = pack_rows_to_npz(ja_rows, codec, ja_out, rng)
    print(f"Saved {ja_out}: {n_ja:,} rows (skipped={sk_ja:,}), {ja_out.stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
