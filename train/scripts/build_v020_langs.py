"""Build clean MIT-licensed datasets for the four new v0.2.0 languages (fr/de/nl/vi).

Outputs:
  data/benchmarks_raw/ipa_dict/{fr_FR,de,nl,vi_N}.txt   (download cache)
  data/benchmarks/{fr,de,nl,vi}_ipa_dict.jsonl           (1,000 test words)
  data/benchmarks/{fr,de,nl,vi}_ipa_dict_dev.jsonl       (1,000 dev words)
  data/v020/new_langs_train.npz                          (lexicon + sentences + overrides)
"""

from __future__ import annotations

import json
import random
import re
import sys
import unicodedata
import urllib.request
from array import array
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train"))
from unig2p_train.codec import OverrideRule, UniG2PCodec  # noqa: E402

RAW_DIR = ROOT / "data" / "benchmarks_raw" / "ipa_dict"
BENCH_DIR = ROOT / "data" / "benchmarks"
NPZ_PATH = ROOT / "data" / "v020" / "new_langs_train.npz"
SPEC_PATH = ROOT / "spec" / "spec.json"

GITHUB_BASE = "https://raw.githubusercontent.com/open-dict-data/ipa-dict/master/"
# lang -> (remote filename, local raw filename)
LANGS: dict[str, tuple[str, str]] = {
    "fr": ("fr_FR.txt", "fr_FR.txt"),
    "de": ("de.txt", "de.txt"),
    "nl": ("nl.txt", "nl.txt"),
    "vi": ("vi_N.txt", "vi_N.txt"),
}

SEED = 42
HELDOUT_PER_SPLIT = 1000
MAX_LEXICON = 120_000
N_SENTENCES = 25_000
N_OVERRIDES = 4_000
SYNTH_MAX_SRC_LEN = 96
DEC_CONTENT_IDS = 4  # decoder tokens >= 4 are content tokens (BOS=1, EOS=2)

PUNCT_CHARS = set(",.!?;:()[]{}\"|<>/\\")
IPA_POOL = "pbtdkɡfvθðszʃʒmnŋlɹʎjwviɪeɛæɑɔoʊuʌəɝɚøœɲɥʁχçɐɞɨɯɤˈˌ"


def word_key(text: str) -> str:
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).lower())


def download_if_needed(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {dest.relative_to(ROOT)}", flush=True)
    urllib.request.urlretrieve(url, dest)


def verify_license() -> None:
    url = GITHUB_BASE + "LICENSE"
    text = urllib.request.urlopen(url, timeout=60).read().decode("utf-8")
    if "MIT License" not in text or "Permission is hereby granted, free of charge" not in text:
        raise RuntimeError(f"Unexpected license content at {url}")
    print(f"[license] verified MIT License at {url}", flush=True)


def fetch_raw_dicts() -> None:
    verify_license()
    for _lang, (remote, local) in LANGS.items():
        download_if_needed(GITHUB_BASE + "data/" + remote, RAW_DIR / local)


def parse_dictionary(path: Path) -> dict[str, tuple[str, str]]:
    """Parse `word\\t/ipa1/, /ipa2/` lines; keep first pronunciation per lowercase key."""
    entries: dict[str, tuple[str, str]] = {}
    skipped = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        parts = raw.split("\t")
        if len(parts) != 2:
            skipped += 1
            continue
        word, ipa_field = parts
        word = unicodedata.normalize("NFC", word)
        match = re.match(r"^/([^/]*)/", ipa_field.strip())
        if not match:
            skipped += 1
            continue
        ipa = unicodedata.normalize("NFC", match.group(1).strip())
        if not word or not ipa:
            skipped += 1
            continue
        key = word_key(word)
        if key not in entries:
            entries[key] = (word, ipa)
    print(f"[parse] {path.name}: {len(entries)} unique lowercase keys ({skipped} skipped lines)", flush=True)
    return entries


def write_benchmark(lang: str, split: str, items: list[tuple[str, str]]) -> list[dict]:
    is_dev = split == "dev"
    category = f"{lang}_ipa_dict"
    rows = []
    for i, (_key, (word, ipa)) in enumerate(items):
        ident = f"{lang}_ipa_dict_dev_{i:04d}" if is_dev else f"{lang}_ipa_dict_{i:04d}"
        rows.append(
            {
                "id": ident,
                "lang": lang,
                "fmt": "ipa",
                "category": category,
                "text": unicodedata.normalize("NFC", word),
                "expected": unicodedata.normalize("NFC", ipa),
            }
        )
    path = BENCH_DIR / (f"{lang}_ipa_dict_dev.jsonl" if is_dev else f"{lang}_ipa_dict.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
    print(f"[bench] wrote {path.relative_to(ROOT)} ({len(rows)} rows, split={split})", flush=True)
    return rows


def is_clean_sentence_word(word: str) -> bool:
    if not word or not any(ch.isalpha() for ch in word):
        return False
    if any(ch.isspace() for ch in word):
        return False
    if any(ch in PUNCT_CHARS or ord(ch) < 32 for ch in word):
        return False
    return all(ch.isalpha() or ch in "'-\u2019" for ch in word)


def make_sentence(
    rng: random.Random, pool: list[tuple[str, str]]
) -> tuple[str, list[str], list[str], list[bool], str | None]:
    n = rng.randint(2, 8)
    chosen = [rng.choice(pool) for _ in range(n)]
    surfaces: list[str] = []
    readings: list[str] = []
    for i, (word, ipa) in enumerate(chosen):
        surface = word
        if i == 0 and rng.random() < 0.5:
            surface = surface[0].upper() + surface[1:]
        surfaces.append(surface)
        readings.append(ipa)
    commas = [i < n - 1 and rng.random() < 0.07 for i in range(n)]
    r = rng.random()
    final_punc = "." if r < 0.30 else ("?" if r < 0.36 else ("!" if r < 0.42 else None))
    parts = [surface + ("," if commas[i] else "") for i, surface in enumerate(surfaces)]
    if final_punc:
        parts[-1] += final_punc
    text = unicodedata.normalize("NFC", " ".join(parts))
    return text, surfaces, readings, commas, final_punc


def heldout_phrase_map(keys: set[str]) -> dict[int, set[tuple[str, ...]]]:
    phrases: dict[int, set[tuple[str, ...]]] = {}
    for key in keys:
        tokens = tuple(key.split())
        if len(tokens) > 1:
            phrases.setdefault(len(tokens), set()).add(tokens)
    return phrases


def contains_heldout_phrase(
    surfaces: list[str], phrases: dict[int, set[tuple[str, ...]]]
) -> bool:
    tokens = [word_key(surface) for surface in surfaces]
    n = len(tokens)
    for length, spans in phrases.items():
        if length > n:
            continue
        for start in range(n - length + 1):
            if tuple(tokens[start : start + length]) in spans:
                return True
    return False


def render_sentence(
    readings: list[str],
    commas: list[bool],
    final_punc: str | None,
    replace_index: int | None = None,
    replacement: str | None = None,
) -> str:
    tokens: list[str] = []
    for i, reading in enumerate(readings):
        tokens.append(replacement if i == replace_index else reading)
        if commas[i]:
            tokens.append(",")
    if final_punc:
        tokens.append(final_punc)
    return unicodedata.normalize("NFC", " ".join(tokens))


class RowBuffer:
    """Compact flat uint16 buffers for encoded source/target rows before padding."""

    def __init__(self, codec: UniG2PCodec) -> None:
        self.codec = codec
        self.src = array("H")
        self.tgt = array("H")  # content tokens only (BOS/EOS added when materializing)
        self.src_lens = array("H")
        self.tgt_lens = array("H")
        self.counts: dict[tuple[str, str], int] = {}

    def add(
        self,
        lang: str,
        kind: str,
        text: str,
        expected: str,
        overrides: tuple[OverrideRule, ...] = (),
        max_src_len: int | None = None,
    ) -> bool:
        text = unicodedata.normalize("NFC", text)
        expected = unicodedata.normalize("NFC", expected)
        src = self.codec.encode_input(
            text, lang, "ipa", overrides=list(overrides) if overrides else None, max_len=10000
        )
        encoded_tgt = self.codec.encode_target(expected, max_len=10000)
        content = encoded_tgt[1:-1]
        src_len = len(src)
        tgt_len = len(content)
        if src_len > self.codec.enc_max_len or tgt_len > 254:
            return False
        if (src_len - 3) * 6 < tgt_len + 2:
            return False
        if max_src_len is not None and src_len > max_src_len:
            return False
        if overrides:
            if sum(1 for slot in src if slot[0] == self.codec.ovr_start_id) != 1:
                raise ValueError(f"Expected exactly one inline override in {text!r}")
        if content and min(content) < DEC_CONTENT_IDS:
            raise ValueError(f"Unexpected special token in target for {expected!r}")
        for slot in src:
            self.src.extend(slot)
        self.tgt.extend(content)
        self.src_lens.append(src_len)
        self.tgt_lens.append(tgt_len)
        key = (lang, kind)
        self.counts[key] = self.counts.get(key, 0) + 1
        return True


def build_language(
    lang: str,
    entries: dict[str, tuple[str, str]],
    buf: RowBuffer,
) -> dict[str, int]:
    keys = sorted(entries)
    rng = random.Random(SEED)
    rng.shuffle(keys)
    if len(keys) < 2 * HELDOUT_PER_SPLIT:
        raise ValueError(f"{lang}: only {len(keys)} unique words; need >= {2 * HELDOUT_PER_SPLIT}")
    test_keys = keys[:HELDOUT_PER_SPLIT]
    dev_keys = keys[HELDOUT_PER_SPLIT : 2 * HELDOUT_PER_SPLIT]
    train_keys = keys[2 * HELDOUT_PER_SPLIT :]

    train_rng = random.Random(SEED)
    train_rng.shuffle(train_keys)
    train_keys = train_keys[:MAX_LEXICON]

    train_set = set(train_keys)
    dev_set = set(dev_keys)
    test_set = set(test_keys)
    if (train_set & dev_set) or (train_set & test_set) or (dev_set & test_set):
        raise ValueError(f"{lang}: split overlap detected")

    test_items = [(k, entries[k]) for k in test_keys]
    dev_items = [(k, entries[k]) for k in dev_keys]
    write_benchmark(lang, "test", test_items)
    write_benchmark(lang, "dev", dev_items)
    print(
        f"[split:{lang}] unique={len(keys)} train={len(train_keys)} dev={len(dev_keys)} "
        f"test={len(test_keys)} overlap(train,dev)={len(train_set & dev_set)} "
        f"overlap(train,test)={len(train_set & test_set)} overlap(dev,test)={len(dev_set & test_set)}",
        flush=True,
    )

    # a) Single-word / single-entry lexicon rows
    for key in train_keys:
        word, ipa = entries[key]
        if not buf.add(lang, "lexicon", word, ipa):
            raise ValueError(f"{lang}: lexicon row rejected: {word!r} -> {ipa!r}")

    # Clean single-token pool for synthetic sentences and overrides
    pool = [
        entries[key]
        for key in train_keys
        if is_clean_sentence_word(entries[key][0])
    ]
    if len(pool) < 100:
        raise ValueError(f"{lang}: sentence pool too small ({len(pool)})")
    heldout_keys = dev_set | test_set
    heldout_phrases = heldout_phrase_map(heldout_keys)
    syn_rng = random.Random(SEED)

    # b) Synthetic multi-word sentences
    sentence_count = 0
    while sentence_count < N_SENTENCES:
        text, surfaces, readings, commas, final_punc = make_sentence(syn_rng, pool)
        if word_key(text) in heldout_keys or contains_heldout_phrase(surfaces, heldout_phrases):
            continue
        expected = render_sentence(readings, commas, final_punc)
        if buf.add(lang, "sentence", text, expected, max_src_len=SYNTH_MAX_SRC_LEN):
            sentence_count += 1

    # c) Synthetic inline override sentences
    ipa_chars = sorted(
        set(IPA_POOL) | set("".join(ipa for _, ipa in pool))
    )
    override_count = 0
    while override_count < N_OVERRIDES:
        text, surfaces, readings, commas, final_punc = make_sentence(syn_rng, pool)
        if word_key(text) in heldout_keys or contains_heldout_phrase(surfaces, heldout_phrases):
            continue
        candidates = [i for i, surface in enumerate(surfaces) if text.count(surface) == 1]
        if not candidates:
            continue
        idx = syn_rng.choice(candidates)
        surface = surfaces[idx]
        original = readings[idx]
        reading = original
        for _ in range(20):
            reading = "".join(syn_rng.choice(ipa_chars) for _ in range(syn_rng.randint(3, 9)))
            if reading != original:
                break
        if reading == original:
            continue
        expected = render_sentence(readings, commas, final_punc, replace_index=idx, replacement=reading)
        if buf.add(
            lang,
            "override",
            text,
            expected,
            overrides=(OverrideRule(surface, reading),),
            max_src_len=SYNTH_MAX_SRC_LEN,
        ):
            override_count += 1

    stats = {
        "lexicon": buf.counts.get((lang, "lexicon"), 0),
        "sentence": buf.counts.get((lang, "sentence"), 0),
        "override": buf.counts.get((lang, "override"), 0),
    }
    print(f"[rows:{lang}] {stats}", flush=True)
    return stats


def materialize_and_save(buf: RowBuffer) -> None:
    n = len(buf.src_lens)
    if n == 0 or n != len(buf.tgt_lens):
        raise ValueError("Empty or inconsistent row buffers")
    max_src_len = max(buf.src_lens)
    if max_src_len > 192:
        raise ValueError(f"max_src_len {max_src_len} exceeds encoder limit")

    src_lens = np.frombuffer(buf.src_lens, dtype=np.uint16).astype(np.int64)
    tgt_lens = np.frombuffer(buf.tgt_lens, dtype=np.uint16).astype(np.int64)
    flat_src = np.frombuffer(buf.src, dtype=np.uint16)
    flat_tgt = np.frombuffer(buf.tgt, dtype=np.uint16)
    src_offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(src_lens * 4, out=src_offsets[1:])
    tgt_offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(tgt_lens, out=tgt_offsets[1:])

    order = list(range(n))
    random.Random(SEED).shuffle(order)
    print(f"[npz] materializing N={n:,} max_src_len={max_src_len} shuffled(seed={SEED})", flush=True)

    src_np = np.zeros((n, max_src_len, 4), dtype=np.uint16)
    tgt_np = np.zeros((n, 256), dtype=np.uint16)
    for new_i, old_i in enumerate(order):
        sl = int(src_lens[old_i])
        tl = int(tgt_lens[old_i])
        s0 = int(src_offsets[old_i])
        src_np[new_i, :sl] = flat_src[s0 : s0 + sl * 4].reshape(sl, 4)
        t0 = int(tgt_offsets[old_i])
        tgt_np[new_i, 0] = 1  # BOS
        tgt_np[new_i, 1 : 1 + tl] = flat_tgt[t0 : t0 + tl]
        tgt_np[new_i, 1 + tl] = 2  # EOS

    # Free flat buffers before compression
    del buf.src, buf.tgt, buf.src_lens, buf.tgt_lens
    del flat_src, flat_tgt

    # Internal validation
    src_lens_np = (src_np[:, :, 0] != 0).sum(axis=1)
    tgt_lens_np = (tgt_np >= 4).sum(axis=1)
    if int(src_lens_np.max()) > 192 or int(tgt_lens_np.max()) > 254:
        raise ValueError("Length limit exceeded after materialization")
    if not np.all(((src_lens_np - 3) * 6) >= (tgt_lens_np + 2)):
        raise ValueError("6x-CTC validity check failed")
    if not np.all(tgt_np[:, 0] == 1):
        raise ValueError("Missing BOS in targets")
    if not np.all(tgt_np[np.arange(n), 1 + tgt_lens_np] == 2):
        raise ValueError("Missing EOS in targets")
    if int(src_np.max()) >= 300 or int(tgt_np.max()) >= 512:
        raise ValueError("Token id out of range")

    NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NPZ_PATH, src=src_np, tgt=tgt_np)
    size_mb = NPZ_PATH.stat().st_size / (1024 * 1024)
    print(
        f"[npz] saved {NPZ_PATH.relative_to(ROOT)}: src={src_np.shape} {src_np.dtype}, "
        f"tgt={tgt_np.shape} {tgt_np.dtype}, size={size_mb:.1f} MB",
        flush=True,
    )


def main() -> None:
    if sys.byteorder != "little":
        raise RuntimeError("Expected little-endian platform for uint16 packed arrays")
    fetch_raw_dicts()
    codec = UniG2PCodec.from_file(SPEC_PATH)
    for lang in LANGS:
        if lang not in codec.langs:
            raise ValueError(f"Language {lang!r} missing from {SPEC_PATH}")

    buf = RowBuffer(codec)
    all_stats: dict[str, dict[str, int]] = {}
    for lang, (_remote, local) in LANGS.items():
        entries = parse_dictionary(RAW_DIR / local)
        all_stats[lang] = build_language(lang, entries, buf)
    print(f"[total] rows={sum(buf.counts.values()):,} per-lang={all_stats}", flush=True)
    materialize_and_save(buf)


if __name__ == "__main__":
    main()
