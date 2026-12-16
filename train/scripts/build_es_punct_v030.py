from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train"))

from unig2p_train.codec import UniG2PCodec

SPEC_PATH = ROOT / "spec" / "spec.json"
RAW_ES = ROOT / "data" / "benchmarks_raw" / "ipa_dict" / "es_ipa_dict.txt"
OUT_NPZ = ROOT / "data" / "v030" / "es_punct_v030.npz"

SEED = 20260303
TARGET_ROWS = 30_000


def norm_key(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().lower()


def load_blocked_inputs() -> set[str]:
    blocked: set[str] = set()
    bench_root = ROOT / "data" / "benchmarks"
    for path in bench_root.rglob("*.jsonl"):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for key in ("text", "surface", "input", "src"):
                    val = row.get(key)
                    if isinstance(val, str) and val.strip():
                        blocked.add(norm_key(val))
    return blocked


def load_es_lexicon(blocked: set[str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    with RAW_ES.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or "\t" not in line:
                continue
            word, raw_ipa = line.split("\t", 1)
            word = unicodedata.normalize("NFC", word.strip())
            if not word or " " in word:
                continue
            k = norm_key(word)
            if k in blocked or k in seen:
                continue
            ipa = raw_ipa.split(",", 1)[0].strip().strip("/").strip()
            if not ipa:
                continue
            seen.add(k)
            pairs.append((word, ipa))
    return pairs


def cap_first(word: str) -> str:
    return word[0].upper() + word[1:] if word else word


def make_rows(
    pairs: list[tuple[str, str]],
    blocked: set[str],
    rng: random.Random,
    n_rows: int,
) -> list[tuple[str, str]]:
    lex_map = {w.lower(): ipa for w, ipa in pairs}
    q_starters = [
        (w, lex_map[w])
        for w in ("qué", "dónde", "cómo", "cuántos", "cuándo", "quién", "cuál", "cuánto", "adónde")
        if w in lex_map
    ]
    e_starters = [
        (w, lex_map[w])
        for w in ("hola", "qué", "buenos", "gracias", "claro", "vaya", "excelente", "genial")
        if w in lex_map
    ]

    rows: list[tuple[str, str]] = []
    seen_texts: set[str] = set()
    n_lex = len(pairs)

    def pick_words(k: int, starters: list[tuple[str, str]] | None = None) -> list[tuple[str, str]]:
        chosen: list[tuple[str, str]] = []
        if starters and rng.random() < 0.45:
            chosen.append(rng.choice(starters))
            k -= 1
        for _ in range(max(0, k)):
            chosen.append(pairs[rng.randrange(n_lex)])
        return chosen

    while len(rows) < n_rows:
        r = rng.random()
        if r < 0.35:
            ws = pick_words(rng.randint(2, 7), q_starters)
            src = "¿" + cap_first(ws[0][0]) + (" " + " ".join(w for w, _ in ws[1:]) if len(ws) > 1 else "") + "?"
            tgt = "¿ " + " ".join(p for _, p in ws) + " ?"
        elif r < 0.65:
            ws = pick_words(rng.randint(2, 7), e_starters)
            src = "¡" + cap_first(ws[0][0]) + (" " + " ".join(w for w, _ in ws[1:]) if len(ws) > 1 else "") + "!"
            tgt = "¡ " + " ".join(p for _, p in ws) + " !"
        elif r < 0.90:
            lead = pick_words(rng.randint(1, 3))
            use_q = rng.random() < 0.55
            tail = pick_words(rng.randint(2, 5), q_starters if use_q else e_starters)
            open_m, close_m = ("¿", "?") if use_q else ("¡", "!")
            lead_src = cap_first(lead[0][0]) + (" " + " ".join(w for w, _ in lead[1:]) if len(lead) > 1 else "")
            tail_src = " ".join(w for w, _ in tail)
            sep_in, sep_out = (", ", " , ") if rng.random() < 0.75 else (". ", " . ")
            if sep_in == ". ":
                tail_src = cap_first(tail_src)
            src = f"{lead_src}{sep_in}{open_m}{tail_src}{close_m}"
            tgt = f"{' '.join(p for _, p in lead)}{sep_out}{open_m} {' '.join(p for _, p in tail)} {close_m}"
        else:
            ws = pick_words(rng.randint(2, 8))
            if len(ws) >= 4 and rng.random() < 0.5:
                split = rng.randint(1, len(ws) - 2)
                src = cap_first(ws[0][0]) + (" " + " ".join(w for w, _ in ws[1:split]) if split > 1 else "") + ", " + " ".join(w for w, _ in ws[split:]) + "."
                tgt = " ".join(p for _, p in ws[:split]) + " , " + " ".join(p for _, p in ws[split:]) + " ."
            else:
                src = cap_first(ws[0][0]) + " " + " ".join(w for w, _ in ws[1:]) + "."
                tgt = " ".join(p for _, p in ws) + " ."

        nk = norm_key(src)
        if nk in blocked or nk in seen_texts:
            continue
        seen_texts.add(nk)
        rows.append((src, tgt))
    return rows


def main() -> None:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    codec = UniG2PCodec(spec)
    rng = random.Random(SEED)

    blocked = load_blocked_inputs()
    pairs = load_es_lexicon(blocked)
    print(f"[es_punct] loaded {len(pairs):,} non-blocked ES lexicon entries (blocked={len(blocked):,})", flush=True)

    rows = make_rows(pairs, blocked, rng, TARGET_ROWS)

    enc_srcs: list[np.ndarray] = []
    enc_tgts: list[list[int]] = []
    max_src = 0
    skipped = 0
    for src, tgt in rows:
        s_ids = codec.encode_input(src, "es", "ipa")
        t_ids = codec.encode_target(tgt)
        sl = len(s_ids)
        tl = len(t_ids) - 2
        if sl > 192 or len(t_ids) > 256 or ((sl - 3) * 6) < (tl + 2):
            skipped += 1
            continue
        enc_srcs.append(np.asarray(s_ids, dtype=np.uint16))
        enc_tgts.append(t_ids)
        if sl > max_src:
            max_src = sl

    n = len(enc_srcs)
    order = list(range(n))
    rng.shuffle(order)

    src_np = np.zeros((n, max_src, 4), dtype=np.uint16)
    tgt_np = np.zeros((n, 256), dtype=np.uint16)
    for new_i, old_i in enumerate(order):
        s_arr = enc_srcs[old_i]
        t_list = enc_tgts[old_i]
        src_np[new_i, : len(s_arr)] = s_arr
        tgt_np[new_i, : len(t_list)] = t_list

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, src=src_np, tgt=tgt_np)
    size_mb = OUT_NPZ.stat().st_size / 1e6
    print(f"[es_punct] saved {OUT_NPZ} N={n:,} (skipped={skipped}) max_src={max_src} size={size_mb:.2f} MB", flush=True)
    for sample_src, sample_tgt in rows[:5]:
        print(f"  sample: {sample_src}  =>  {sample_tgt}")


if __name__ == "__main__":
    main()
