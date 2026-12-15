"""Build Apache-2.0 Google Mecari distillation dataset (ja/kana, ja/kana_pron, ja/kana_accent) for UniG2P-NAR."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from unig2p_train.codec import UniG2PCodec
from unig2p_train.data_utils import Packed

ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = ROOT / "spec/spec.json"
CACHE_DIR = ROOT / "data/mecari_cache"
OUT_DIR = ROOT / "data/mecari_v2"
WORKER_JS = CACHE_DIR / "label_worker.js"

TARGET_SENTS = 100_000
N_WORKERS = 6
DIGIT_OR_LATIN = re.compile(r"[0-9０-９A-Za-z]")


def load_exclusions() -> set[str]:
    ex: set[str] = set()
    for p in [
        ROOT / "data/benchmarks/_exclude_texts.txt",
        ROOT / "data/benchmarks/extended/_inputs.txt",
        ROOT / "data/benchmarks/extended_g2pl/_inputs.txt",
    ]:
        if p.exists():
            for line in p.read_text("utf-8").splitlines():
                s = line.strip()
                if s:
                    ex.add(s)
    return ex


def collect_ja_sentences(codec: UniG2PCodec, exclusions: set[str], target_n: int) -> list[str]:
    off = codec.enc_byte_offset
    seen: set[str] = set()
    priority: list[str] = []  # sentences with digits or Latin/foreign script
    normal: list[str] = []

    for rel in ("data/v4/pack_base", "data/v4/pack_context", "data/v4/pack_supplement", "data/v41/pack_repair"):
        pdir = ROOT / rel
        if not pdir.exists():
            continue
        p = Packed(pdir)
        # Pick JA rows without overrides
        for i in range(len(p.meta)):
            s0, sl, _, _, _ = p.meta[i]
            if sl < 8 or sl > 90:
                continue
            s = p.src[s0 : s0 + sl]
            if int(s[1, 0]) != 16:  # lang == ja
                continue
            if 4 in s[:, 0]:  # skip override rows
                continue
            bs = [int(b) - off for row in s[3 : sl - 1] for b in row if off <= int(b) < off + 256]
            txt = bytes(bs).decode("utf-8", "ignore").strip()
            if not (6 <= len(txt) <= 84):
                continue
            if txt in seen or txt in exclusions:
                continue
            seen.add(txt)
            if DIGIT_OR_LATIN.search(txt):
                priority.append(txt)
            else:
                normal.append(txt)
            if len(priority) >= 35_000 and len(normal) >= target_n:
                break
        if len(priority) >= 35_000 and len(normal) >= target_n:
            break

    rng = np.random.default_rng(20261215)
    rng.shuffle(priority)
    rng.shuffle(normal)
    n_pri = min(len(priority), target_n // 3)
    chosen = priority[:n_pri] + normal[: target_n - n_pri]
    rng.shuffle(chosen)
    print(f"Collected {len(chosen):,} clean JA sentences (priority digit/latin={n_pri:,}, normal={len(chosen)-n_pri:,})", flush=True)
    return chosen


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = json.loads(SPEC_PATH.read_text("utf-8"))
    codec = UniG2PCodec(spec)
    exclusions = load_exclusions()
    sents = collect_ja_sentences(codec, exclusions, TARGET_SENTS)

    # Shard and run parallel Node.js Mecari workers
    shards = np.array_split(sents, N_WORKERS)
    procs = []
    out_files = []
    for k, sh in enumerate(shards):
        in_f = CACHE_DIR / f"shard_{k}.txt"
        out_f = CACHE_DIR / f"shard_{k}.jsonl"
        in_f.write_text("\n".join(sh.tolist()) + "\n", encoding="utf-8")
        out_files.append(out_f)
        procs.append(subprocess.Popen(["node", str(WORKER_JS), str(in_f), str(out_f)]))

    for p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Mecari worker exited with {rc}")

    print(f"Mecari labeling finished in {time.perf_counter() - t0:.1f}s. Packing NPZ...", flush=True)

    src_list: list[list[list[int]]] = []
    tgt_list: list[list[int]] = []
    max_s = 0
    max_t = 0
    for out_f in out_files:
        for line in out_f.read_text("utf-8").splitlines():
            if not line:
                continue
            obj = json.loads(line)
            txt = obj["text"]
            for fmt, key in (("kana_pron", "kana_pron"), ("kana", "kana"), ("kana_accent", "kana_accent")):
                val = obj.get(key, "")
                if not val:
                    continue
                s_ids = codec.encode_input(txt, "ja", fmt, [])
                t_ids = codec.encode_target(val)
                if len(s_ids) <= 192 and len(t_ids) <= 256 and (len(s_ids) - 3) * 6 >= len(t_ids) + 2:
                    src_list.append(s_ids)
                    tgt_list.append(t_ids)
                    if len(s_ids) > max_s:
                        max_s = len(s_ids)
                    if len(t_ids) > max_t:
                        max_t = len(t_ids)

    N = len(src_list)
    src_arr = np.zeros((N, max_s, 4), dtype=np.uint16)
    tgt_arr = np.zeros((N, max_t), dtype=np.uint16)
    for i, (s_ids, t_ids) in enumerate(zip(src_list, tgt_list)):
        src_arr[i, : len(s_ids)] = s_ids
        tgt_arr[i, : len(t_ids)] = t_ids

    out_npz = OUT_DIR / "ja_mecari_300k.npz"
    np.savez_compressed(out_npz, src=src_arr, tgt=tgt_arr)
    print(f"Saved {out_npz}: {N:,} rows, src={src_arr.shape}, tgt={tgt_arr.shape} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
