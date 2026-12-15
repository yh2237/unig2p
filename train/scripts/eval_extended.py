"""Evaluate free generation against the frozen dev/test split or extended legacy checks."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from bench_splits import BENCH, EXT, ROOT, read_rows, save_rows
from fetch_extended_benchmarks import sha256

sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "runtime/python"))
from unig2p_ort import text_segments
from unig2p_train.codec import UniG2PCodec
from unig2p_train.eval import edit_distance
try:
    from unig2p_train.model_v2 import build_model
except ImportError:
    build_model = None

VOWELS = {
    c: v for v, chars in [
        ("あ", "あかがさざただなはばぱまやらわゃぁゎ"),
        ("い", "いきぎしじちぢにひびぴみりゐぃ"),
        ("う", "うくぐすずつづぬふぶぷむゆるゔゅぅ"),
        ("え", "えけげせぜてでねへべぺめれゑぇ"),
        ("お", "おこごそぞとどのほぼぽもよろをょぉ"),
    ] for c in chars
}


def kana(s: str, *, sound: bool) -> str:
    """Compare pronunciation, preserving voicing, sokuon, and vowel length."""
    out = []
    for ch in unicodedata.normalize("NFKC", s):
        if ch.isspace() or ch in "、。,.?!！？・":
            continue
        if "ァ" <= ch <= "ヶ":
            ch = chr(ord(ch) - 96)
        if sound:
            ch = {"を": "お", "ぢ": "じ", "づ": "ず", "ゐ": "い", "ゑ": "え"}.get(ch, ch)
            v = VOWELS.get(out[-1]) if out else None
            if v and (ch == "ー" or (v, ch) in {("お", "う"), ("え", "い")}):
                ch = v
        out.append(ch)
    return "".join(out)


def us_phones(ipa: str) -> list[str]:
    """Convert generated US IPA into broad WikiPron-style phone tokens.

    Our training lexicon uses dark l, represents the stressed STRUT vowel
    with schwa and typically writes both rhotic vowels as ɝ. Evaluation
    references are never used for segmentation or to choose a pronunciation.
    """
    s = unicodedata.normalize("NFC", ipa)
    s = s.replace("ɫ", "l").replace("g", "ɡ").replace("ː", "").replace("͡", "")
    s = s.replace("ʧ", "tʃ").replace("ʤ", "dʒ")
    out, stress = [], False
    for token in re.findall(r"tʃ|dʒ|\S", s):
        if token in ("ˈ", "ˌ"):
            stress = True
            continue
        if token in ("tʃ", "dʒ"):
            token = "͡".join(token)
        if token in "aeiouɑæɪɛɔʊəɚɝʌɜ":
            if token == "ə" and stress:
                token = "ʌ"
            elif token == "ɝ" and not stress:
                token = "ɚ"
            stress = False
        if unicodedata.combining(token[0]) and out:
            out[-1] += token
        else:
            out.append(token)
    return out


def cpp_target(row: dict, pred: str) -> tuple[bool, bool]:
    """Conservative marked-position accuracy; unalignable rows count as wrong."""
    left, target, right = row["target_marked"].split("▁")
    if len(target) != 1 or (left + target + right).strip() != row["text"]:
        raise ValueError(f"Invalid CPP annotation: {row['id']}")
    han = r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002ffff]"
    if not re.fullmatch(han, target):
        return False, False
    i = len(re.findall(han, left))
    def pinyin(w):
        return w.replace("u:", "v").replace("ü", "v")
    syllables = [pinyin(w) for w in pred.split() if re.fullmatch("[a-zv]+[1-5]", pinyin(w))]
    if len(syllables) != len(re.findall(han, row["text"])):
        return False, False
    return syllables[i] == pinyin(row["expected"]), True


def compare(name, row, pred):
    ref = row["expected"]
    stats = {}
    if name.startswith("ja_"):
        p, r = kana(pred, sound=True), kana(ref, sound=True)
        ps, rs = kana(pred, sound=False), kana(ref, sound=False)
        stats.update(strict_errors=edit_distance(ps, rs), strict_units=len(rs), strict_em=int(ps == rs))
        metric = "1-kana_CER"
    elif name == "zh_aishell3":
        p, r = pred.split(), ref.split()
        # Tone digits are included in the primary score. Do not drop malformed tokens.
        stats["atonal_errors"] = edit_distance([x.rstrip("12345") for x in p], [x.rstrip("12345") for x in r])
        metric = "1-toned_syllable_ER"
    elif name == "ko_ugtphon":
        p, r = ("".join(unicodedata.normalize("NFC", s).split()) for s in (pred, ref))
        metric = "1-IPA_CER"
        stats["space_em"] = int(pred == ref)
    elif name == "en_sig21":
        p, r = us_phones(pred), ref.split()
        metric = "1-PER"
    elif name.startswith("zh_cpp") or name == "zh_g2pl":
        ok, aligned = cpp_target(row, pred)
        return "target_accuracy", dict(errors=int(not ok), units=1, exact=int(ok),
                                      aligned=int(aligned), containment=int(ref in pred.split()))
    else:
        raise ValueError(f"Unknown task {name}")
    if not r:
        raise ValueError(f"Empty reference {row['id']}")
    return metric, dict(errors=edit_distance(p, r), units=len(r), exact=int(p == r), **stats)


def summarize(name, rows, predictions):
    n = len(rows)
    if not n:
        raise ValueError(f"Empty suite: {name}")
    details, totals = [], defaultdict(int)
    for r, p in zip(rows, predictions, strict=True):
        metric, record = compare(name, r, p)
        details.append(dict(id=r["id"], pred=p, **record))
        for k, v in record.items():
            totals[k] += v
    def pct(x, y):
        return round(100 * x / y, 4)
    u = totals["units"]
    result = {"metric": metric, "n": n, "score": pct(u - totals["errors"], u),
              "exact_pct": pct(totals["exact"], n), "counts": dict(totals)}
    if "strict_units" in totals:
        s = totals["strict_units"]
        result.update(strict_score=pct(s - totals["strict_errors"], s), strict_exact_pct=pct(totals["strict_em"], n))
    if "atonal_errors" in totals:
        result["atonal_score"] = pct(u - totals["atonal_errors"], u)
    for k in ("aligned", "containment", "space_em"):
        if k in totals:
            result[k + "_pct"] = pct(totals[k], n)
    return result, details


def legacy_chunks(text: str, lang: str):
    # Narrow IPA includes multiple byte-fallback tokens per Hangul character.
    # Chunk by surface alone and include *all* input, even for long messages.
    if lang != "ko":
        return [text]
    chunks = []
    while len(text) > 16:
        n = text.rfind(" ", 1, 17)
        if n < 1:
            n = 16
        chunks.append(text[:n])
        text = text[n:].lstrip()
    if text:
        chunks.append(text)
    return chunks


def inputs(rows, legacy=False):
    jobs = []
    for i, r in enumerate(rows):
        parts = ([(" " if j else "", t) for j, t in enumerate(legacy_chunks(r["text"], r["lang"]))]
                 if legacy else text_segments(r["text"], r["lang"], r["fmt"]))
        for sep, t in parts:
            jobs.append((i, sep, t, r["lang"], r["fmt"]))
    return jobs


@torch.inference_mode()
def predict(model, codec, rows, device, batch_size=64, legacy=False):
    jobs = inputs(rows, legacy)
    order = sorted(range(len(jobs)), key=lambda j: len(jobs[j][2]))
    predictions = [""] * len(jobs)
    for start in range(0, len(jobs), batch_size):
        indexes = order[start:start + batch_size]
        enc = [codec.encode_input(*jobs[j][2:], max_len=10000) for j in indexes]
        length = max(map(len, enc))
        if length > codec.enc_max_len:
            raise ValueError(f"Refusing to truncate input of length {length}")
        src = torch.tensor([a + [[0] * 4] * (length - len(a)) for a in enc], dtype=torch.long, device=device)
        generated = model.generate(src, bos_id=codec.dec_bos_id, eos_id=codec.dec_eos_id, max_len=384)
        for j, ids in zip(indexes, generated, strict=True):
            predictions[j] = codec.decode_target(ids)
        if str(device).startswith("cuda") and torch.cuda.memory_reserved(device) > 3 * 1024**3:
            torch.cuda.empty_cache()
    return combine(rows, jobs, predictions)


def combine(rows, jobs, predictions):
    joined = [[] for _ in rows]
    for (i, sep, *_), p in zip(jobs, predictions, strict=True):
        joined[i].append(sep + p)
    return ["".join(parts) for parts in joined]


def predict_onnx(engine, rows, workers=1, legacy=False):
    """Each task is a batch-1 call to the same CPU session; preserve the input order."""
    jobs = inputs(rows, legacy)

    def infer(job):
        _, _, t, lang, fmt = job
        if len(engine._norm(t)) + 4 > engine.enc_max_len:
            raise ValueError("Input exceeds the model limit after segmentation")
        return engine._decode_ids(engine.generate_ids(t, lang, fmt, max_len=384))

    if workers == 1:
        return combine(rows, jobs, map(infer, jobs))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return combine(rows, jobs, pool.map(infer, jobs))


def load_model(ckpt, device, spec_path=ROOT / "spec/spec.json"):
    codec = UniG2PCodec.from_file(spec_path)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = build_model(codec.spec, state["size"], state.get("pinyin_symbols", []))
    model.load_state_dict(state["ema_model"] if "ema_model" in state else state["model"])
    return model.eval().to(device), codec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--ckpt", type=Path)
    source.add_argument("--onnx", type=Path, help="Evaluate the deployed INT8 model, one input per call")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=["dev", "test", "cpp"], default="dev")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--root", type=Path, default=EXT)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=1, help="Concurrent batch-1 ORT requests for bulk scoring")
    ap.add_argument("--surface-tones", action="store_true",
                    help="Request the new pinyin_pron format on AISHELL-3, keeping CPP lexical")
    ap.add_argument("--dev-limit", type=int, default=0)
    ap.add_argument("--legacy-chunks", action="store_true", help="Reproduce the initial Korean segmentation")
    ap.add_argument("--mandarin-ar", action="store_true", help="Ablate the aligned head on a development checkpoint")
    a = ap.parse_args()
    if a.workers < 1 or a.batch_size < 1 or a.dev_limit < 0:
        ap.error("Invalid worker, batch or sample count")
    if a.dev_limit and a.split != "dev":
        ap.error("--dev-limit can only apply to dev")
    if a.mandarin_ar and (a.split != "dev" or not a.ckpt):
        ap.error("--mandarin-ar is only available for dev checkpoints")
    manifest = json.loads((a.root / "manifest.json").read_text("utf-8"))
    suites = {k.split("/")[1]: v for k, v in manifest["suites"].items() if k.startswith(a.split + "/")}
    if a.split == "cpp":
        suites = {"zh_cpp_polyphone": {"kept": 10254,
            "sha256": "e0f4fd5669527ac027fa502a838030b57461734f9c2333defb58e5298f94ad17"}}
    if a.only:
        suites = {k: suites[k] for k in a.only}
    if not suites:
        ap.error("empty selection")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.ckpt:
        model, codec = load_model(a.ckpt, a.device)
        if a.mandarin_ar:
            model.alignment = None
        checkpoint = sha256(a.ckpt)
    else:
        sys.path.insert(0, str(ROOT / "runtime/python"))
        from unig2p_ort import UniG2POnnx

        engine = UniG2POnnx(ROOT / "spec/spec.json", a.onnx)
        checkpoint = sha256(a.onnx) if a.onnx.is_file() else {
            f.name: sha256(f) for f in a.onnx.glob("*.int8.onnx")
        }
    results = {}
    for name, info in suites.items():
        path = (BENCH if a.split == "cpp" else a.root / a.split) / (name + ".jsonl")
        if "sha256" in info and sha256(path) != info["sha256"]:
            raise ValueError(f"Modified split {path}")
        rows = list(read_rows(path))
        if len(rows) != info["kept"]:
            raise ValueError(f"Incomplete split {path}")
        if name == "zh_aishell3" and a.surface_tones:
            rows = [dict(r, fmt="pinyin_pron") for r in rows]
        if a.dev_limit:
            import random
            random.Random(419).shuffle(rows)
            rows = rows[:a.dev_limit]
        t0 = time.monotonic()
        if a.ckpt:
            preds = predict(model, codec, rows, a.device, a.batch_size, a.legacy_chunks)
        else:
            preds = predict_onnx(engine, rows, a.workers, a.legacy_chunks)
        score, details = summarize(name, rows, preds)
        results[name] = score
        print(f"{name}  {len(rows)}  {score['metric']}={score['score']:.3f}  "
              f"exact={score['exact_pct']:.3f}  {time.monotonic()-t0:.1f}s", flush=True)
        save_rows(a.out / (name + ".jsonl"), details)
        report = {"split": a.split, "dev_limit": a.dev_limit, "model_sha256": checkpoint,
                  "engine": "torch" if a.ckpt else "onnxruntime",
                  "mandarin_ar_ablation": a.mandarin_ar,
                  "workers": a.workers if a.onnx else 1,
                  "segmentation": "legacy" if a.legacy_chunks else "jamo_runs",
                  "aishell_format": "pinyin_pron" if a.surface_tones else "pinyin",
                  "manifest_sha256": sha256(a.root / "manifest.json"), "results": results}
        (a.out / "scores.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
