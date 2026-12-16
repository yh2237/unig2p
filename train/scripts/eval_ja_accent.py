"""Quantitative Japanese pitch-accent evaluation for UniG2P ``ja/kana_accent``.

The default reference is built from the held-out JSUT test set
(``data/benchmarks/extended/test/ja_jsut.jsonl``) labeled locally with the
Apache-2.0 Google Mecari WASM worker in ``data/mecari_cache/label_worker.js``.
No training shards or training sentences are used.

Reported metrics:
  * Accent-phrase boundary precision / recall / F1 (``/`` aligned on kana)
  * Accent-nucleus (``'``) exact match rate per accent phrase and per mora
  * Overall kana CER (stripping ``/`` and ``'``)

Usage:
    python train/scripts/eval_ja_accent.py --model out/unig2p-v0.2.0/unig2p.int8.onnx --limit 200
    python train/scripts/eval_ja_accent.py --model ... --reference labeled.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime" / "python"))

from unig2p_ort import UniG2POnnx  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "benchmarks" / "extended" / "test" / "ja_jsut.jsonl"
MECARI_CACHE_DIR = ROOT / "data" / "mecari_cache"
MECARI_WORKER = MECARI_CACHE_DIR / "label_worker.js"

_SMALL_KANA = frozenset("ぁぃぅぇぉゃゅょゎゕゖァィゥェォャュョヮヵヶ")
_PUNCT = frozenset(
    ".,!?;:、。・…—―\"'()[]{}「」『』（）【】〈〉《》〜～"
)


def strip_annotations(text: str) -> str:
    """Strip phrase/nucleus annotations and whitespace for kana CER."""
    return re.sub(r"[/'\s]+", "", unicodedata.normalize("NFC", text))


def parse_accent_label(text: str) -> list[dict]:
    """Parse ``kana_accent`` text into phrases of moras and accent flags."""
    phrases: list[dict] = []
    normalized = unicodedata.normalize("NFC", text or "")
    for raw_phrase in normalized.split("/"):
        moras: list[str] = []
        accents: list[bool] = []
        for ch in raw_phrase:
            if ch == "'":
                if accents:
                    accents[-1] = True
                continue
            if ch.isspace() or ch in _PUNCT:
                continue
            if ch in _SMALL_KANA and moras:
                moras[-1] += ch
            else:
                moras.append(ch)
                accents.append(False)
        if moras:
            phrases.append({"moras": moras, "accents": accents})
    return phrases


def _align_sequences(a, b) -> tuple[list[tuple[str, int | None, int | None]], int]:
    """Levenshtein alignment returning (op, index_a, index_b) ops and cost."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        prev = dp[i - 1]
        row = dp[i]
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)

    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                ops.append(("match" if cost == 0 else "sub", i - 1, j - 1))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
            continue
        ops.append(("ins", None, j - 1))
        j -= 1
    ops.reverse()
    return ops, dp[n][m]


def _edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def _phrase_boundaries(phrases: list[dict]) -> list[int]:
    boundaries: list[int] = []
    pos = 0
    for phrase in phrases[:-1]:
        pos += sum(len(mora) for mora in phrase["moras"])
        if pos > 0:
            boundaries.append(pos)
    return boundaries


def _score_boundaries(ref_phrases: list[dict], pred_phrases: list[dict]) -> dict:
    ref_text = "".join(mora for p in ref_phrases for mora in p["moras"])
    pred_text = "".join(mora for p in pred_phrases for mora in p["moras"])
    ref_bounds = _phrase_boundaries(ref_phrases)
    pred_bounds = _phrase_boundaries(pred_phrases)

    ops, _ = _align_sequences(ref_text, pred_text)
    # Map every boundary between predicted kana characters onto the aligned
    # reference kana coordinate. The alignment path visits each pred index.
    states: dict[int, list[int]] = {0: [0]}
    ri = pi = 0
    for op, _ia, _ib in ops:
        if op in ("match", "sub", "del"):
            ri += 1
        if op in ("match", "sub", "ins"):
            pi += 1
        states.setdefault(pi, []).append(ri)

    mapped: list[int] = []
    for pos in pred_bounds:
        vals = states.get(pos)
        if vals:
            mapped.append(round(sum(vals) / len(vals)))
        else:
            scale = len(ref_text) / max(len(pred_text), 1)
            mapped.append(round(pos * scale))

    ref_set = set(ref_bounds)
    pred_set = set(mapped)
    tp = len(ref_set & pred_set)
    return {"tp": tp, "pred": len(pred_bounds), "ref": len(ref_bounds)}


def _score_nucleus(ref_phrases: list[dict], pred_phrases: list[dict]) -> dict:
    ref_moras: list[str] = []
    ref_accents: list[bool] = []
    ref_phrase_of: list[int] = []
    for p_idx, phrase in enumerate(ref_phrases):
        for mora, accented in zip(phrase["moras"], phrase["accents"]):
            ref_moras.append(mora)
            ref_accents.append(accented)
            ref_phrase_of.append(p_idx)
    pred_moras: list[str] = []
    pred_accents: list[bool] = []
    for phrase in pred_phrases:
        pred_moras.extend(phrase["moras"])
        pred_accents.extend(phrase["accents"])

    ops, _ = _align_sequences(ref_moras, pred_moras)
    phrase_ok = [True] * len(ref_phrases)
    exact_moras = 0
    matched_moras = 0
    exact_matched_moras = 0
    ref_accent_total = sum(1 for flag in ref_accents if flag)
    pred_accent_total = sum(1 for flag in pred_accents if flag)
    nucleus_tp = 0

    for op, ia, ib in ops:
        if ia is None:
            continue
        phrase_idx = ref_phrase_of[ia]
        if op in ("match", "sub"):
            matched_moras += 1
            if ref_accents[ia] == pred_accents[ib]:
                exact_moras += 1
                exact_matched_moras += 1
                if ref_accents[ia]:
                    nucleus_tp += 1
            else:
                phrase_ok[phrase_idx] = False
        else:
            # A missing reference mora cannot match its accent nucleus.
            phrase_ok[phrase_idx] = False

    accented_phrase_indices = [
        idx
        for idx, phrase in enumerate(ref_phrases)
        if any(phrase["accents"])
    ]
    exact_phrases = sum(1 for ok in phrase_ok if ok)
    exact_accented = sum(1 for idx in accented_phrase_indices if phrase_ok[idx])
    return {
        "phrases": len(ref_phrases),
        "exact_phrases": exact_phrases,
        "accented_phrases": len(accented_phrase_indices),
        "exact_accented_phrases": exact_accented,
        "moras": len(ref_moras),
        "exact_moras": exact_moras,
        "matched_moras": matched_moras,
        "exact_matched_moras": exact_matched_moras,
        "ref_accents": ref_accent_total,
        "pred_accents": pred_accent_total,
        "nucleus_tp": nucleus_tp,
    }


def evaluate_pairs(pairs: list[tuple[str, str]]) -> dict:
    """Aggregate accent metrics over (reference_kana_accent, predicted) pairs."""
    boundary = {"tp": 0, "pred": 0, "ref": 0}
    nucleus = {
        "phrases": 0,
        "exact_phrases": 0,
        "accented_phrases": 0,
        "exact_accented_phrases": 0,
        "moras": 0,
        "exact_moras": 0,
        "matched_moras": 0,
        "exact_matched_moras": 0,
        "ref_accents": 0,
        "pred_accents": 0,
        "nucleus_tp": 0,
    }
    cer_edits = 0
    cer_ref_chars = 0
    exact_sentences = 0

    for ref_text, pred_text in pairs:
        ref_phrases = parse_accent_label(ref_text)
        pred_phrases = parse_accent_label(pred_text)
        b = _score_boundaries(ref_phrases, pred_phrases)
        for key in boundary:
            boundary[key] += b[key]
        n = _score_nucleus(ref_phrases, pred_phrases)
        for key in nucleus:
            nucleus[key] += n[key]
        ref_plain = strip_annotations(ref_text)
        pred_plain = strip_annotations(pred_text)
        cer_edits += _edit_distance(ref_plain, pred_plain)
        cer_ref_chars += len(ref_plain)
        if ref_plain == pred_plain:
            exact_sentences += 1

    b_pred = boundary["pred"]
    b_ref = boundary["ref"]
    b_tp = boundary["tp"]
    precision = b_tp / b_pred if b_pred else (1.0 if b_ref == 0 else 0.0)
    recall = b_tp / b_ref if b_ref else (1.0 if b_pred == 0 else 0.0)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    n_phrases = nucleus["phrases"]
    n_moras = nucleus["moras"]
    ref_acc = nucleus["ref_accents"]
    pred_acc = nucleus["pred_accents"]
    nucleus_precision = nucleus["nucleus_tp"] / pred_acc if pred_acc else 0.0
    nucleus_recall = nucleus["nucleus_tp"] / ref_acc if ref_acc else 0.0

    cer = cer_edits / cer_ref_chars if cer_ref_chars else 0.0
    n_sentences = len(pairs)
    return {
        "n_sentences": n_sentences,
        "phrase_boundary": {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "precision_pct": round(100.0 * precision, 4),
            "recall_pct": round(100.0 * recall, 4),
            "f1_pct": round(100.0 * f1, 4),
            "tp": b_tp,
            "pred_boundaries": b_pred,
            "ref_boundaries": b_ref,
        },
        "nucleus": {
            "exact_per_phrase": round(
                nucleus["exact_phrases"] / n_phrases if n_phrases else 0.0, 6
            ),
            "exact_per_phrase_pct": round(
                100.0 * nucleus["exact_phrases"] / n_phrases if n_phrases else 0.0, 4
            ),
            "exact_per_mora": round(
                nucleus["exact_moras"] / n_moras if n_moras else 0.0, 6
            ),
            "exact_per_mora_pct": round(
                100.0 * nucleus["exact_moras"] / n_moras if n_moras else 0.0, 4
            ),
            "exact_accented_per_phrase_pct": round(
                100.0 * nucleus["exact_accented_phrases"]
                / nucleus["accented_phrases"]
                if nucleus["accented_phrases"]
                else 0.0,
                4,
            ),
            "exact_per_matched_mora_pct": round(
                100.0 * nucleus["exact_matched_moras"] / nucleus["matched_moras"]
                if nucleus["matched_moras"]
                else 0.0,
                4,
            ),
            "precision_pct": round(100.0 * nucleus_precision, 4),
            "recall_pct": round(100.0 * nucleus_recall, 4),
            "phrases": n_phrases,
            "exact_phrases": nucleus["exact_phrases"],
            "accented_phrases": nucleus["accented_phrases"],
            "exact_accented_phrases": nucleus["exact_accented_phrases"],
            "moras": n_moras,
            "exact_moras": nucleus["exact_moras"],
            "matched_moras": nucleus["matched_moras"],
            "exact_matched_moras": nucleus["exact_matched_moras"],
            "ref_accents": ref_acc,
            "pred_accents": pred_acc,
            "nucleus_tp": nucleus["nucleus_tp"],
        },
        "kana_cer": {
            "cer": round(cer, 6),
            "cer_pct": round(100.0 * cer, 4),
            "edits": cer_edits,
            "ref_chars": cer_ref_chars,
            "sentence_exact_match_pct": round(
                100.0 * exact_sentences / n_sentences if n_sentences else 0.0, 4
            ),
        },
    }


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_dataset_texts(path: Path, limit: int | None = None) -> list[str]:
    texts: list[str] = []
    seen: set[str] = set()
    for row in load_jsonl(path):
        text = str(row.get("text", "")).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        texts.append(text)
        if limit is not None and len(texts) >= limit:
            break
    return texts


def label_with_mecari(
    texts: list[str],
    cache_dir: Path = MECARI_CACHE_DIR,
) -> list[dict]:
    """Label held-out texts with the bundled Apache-2.0 Mecari WASM worker."""
    worker = cache_dir / "label_worker.js"
    if not worker.is_file():
        raise FileNotFoundError(f"Mecari label worker not found: {worker}")
    with tempfile.TemporaryDirectory(prefix="unig2p_ja_accent_") as td:
        in_path = Path(td) / "input.txt"
        out_path = Path(td) / "output.jsonl"
        in_path.write_text("\n".join(texts) + "\n", encoding="utf-8")
        proc = subprocess.run(
            ["node", str(worker), str(in_path), str(out_path)],
            cwd=str(cache_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Mecari label worker exited with {proc.returncode}: {proc.stderr}"
            )
        if not out_path.is_file():
            raise RuntimeError("Mecari label worker did not produce output")
        return load_jsonl(out_path)


def build_reference_records(
    texts: list[str],
    reference_path: Path | None = None,
) -> list[dict]:
    if reference_path is not None:
        rows = load_jsonl(reference_path)
        by_text = {
            str(row.get("text", "")).strip(): row
            for row in rows
            if row.get("kana_accent")
        }
        records = []
        for text in texts:
            row = by_text.get(text)
            if row is not None:
                records.append(
                    {"text": text, "reference": str(row["kana_accent"])}
                )
        return records

    labeled = label_with_mecari(texts)
    records = []
    for row in labeled:
        text = str(row.get("text", "")).strip()
        accent = str(row.get("kana_accent", "")).strip()
        if text and accent:
            records.append({"text": text, "reference": accent})
    return records


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to standalone unig2p ONNX model")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Held-out Japanese JSONL with a 'text' field (default: JSUT test)",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional pre-labeled JSONL with 'text' and 'kana_accent'",
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluate the first N sentences")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument(
        "--examples",
        type=int,
        default=5,
        help="Number of sample predictions to print",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    engine = UniG2POnnx.from_file(model_path)
    texts = load_dataset_texts(args.dataset, limit=args.limit)
    if not texts:
        raise SystemExit(f"No sentences found in {args.dataset}")

    records = build_reference_records(texts, args.reference)
    if not records:
        raise SystemExit("No reference accent labels available for selected sentences")

    pairs: list[tuple[str, str]] = []
    samples: list[dict] = []
    for record in records:
        pred = engine.predict(record["text"], "ja", "kana_accent")
        pairs.append((record["reference"], pred))
        if len(samples) < max(args.examples, 0):
            samples.append(
                {
                    "text": record["text"],
                    "reference": record["reference"],
                    "prediction": pred,
                }
            )

    metrics = evaluate_pairs(pairs)
    source = str(args.reference) if args.reference else "Google Mecari WASM (Apache-2.0)"
    print(f"Loaded model: {model_path}")
    print(f"Dataset: {args.dataset} | labeled sentences: {len(pairs)} | reference: {source}")
    print(
        "[JA accent] phrase boundary "
        f"P={metrics['phrase_boundary']['precision_pct']:.2f}% "
        f"R={metrics['phrase_boundary']['recall_pct']:.2f}% "
        f"F1={metrics['phrase_boundary']['f1_pct']:.2f}% "
        f"(tp={metrics['phrase_boundary']['tp']}, "
        f"pred={metrics['phrase_boundary']['pred_boundaries']}, "
        f"ref={metrics['phrase_boundary']['ref_boundaries']})"
    )
    print(
        "[JA accent] nucleus exact "
        f"per phrase={metrics['nucleus']['exact_per_phrase_pct']:.2f}% "
        f"({metrics['nucleus']['exact_phrases']}/{metrics['nucleus']['phrases']}), "
        f"per mora={metrics['nucleus']['exact_per_mora_pct']:.2f}% "
        f"({metrics['nucleus']['exact_moras']}/{metrics['nucleus']['moras']})"
    )
    print(
        "[JA accent] kana CER "
        f"{metrics['kana_cer']['cer_pct']:.2f}% "
        f"(edits={metrics['kana_cer']['edits']}, chars={metrics['kana_cer']['ref_chars']}) | "
        f"exact sentences={metrics['kana_cer']['sentence_exact_match_pct']:.2f}%"
    )
    for sample in samples:
        print(
            f"  text={sample['text']!r}\n"
            f"    ref={sample['reference']!r}\n"
            f"    pred={sample['prediction']!r}"
        )

    report = {
        "model": str(model_path),
        "dataset": str(args.dataset),
        "reference": source,
        "limit": args.limit,
        "metrics": metrics,
        "samples": samples,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Saved JSON report: {args.out}")


if __name__ == "__main__":
    main()
