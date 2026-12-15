"""Evaluation metrics and multi-suite benchmark runner for unig2p."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import torch

from .codec import OverrideRule, UniG2PCodec
try:
    from .model import ModelConfig, UniG2PModel
except ImportError:
    ModelConfig = UniG2PModel = None


def edit_distance(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer(pred: str, ref: str) -> tuple[int, int]:
    return edit_distance(list(pred), list(ref)), max(len(ref), 1)


def compute_per(pred: str, ref: str, fmt: str) -> tuple[int, int]:
    if fmt in ("arpabet", "pinyin", "pinyin_pron"):
        p_toks = pred.split()
        r_toks = ref.split()
    else:
        p_toks = [c for c in pred if not c.isspace()]
        r_toks = [c for c in ref if not c.isspace()]
    return edit_distance(p_toks, r_toks), max(len(r_toks), 1)


def evaluate_suites(
    model: UniG2PModel,
    codec: UniG2PCodec,
    suite_paths: Sequence[str | Path],
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    model.eval()
    all_rows: list[dict] = []
    for p in suite_paths:
        path = Path(p)
        suite_name = path.stem
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                row.setdefault("suite", suite_name)
                row.setdefault("category", suite_name)
                all_rows.append(row)

    preds: list[str] = []
    t0 = time.perf_counter()
    for start in range(0, len(all_rows), batch_size):
        chunk = all_rows[start : start + batch_size]
        encoded = []
        for row in chunk:
            ovrs = [
                OverrideRule(o["surface"], o["reading"]) for o in row.get("overrides", [])
            ]
            encoded.append(codec.encode_input(row["text"], row["lang"], row["fmt"], overrides=ovrs))
        max_len = max(len(e) for e in encoded)
        src_t = torch.zeros((len(encoded), max_len, 4), dtype=torch.long, device=device)
        for i, e in enumerate(encoded):
            src_t[i, : len(e), :] = torch.tensor(e, dtype=torch.long, device=device)
        out_ids = model.generate(src_t, bos_id=codec.dec_bos_id, eos_id=codec.dec_eos_id)
        for ids in out_ids:
            preds.append(codec.decode_target(ids))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    buckets: dict[str, dict] = defaultdict(
        lambda: {
            "count": 0,
            "exact": 0,
            "cer_err": 0,
            "cer_ref": 0,
            "per_err": 0,
            "per_ref": 0,
            "ovr_ok": 0,
            "ovr_total": 0,
        }
    )
    samples = []

    for row, pred in zip(all_rows, preds):
        ref = codec.normalize(row["expected"])
        cer_e, cer_n = compute_cer(pred, ref)
        per_e, per_n = compute_per(pred, ref, row["fmt"])
        exact = int(pred == ref)

        ovrs = row.get("overrides", [])
        ovr_total = len(ovrs)
        ovr_ok = sum(1 for o in ovrs if codec.normalize(o["reading"]) in pred)

        for key in ("__overall__", row["category"]):
            b = buckets[key]
            b["count"] += 1
            b["exact"] += exact
            b["cer_err"] += cer_e
            b["cer_ref"] += cer_n
            b["per_err"] += per_e
            b["per_ref"] += per_n
            b["ovr_ok"] += ovr_ok
            b["ovr_total"] += ovr_total

        samples.append(
            {
                "id": row.get("id", ""),
                "category": row["category"],
                "lang": row["lang"],
                "fmt": row["fmt"],
                "text": row["text"],
                "expected": ref,
                "pred": pred,
                "exact": bool(exact),
            }
        )

    summary = {}
    for key, b in sorted(buckets.items()):
        summary[key] = {
            "count": b["count"],
            "exact_match": b["exact"] / max(b["count"], 1),
            "cer": b["cer_err"] / max(b["cer_ref"], 1),
            "per": b["per_err"] / max(b["per_ref"], 1),
            "override_compliance": (
                b["ovr_ok"] / b["ovr_total"] if b["ovr_total"] > 0 else None
            ),
        }

    return {
        "num_cases": len(all_rows),
        "total_ms": round(elapsed_ms, 2),
        "ms_per_case": round(elapsed_ms / max(len(all_rows), 1), 2),
        "summary": summary,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate unig2p checkpoint on JSONL suites.")
    parser.add_argument("--spec", type=str, default="spec/spec.json")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--suites", type=str, nargs="+", default=["spec/eval_cases.jsonl"])
    parser.add_argument("--size", type=str, default="small")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    codec = UniG2PCodec(spec)
    cfg = ModelConfig.from_spec(spec, size=args.size)
    device = torch.device(args.device)
    model = UniG2PModel(cfg).to(device)
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state["ema_model"] if "ema_model" in state else state["model"])

    report = evaluate_suites(model, codec, args.suites, device=device)
    overall = report["summary"]["__overall__"]
    print(
        f"Cases={report['num_cases']} | CER={overall['cer']*100:.2f}% | "
        f"PER={overall['per']*100:.2f}% | EM={overall['exact_match']*100:.2f}% | "
        f"ms/case={report['ms_per_case']:.2f}"
    )
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
