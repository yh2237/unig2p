"""Unified clean benchmark evaluation suite for unig2p."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unig2p_train.codec import OverrideRule, UniG2PCodec
from unig2p_train.eval import compute_cer, compute_per, edit_distance
try:
    from unig2p_train.model_v2 import build_model
except ImportError:
    build_model = None

ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def predict_rows(
    model: torch.nn.Module, codec: UniG2PCodec, rows: list[dict], device: torch.device, batch_size: int = 128
) -> list[str]:
    preds: list[str] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        enc = []
        for r in chunk:
            ovrs = [OverrideRule(o["surface"], o["reading"]) for o in r.get("overrides", [])]
            enc.append(codec.encode_input(r["text"], r["lang"], r["fmt"], overrides=ovrs))
        ml = max(len(e) for e in enc)
        t = torch.zeros((len(enc), ml, 4), dtype=torch.long, device=device)
        for i, e in enumerate(enc):
            t[i, : len(e), :] = torch.tensor(e, dtype=torch.long, device=device)
        outs = model.generate(t, bos_id=codec.dec_bos_id, eos_id=codec.dec_eos_id)
        for o in outs:
            preds.append(codec.decode_target(o))
    return preds


def load_jsonl(path: Path, limit: int = 0) -> list[dict]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit > 0 else rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=str, default=str(ROOT / "spec" / "spec.json"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ckpt", type=str)
    source.add_argument("--onnx", type=Path, help="Single standalone ORT graph")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent batch-1 CPU requests")
    parser.add_argument("--predictions", type=Path, help="Write per-example generated text")
    parser.add_argument("--only", nargs="+", help="Subset of names for diagnostics")
    parser.add_argument("--full", action="store_true", help="All JKYB, JVS, Wiki and CPP rows")
    parser.add_argument("--split", choices=("dev", "test"), default="test", help="Held-out split for dictionary suites")
    parser.add_argument("--size", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--jkyb-limit", type=int, default=2000)
    parser.add_argument("--wh-limit", type=int, default=500)
    parser.add_argument("--zh-poly-limit", type=int, default=1000)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    codec = UniG2PCodec(spec)
    if args.batch_size < 1 or args.workers < 1:
        parser.error("Worker and batch counts must be positive")
    if args.full:
        args.jkyb_limit = args.wh_limit = args.zh_poly_limit = 0
    if args.onnx:
        sys.path.insert(0, str(ROOT / "runtime" / "python"))
        from unig2p_ort import UniG2POnnx
        engine = UniG2POnnx.from_file(args.onnx)
        if engine.spec != spec:
            parser.error("The embedded spec and scoring codec differ")
    else:
        device = torch.device(args.device)
        state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        size = args.size or state.get("size", "small")
        model = build_model(spec, size=size, pinyin_symbols=state.get("pinyin_symbols", [])).to(device)
        model.load_state_dict(state["ema_model"] if "ema_model" in state else state["model"])
        model.eval()
        del state

    records = []
    def run_suite(name, rows):
        if not rows:
            raise ValueError(f"No samples in {name}")
        if args.onnx:
            def one(r):
                rules = [OverrideRule(**o) for o in r.get("overrides", [])]
                return engine.predict(r["text"], r["lang"], r["fmt"], rules)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                preds = list(pool.map(one, rows))
        else:
            preds = predict_rows(model, codec, rows, device, args.batch_size)
        if len(preds) != len(rows):
            raise ValueError(f"Missing predictions for {name}")
        if args.predictions:
            records.extend(dict(suite=name, id=row.get("id", i), pred=p)
                           for i,(row,p) in enumerate(zip(rows, preds, strict=True)))
        return preds

    def selected(name):
        return args.only is None or name in args.only

    bench_dir = ROOT / "data" / "benchmarks"
    results: dict[str, dict] = {}
    skipped: set[str] = set()

    def test_only_section(name: str) -> bool:
        if args.split != "test":
            if selected(name):
                skipped.add(name)
                print(f"{name:20s} | SKIPPED (test-only suite; --split dev)", flush=True)
            return False
        return selected(name)

    # 1. Standard PER/CER suites
    std_suites = [
        ("es_ipa_dict", bench_dir / "es_ipa_dict.jsonl", "per", 0),
        ("ko_ipa_dict", bench_dir / "ko_ipa_dict.jsonl", "per", 0),
        ("pt_ipa_dict", bench_dir / "pt_ipa_dict.jsonl", "per", 0),
        ("ja_ipa_dict", bench_dir / "ja_ipa_dict.jsonl", "per", 0),
        ("en_ipa_dict", bench_dir / "en_ipa_dict.jsonl", "per", 0),
        ("fr_ipa_dict", bench_dir / "fr_ipa_dict.jsonl", "per", 0),
        ("de_ipa_dict", bench_dir / "de_ipa_dict.jsonl", "per", 0),
        ("nl_ipa_dict", bench_dir / "nl_ipa_dict.jsonl", "per", 0),
        ("vi_ipa_dict", bench_dir / "vi_ipa_dict.jsonl", "per", 0),
        ("fi_ipa_dict", bench_dir / "fi_ipa_dict.jsonl", "per", 0),
        ("ro_ipa_dict", bench_dir / "ro_ipa_dict.jsonl", "per", 0),
        ("sv_ipa_dict", bench_dir / "sv_ipa_dict.jsonl", "per", 0),
        ("sw_ipa_dict", bench_dir / "sw_ipa_dict.jsonl", "per", 0),
        ("yue_ipa_dict", bench_dir / "yue_ipa_dict.jsonl", "per", 0),
        ("is_ipa_dict", bench_dir / "is_ipa_dict.jsonl", "per", 0),
        ("en_cmudict_oov", bench_dir / "en_cmudict_oov.jsonl", "per", 0),
        ("zh_ipa_dict", bench_dir / "zh_ipa_dict.jsonl", "per", 0),
        ("ja_jvs_nonpara", bench_dir / "ja_jvs_nonpara.jsonl", "cer", 0 if args.full else 1000),
    ]
    for name, path, metric, lim in std_suites:
        if not selected(name):
            continue
        lang = name.split("_", 1)[0]
        if lang not in codec.langs:
            skipped.add(name)
            print(f"{name:20s} | SKIPPED (lang {lang!r} not in spec)", flush=True)
            continue
        if args.split == "dev":
            path = path.with_name(path.stem + "_dev.jsonl")
        if not path.is_file():
            if args.split == "dev":
                skipped.add(name)
                print(f"{name:20s} | SKIPPED (no dev split)", flush=True)
                continue
            raise FileNotFoundError(path)
        rows = load_jsonl(path, lim)
        preds = run_suite(name, rows)
        cer_e = cer_n = per_e = per_n = em = 0
        for r, p in zip(rows, preds):
            ref = codec.normalize(r["expected"])
            ce, cn = compute_cer(p, ref)
            pe, pn = compute_per(p, ref, r["fmt"])
            cer_e += ce
            cer_n += cn
            per_e += pe
            per_n += pn
            em += int(p == ref)
        acc = (
            1.0 - (per_e / max(per_n, 1))
            if metric == "per"
            else (1.0 - (cer_e / max(cer_n, 1)) if metric == "cer" else em / max(len(rows), 1))
        )
        results[name] = {
            "n": len(rows),
            "metric": metric,
            "score": round(acc * 100, 2),
            "em": round(em / max(len(rows), 1) * 100, 2),
        }
        print(f"{name:20s} | N={len(rows):5d} | {metric.upper()}_ACC={acc*100:6.2f}% | EM={em/max(len(rows),1)*100:6.2f}%", flush=True)

    # 2. JKYB-Parakeet (target natural_readings hit + CER)
    jkyb_path = bench_dir / "ja_jkyb_parakeet.jsonl"
    if test_only_section(jkyb_path.stem):
        rows = load_jsonl(jkyb_path, args.jkyb_limit)
        preds = run_suite(jkyb_path.stem, rows)
        hits = cer_e = cer_n = 0
        for r, p in zip(rows, preds):
            ref = codec.normalize(r["expected"])
            ce, cn = compute_cer(p, ref)
            cer_e += ce
            cer_n += cn
            if any(nr in p for nr in r.get("natural_readings", [])):
                hits += 1
        results["ja_jkyb_parakeet"] = {
            "n": len(rows),
            "metric": "hit",
            "score": round(hits / max(len(rows), 1) * 100, 2),
            "cer": round(cer_e / max(cer_n, 1) * 100, 2),
        }
        print(f"{'ja_jkyb_parakeet':20s} | N={len(rows):5d} | HIT_ACC={hits/len(rows)*100:6.2f}% | CER={cer_e/cer_n*100:6.2f}%", flush=True)

    # 3. English Wiki Homograph (2-choice expected vs alt edit distance)
    wh_path = bench_dir / "en_wiki_homograph.jsonl"
    if test_only_section(wh_path.stem):
        rows = load_jsonl(wh_path, args.wh_limit)
        preds = run_suite(wh_path.stem, rows)
        hits = 0
        for r, p in zip(rows, preds):
            toks = [t for t in p.split() if t not in (",", ".", "!", "?")]
            exp = re.sub(r"[0-9]", "", r["expected_ipa"].replace("'", "ˈ"))
            alts = [re.sub(r"[0-9]", "", a.replace("'", "ˈ")) for a in r.get("alt_ipas", [])]
            if not toks:
                continue
            d_exp = min(edit_distance(list(t), list(exp)) for t in toks)
            d_alt = min((edit_distance(list(t), list(a)) for t in toks for a in alts), default=999)
            if d_exp < d_alt:
                hits += 1
        results["en_wiki_homograph"] = {
            "n": len(rows),
            "metric": "2choice_acc",
            "score": round(hits / max(len(rows), 1) * 100, 2),
        }
        print(f"{'en_wiki_homograph':20s} | N={len(rows):5d} | 2CHOICE_ACC={hits/len(rows)*100:6.2f}%", flush=True)

    # 3b. ja_tts_g2p_bench (2-choice expected vs alt edit distance + EM)
    tts_path = bench_dir / "ja_tts_g2p_bench.jsonl"
    if test_only_section(tts_path.stem):
        rows = load_jsonl(tts_path)
        preds = run_suite(tts_path.stem, rows)
        hits = em = 0
        for r, p in zip(rows, preds):
            exp = codec.normalize(r["expected"])
            alt = codec.normalize(r["alt"])
            if p == exp:
                em += 1
            if edit_distance(list(p), list(exp)) < edit_distance(list(p), list(alt)):
                hits += 1
        results["ja_tts_g2p_bench"] = {
            "n": len(rows),
            "metric": "2choice_acc",
            "score": round(hits / max(len(rows), 1) * 100, 2),
            "em": round(em / max(len(rows), 1) * 100, 2),
        }
        print(f"{'ja_tts_g2p_bench':20s} | N={len(rows):5d} | 2CHOICE_ACC={hits/len(rows)*100:6.2f}% | EM={em/len(rows)*100:6.2f}%", flush=True)

    # 4. zh_cpp_polyphone (syllable containment)
    zh_path = bench_dir / "zh_cpp_polyphone.jsonl"
    if test_only_section(zh_path.stem):
        rows = load_jsonl(zh_path, args.zh_poly_limit)
        preds = run_suite(zh_path.stem, rows)
        hits = 0
        for r, p in zip(rows, preds):
            exp = codec.normalize(r["expected"])
            if exp in p.split():
                hits += 1
        results["zh_cpp_polyphone"] = {
            "n": len(rows),
            "metric": "syllable_hit",
            "score": round(hits / max(len(rows), 1) * 100, 2),
        }
        print(f"{'zh_cpp_polyphone':20s} | N={len(rows):5d} | HIT_ACC={hits/len(rows)*100:6.2f}%", flush=True)

    # 5. eval_cases.jsonl (smoke + override compliance)
    ev_path = ROOT / "spec" / "eval_cases.jsonl"
    if test_only_section(ev_path.stem):
        rows = load_jsonl(ev_path)
        preds = run_suite(ev_path.stem, rows)
        ovr_ok = ovr_tot = cer_e = cer_n = 0
        for r, p in zip(rows, preds):
            ref = codec.normalize(r["expected"])
            ce, cn = compute_cer(p, ref)
            cer_e += ce
            cer_n += cn
            for o in r.get("overrides", []):
                ovr_tot += 1
                if codec.normalize(o["reading"]) in p:
                    ovr_ok += 1
        results["eval_cases"] = {
            "n": len(rows),
            "cer": round(cer_e / max(cer_n, 1) * 100, 2),
            "ovr": round(ovr_ok / max(ovr_tot, 1) * 100, 2),
        }
        print(f"{'eval_cases':20s} | N={len(rows):5d} | CER={cer_e/cer_n*100:6.2f}% | OVR={ovr_ok/max(ovr_tot,1)*100:6.2f}%", flush=True)

    unknown = set(args.only or ()) - set(results) - skipped
    if unknown:
        raise ValueError(f"Unknown suite names: {unknown}")
    if args.predictions:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions.open("w", encoding="utf-8", newline="\n") as stream:
            for r in records:
                print(json.dumps(r, ensure_ascii=False), file=stream)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
