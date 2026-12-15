"""A separate, synthetic override diagnostic using legacy input text.

This is not an external benchmark. References in the source files are
ignored. Insert one or two arbitrary new readings, then check their exact
occurrence in the requested order on unforced greedy decoding.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict, Counter
from pathlib import Path

import torch

from bench_splits import ROOT, BENCH, read_rows, save_rows, stable_bucket
from eval_extended import load_model, sha256

sys.path.insert(0, str(ROOT/"runtime/python"))
from unig2p_ort import UniG2POnnx, OverrideRule

SETS = {
    "ja_jvs_nonpara": (320, r"[一-龥ァ-ヺー]{2,5}", ("kana_pron", "kana")),
    "en_wiki_homograph": (320, r"[a-zA-Z]{3,12}\b", ("ipa", "arpabet")),
    "zh_cpp_polyphone": (200, r"[一-龥]{2,3}", ("pinyin",)),
    "ko_ipa_dict": (80, r"[가-힣]{2,6}", ("ipa",)),
    "es_ipa_dict": (40, r"[A-Za-záéíóúñ]{3,12}", ("ipa",)),
    "pt_ipa_dict": (40, r"[A-Za-záéíóúãõç]{3,12}", ("ipa",)),
}


def fake(fmt, rng):
    if fmt in ("kana", "kana_pron"):
        return "".join(rng.choices("あえおいぬくみかさのりわしむにはらとんれぐだけぱふこつゆひやたすちる", k=rng.randint(3,7)))
    if fmt == "arpabet":
        return " ".join(rng.choices("HH P T F L N K R IH0 AY1 OW1 UW1 IY0 D AH0 Z".split(), k=rng.randint(4,7)))
    if fmt == "pinyin":
        return " ".join(rng.choices("wan2 qiu4 tai1 mai3 xue2 li4 feng1 jie3 cui4 zun1".split(), k=3))
    return "".join(rng.choices("pakɛshtouɡɪnɑɹfdəmtwæzi", k=rng.randint(4,7)))


def cases(split):
    if split not in ("dev", "check"):
        raise ValueError(split)
    rng = random.Random(131 if split == "dev" else 219)
    for suite, (count, pattern, fmts) in SETS.items():
        sources = [(r["id"], r["lang"], r["text"]) for r in read_rows(BENCH/(suite+".jsonl"))
                   if (stable_bucket(r["text"], 2) == 0) == (split == "dev")]
        rng.shuffle(sources)
        # Only 294 English check rows fit 88 characters. Keep their order
        # and supplement the missing 26 from the same held-out partition.
        # No predictions or reference pronunciations enter this selection.
        if split == "check" and suite == "en_wiki_homograph":
            sources.sort(key=lambda row: len(row[2]) > 88)
        en_limit = 96 if split == "check" else 88
        used = 0
        for ident, lang, text in sources:
            if len(text) > (en_limit if lang == "en" else 40):
                continue
            eligible = [(m.start(), m.group()) for m in re.finditer(pattern,text) if text.count(m.group()) == 1]
            if not eligible:
                continue
            chosen = sorted(rng.sample(eligible, 2 if len(eligible) >= 2 and used%4 == 0 else 1))
            fmt = fmts[used%len(fmts)]
            ovr = [dict(surface=s,reading=fake(fmt,rng)) for _,s in chosen]
            yield dict(id=ident, lang=lang, fmt=fmt, text=text, overrides=ovr)
            used += 1
            if used == count:
                break
        if used != count:
            raise ValueError(f"Insufficient diagnostic inputs {suite} ({used}/{count})")


def in_order(pred, rules):
    matched = 0
    start = 0
    for rule in rules:
        idx = pred.find(rule["reading"], start)
        if idx != -1:
            matched += 1
            start = idx + len(rule["reading"])
    return matched


@torch.inference_mode()
def evaluate(a):
    rows = sorted(cases(a.split), key=lambda r: (r["lang"],r["fmt"],len(r["text"])))
    predictions = []
    if a.ckpt:
        model, codec = load_model(a.ckpt,a.device)
        for start in range(0,len(rows),a.batch_size):
            batch = rows[start:start+a.batch_size]
            encoded = [codec.encode_input(r["text"], r["lang"], r["fmt"],
                       [OverrideRule(**o) for o in r["overrides"]], max_len=10000) for r in batch]
            width = max(map(len, encoded))
            if width > codec.enc_max_len:
                raise ValueError("Truncated diagnostic")
            src = torch.tensor([e + [[0]*4]*(width-len(e)) for e in encoded], device=a.device)
            outputs = model.generate(src,max_len=384)
            predictions.extend(codec.decode_target(x) for x in outputs)
    else:
        m = UniG2POnnx.from_file(a.onnx)
        for r in rows:
            predictions.append(m.predict(r["text"],r["lang"],r["fmt"],
                                          [OverrideRule(**o) for o in r["overrides"]],max_len=384))
    stats, details = defaultdict(Counter), []
    for row, pred in zip(rows,predictions,strict=True):
        n = len(row["overrides"])
        ok = in_order(pred,row["overrides"])
        for k in (row["lang"]+"/"+row["fmt"], "all"):
            stats[k].update(dict(rows=1, spans=n, correct=ok, exact=int(ok==n)))
        details.append(dict(**row, pred=pred, correct=ok))
    report = {}
    for k, s in stats.items():
        report[k] = {**s, "span_pct":round(100*s["correct"]/s["spans"],4), "row_pct":round(100*s["exact"]/s["rows"],4)}
        print(k, s["correct"], "/", s["spans"], report[k]["span_pct"], flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    save_rows(a.out/"predictions.jsonl",details)
    result = {"split":a.split, "synthetic":True, "model_sha256":sha256(a.ckpt or a.onnx), "results":report}
    (a.out/"scores.json").write_text(json.dumps(result,indent=2)+"\n","utf-8")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    model=ap.add_mutually_exclusive_group(required=True)
    model.add_argument("--ckpt",type=Path)
    model.add_argument("--onnx",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--split",choices=["dev","check"],default="dev")
    ap.add_argument("--batch-size",type=int,default=48)
    ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    evaluate(ap.parse_args())
