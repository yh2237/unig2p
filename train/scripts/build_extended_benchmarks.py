"""Build fixed, disjoint G2P evaluations and a cross-format training blocklist.

Source rows live in data/benchmarks_raw. We leave the original 13-suite
inputs and scores untouched. See the benchmark protocol for metric details.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from bench_splits import BENCH, EXT, HISTORY, LEGACY, ROOT, english_words, key, read_rows, save_rows, stable_bucket
from fetch_extended_benchmarks import CHECKSUMS, RAW, download, sha256, speakers


def hira(s: str) -> str:
    return "".join(chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c for c in s)


def kana_pair(line: str):
    ident, fields = line.strip().split(":", 1)
    surface, reading = fields.split(",")
    surface = re.sub(r"\([ぁ-ゖー]+\)", "", surface)
    if any(c in surface for c in "()（）"):
        raise ValueError(f"Check unstripped ruby at {ident}")
    return ident, surface, hira(reading)


def example(ident, lang, fmt, text, expected, **extra):
    if not text.strip() or "\n" in text or "\r" in text:
        raise ValueError(f"Invalid input at {ident}")
    return {"id": ident, "lang": lang, "fmt": fmt, "text": text, "expected": expected, **extra}


def aishell(raw: Path):
    for name, entry in speakers(raw):
        rows = json.loads((raw / name).read_text("utf-8"))
        if len(rows) != entry["records"]:
            raise ValueError(name)
        for r in rows:
            if r["split"] not in ("train", "test") or r["source"] != "aishell3" or r["license"] != "Apache-2.0":
                raise ValueError(f"Unexpected speaker metadata at {name}")
            yield r["split"], example(r["id"], "zh", "pinyin", r["text"], r["pinyin"])


def cpp_dev(raw: Path):
    sent = (raw / "cpp_dev.sent").read_text("utf-8").splitlines()
    labels = (raw / "cpp_dev.lb").read_text("utf-8").splitlines()
    for i, (s, lb) in enumerate(zip(sent, labels, strict=True)):
        yield example(f"cpp_dev_{i:05}", "zh", "pinyin", s.replace("▁", "").strip(), lb.strip(), target_marked=s.strip())


def sources(raw: Path):
    import yaml

    for name, path in (("ja_ita", "ita_emotion.txt"), ("ja_ita", "ita_recitation.txt"), ("ja_rohan", "rohan.txt")):
        for line in (raw / path).read_text("utf-8-sig").splitlines():
            ident, text, yomi = kana_pair(line)
            split = "dev" if name == "ja_rohan" and stable_bucket(text) == 0 else "test"
            yield name, split, example(ident, "ja", "kana_pron", text, yomi)
    jsut = yaml.load((raw / "jsut.yaml").read_text("utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    for ident, row in jsut.items():
        text = row["text_level0"]
        yield "ja_jsut", "dev" if stable_bucket(text) == 0 else "test", example(
            ident, "ja", "kana_pron", text, row["kana_level0"]
        )
    for split in ("test", "dev"):
        for i, line in enumerate((raw / f"eng_us_{split}.tsv").read_text("utf-8").splitlines()):
            word, phones = line.split("\t")
            yield "en_sig21", split, example(f"sig21_{split}_{i}", "en", "ipa", word, phones)
        for r in json.loads((raw / f"ko_{split}.json").read_text("utf-8")):
            if r["lang"] != "ko" or r["split"] != split:
                raise ValueError(r["id"])
            yield "ko_ugtphon", split, example(r["id"], "ko", "ipa", r["text"], r["phonemes"])
    for split, row in aishell(raw):
        if split == "test":
            yield "zh_aishell3", "test", row
        elif stable_bucket(row["text"], 40) == 0:
            yield "zh_aishell3", "dev", row
    for row in cpp_dev(raw):
        yield "zh_cpp_dev", "dev", row


def audit_history(queries: set[str], en_queries: set[str], files=HISTORY):
    seen, words, exact = set(), set(), set()
    folded = {key(s) for s in queries}
    nfc = {unicodedata.normalize("NFC", s) for s in queries}
    shards = {}
    for path in files:
        n = 0
        for row in read_rows(path):
            n += 1
            text = row["text"]
            k = key(text)
            if k in folded:
                seen.add(k)
                if unicodedata.normalize("NFC", text) in nfc:
                    exact.add(unicodedata.normalize("NFC", text))
            if re.search("[a-zA-ZＡ-Ｚａ-ｚ]", text):
                words.update(en_queries.intersection(english_words(text)))
        shards[path.relative_to(ROOT).as_posix()] = {"n": n, "sha256": sha256(path)}
    return seen, words, exact, shards


def write_input_gate(out: Path, inputs, oov):
    # Keep a separate input-only file. The legacy fetcher also consumes this
    # when it rebuilds _exclude_texts.txt from scratch.
    for filename, values in (("_inputs.txt", inputs), ("_oov.txt", oov)):
        (out / filename).write_text("\n".join(sorted(values)) + "\n", encoding="utf-8", newline="\n")


def prepare(raw: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    entries = list(sources(raw))
    # The test split gets priority when an upstream train record is repeated
    # in test. Every occurrence, including the train copy, will be blocked.
    entries.sort(key=lambda x: (x[1] != "test", x[0], x[2]["id"]))
    legacy = {p.stem: {r["text"] for r in read_rows(p)} for p in LEGACY}
    legacy_texts = set().union(*legacy.values())
    legacy_keys = {key(s) for s in legacy_texts}
    raw_eval = ROOT / "data/benchmarks_raw/wiki_homograph/eval"
    import csv
    for file in sorted(raw_eval.glob("*.tsv")):
        with file.open(encoding="utf-8") as fp:
            legacy_texts.update(r["sentence"].strip() for r in csv.DictReader(fp, delimiter="\t"))
    legacy_keys.update(key(s) for s in legacy_texts)
    # JSUT and JVS can represent the same utterance with *different* text.
    jvs_ids = {r["id"].split("_", 1)[-1] for r in read_rows(BENCH / "ja_jvs_nonpara.jsonl")}
    inputs = legacy_texts | {r["text"] for _, _, r in entries}
    oov = legacy["en_cmudict_oov"] | legacy["en_ipa_dict"] | {r["text"] for n, _, r in entries if n == "en_sig21"}
    seen, words, exact, shards = audit_history(inputs, {key(w) for w in oov})
    # Legacy overlap is informational. These rows still belong in the old report.
    legacy_report = {
        n: {"unique": len(ts), "history_overlap": sum(key(t) in seen for t in ts),
            "exact_NFC": sum(unicodedata.normalize("NFC", t) in exact for t in ts)}
        for n, ts in legacy.items()
    }
    print("Historical inputs", json.dumps(legacy_report, ensure_ascii=False), flush=True)
    kept = defaultdict(list)
    stats = defaultdict(Counter)
    assigned = set()
    for name, split, r in entries:
        k = key(r["text"])
        stat = stats[f"{split}/{name}"]
        stat["raw"] += 1
        if not r["expected"].strip() or not k:
            stat["empty"] += 1
        elif name == "ja_jsut" and r["id"] in jvs_ids:
            stat["jvs_id"] += 1
        elif k in legacy_keys:
            stat["legacy"] += 1
        elif k in seen:
            stat["history"] += 1
        elif name == "en_sig21" and k in words:
            stat["in_context"] += 1
        elif k in assigned:
            stat["duplicate"] += 1
        else:
            assigned.add(k)
            stat["kept"] += 1
            kept[split, name].append(r)
    expected = {
        "test/ja_ita": 424, "test/zh_aishell3": 24773, "test/ko_ugtphon": 275, "dev/ko_ugtphon": 246,
        "test/en_sig21": 4168, "dev/en_sig21": 4168, "dev/zh_cpp_dev": 9893,
    }
    for name, n in expected.items():
        if stats[name]["raw"] != n:
            raise ValueError((name, n, stats[name]))
    for name, n in (("ja_rohan", 4600), ("ja_jsut", 5000)):
        if sum(stats[s + "/" + name]["raw"] for s in ("test", "dev")) != n:
            raise ValueError(name)
    for (split, name), rows in sorted(kept.items()):
        dst = out / split / (name + ".jsonl")
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(dst)
        save_rows(dst, rows)
        stats[f"{split}/{name}"]["sha256"] = sha256(dst)
    # SIGMORPHON words already seen in earlier training (including very
    # common function words) are never scored. Block them as standalone
    # inputs, but apply the much stronger in-sentence ban to scored words.
    scored = {r["text"] for split in ("dev", "test") for r in kept[split, "en_sig21"]}
    write_input_gate(out, inputs, legacy["en_cmudict_oov"] | legacy["en_ipa_dict"] | scored)
    manifest = {
        "version": 1, "raw": {k: v for k, v in CHECKSUMS.items() if k != "ko_train.json"},
        "history": shards, "legacy_NFKC_punctuation_folded": legacy_report,
        "inputs_sha256": sha256(out / "_inputs.txt"), "oov_sha256": sha256(out / "_oov.txt"),
        "suites": stats,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", "utf-8")
    for k, counts in sorted(stats.items()):
        print(k, {s: n for s, n in counts.items() if s != "sha256"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=EXT)
    parser.add_argument("--offline", action="store_true")
    opts = parser.parse_args()
    download(opts.raw, offline=opts.offline)
    prepare(opts.raw, opts.out)
