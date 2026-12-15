"""Download pinned text-only G2P evaluation sources. No model or training imports."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/benchmarks_raw/extended"
GITHUB = "https://raw.githubusercontent.com/"
ITA = "mmorise/ita-corpus/994844bcac6925c900fd4ab45beab11b0b9ea7bd/"
SIG = "sigmorphon/2021-task1/821bcdece5a47820872215969f275004b0abe80c/data/high/"
UGT = "naver-ai/UGTPHON/ef0d5a09c2ea1874c7206020f875cbd9cfea2f54/ko/"
AISHELL = "fbngrm/mandarin-sentence-audio/d5517c95830785e077c2fc10e6587f425066da9a/"
CPP = "kakaobrain/g2pm/170526efad0a3ef9b55a9ad4579f73218f9be06c/data/"
SOURCES = {
    "ita_emotion.txt": ITA + "emotion_transcript_utf8.txt",
    "ita_recitation.txt": ITA + "recitation_transcript_utf8.txt",
    "rohan.txt": "mmorise/rohan4600/98082649e1e0d36e950fda1dbc862705acdee6f2/Rohan4600_transcript_utf8.txt",
    "jsut.yaml": "sarulab-speech/jsut-label/1978271ca6212e1ea742da8f149160f5679e8971/text_kana/basic5000.yaml",
    **{f"eng_us_{s}.tsv": SIG + f"eng_us_{s}.tsv" for s in ("dev", "test")},
    **{f"ko_{s}.json": UGT + f"{s}.json" for s in ("dev", "test")},
    **{f"cpp_dev.{s}": CPP + f"dev.{s}" for s in ("sent", "lb")},
    "aishell_manifest.json": AISHELL + "manifest.json",
}


CHECKSUMS = {
    "aishell_manifest.json": "a4ee9eb5d039abebc3faf28d136e857c521474d6f66ad3eb0c67b9bea9bd2944",
    "cpp_dev.lb": "61d0cbc31e38cddfba8502f73504df95700f85b827c61587cff492b6881e8690",
    "cpp_dev.sent": "57add0fe20514112ee93516ad25491ecae649363a291a12b62f31b5dd355273e",
    "eng_us_dev.tsv": "dcce99504c5f8a00ebf13499aa4d4c2b7fc37614b65127c98aa871855e77080e",
    "eng_us_test.tsv": "726192932a69a7197348ee64898613e94968234ce426cfc67d984baf5ddd317c",
    "ita_emotion.txt": "4d03d760b1a5cb49deee519b357f758a63cd75cab00d5cf441694414e859a3b6",
    "ita_recitation.txt": "385fe5ed754ce0363510526a0ca09ebd657682e3a5097fcbaa757f6b239ffbd9",
    "jsut.yaml": "9879f4157f057630e095d6397a10ecbd7b459231b5eb009b7f64a4e7c8caef70",
    "ko_dev.json": "8a27047ff59cb57b80302fda95e5d4ba385e5678774098a332e06360432d4df1",
    "ko_test.json": "74da9b6c973ebf573732cb336f57f476ce8b078d404ef183c489523d90c88bed",
    "ko_train.json": "5fed8ec6f01bc5c0af19355b4c883c9333acb047a2d21b9a36add17fc5e5875e",
    "rohan.txt": "5fec8036f05532f87a599e9f247885307f9501c7963c3be9091d0ab6ce5ffc50",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(path: Path, source: str, checksum: str | None = None, *, offline: bool = False) -> str:
    if path.exists() and path.stat().st_size:
        actual = sha256(path)
        if checksum and actual != checksum:
            raise ValueError(f"Corrupt cache at {path}: {actual} != {checksum}")
        return actual
    if offline:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            response = requests.get(GITHUB + source, timeout=(12, 60))
            response.raise_for_status()
            content = response.content
            if not content or content.lstrip().lower().startswith(b"<!doctype html"):
                raise ValueError(f"Invalid file from {source}")
            actual = hashlib.sha256(content).hexdigest()
            if checksum and checksum != actual:
                raise ValueError(f"Checksum mismatch for {source}")
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(content)
            tmp.replace(path)
            return actual
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def speakers(raw: Path):
    manifest = json.loads((raw / "aishell_manifest.json").read_text("utf-8"))
    for name, entry in sorted(manifest["files"].items()):
        if re.fullmatch(r"data/aishell3/SSB[0-9]{4}\.json", name):
            yield name, entry


def download(raw: Path, *, offline: bool = False, include_train: bool = False) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    sources = SOURCES.copy()
    if include_train:
        sources["ko_train.json"] = UGT + "train.json"
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = {
            name: pool.submit(fetch, raw / name, remote, CHECKSUMS[name], offline=offline)
            for name, remote in sources.items()
        }
        for name, future in pending.items():
            print(name, future.result(), flush=True)
        # The upstream manifest contains checksums for each speaker. Only the
        # transcript JSON shards are needed, never audio or Tatoeba material.
        shards = list(speakers(raw))
        if sum(r["records"] for _, r in shards) != 88035:
            raise ValueError("Incomplete AISHELL-3 manifest")
        tasks = [
            pool.submit(fetch, raw / name, AISHELL + name, r["sha256"], offline=offline)
            for name, r in shards
        ]
        for i, task in enumerate(tasks, 1):
            task.result()
            if i % 50 == 0 or i == len(tasks):
                print(f"AISHELL-3 metadata {i}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--include-train", action="store_true", help="Also fetch the Apache-2.0 Korean training split")
    opts = parser.parse_args()
    download(opts.raw, offline=opts.offline, include_train=opts.include_train)
