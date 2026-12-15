"""Input-only overlap checks shared by extended evaluation and continued training."""

from __future__ import annotations

import hashlib
import gzip
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BENCH = DATA / "benchmarks"
EXT = BENCH / "extended"
G2PL = BENCH / "extended_g2pl"
# Union over the v2/v3 lineage. Keep explicit! A new file must never silently
# alter the test set if the benchmark builder is run after fine-tuning.
HISTORY = [
    *(DATA / "clean" / (name + ".jsonl") for name in (
        "en_clean", "en_clean_noconflict", "en_hardneg_stage3", "en_hardneg_stage4",
        "en_homographs_clean", "en_homographs_hardneg", "en_homographs_stage2",
        "en_numbers_clean", "ipa_dict_boost_clean", "ja_clean", "ja_clean_noconflict",
        "ja_context_heteronyms", "ja_context_heteronyms_verified", "ja_hardneg_l4",
        "ja_hardneg_stage3", "ja_hardneg_stage4", "ja_multisent_clean",
        "ja_numerals_hardneg", "ja_targeted_stage2", "xling_clean",
        "zh_polyphone_hardneg", "zh_polyphone_hardneg_clean",
    )),
    DATA / "full/multi_full.jsonl",
    DATA / "extra/zh_cpp_extra.jsonl",
]
LEGACY = [
    *(BENCH / (name + ".jsonl") for name in (
        "en_cmudict_oov", "en_ipa_dict", "en_wiki_homograph", "es_ipa_dict",
        "ja_ipa_dict", "ja_jkyb_parakeet", "ja_joyo_kanji", "ja_jvs_nonpara",
        "ja_tts_g2p_bench", "ko_ipa_dict", "pt_ipa_dict", "zh_cpp_polyphone",
        "zh_ipa_dict", "clean_val_mix",
    )),
    ROOT / "spec/eval_cases.jsonl",
]


def read_rows(path: Path):
    with path.open(encoding="utf-8-sig") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def save_rows(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def additional_inputs(bench: Path = BENCH):
    """Include benchmarks acquired *after* the original download step."""
    for name in ("en_cmudict_oov", "ja_joyo_kanji", "clean_val_mix"):
        path = bench / (name + ".jsonl")
        if path.is_file():
            for row in read_rows(path):
                yield row["text"]
    for folder in ("extended", "extended_g2pl"):
        extras = bench / folder / "_inputs.txt"
        if extras.exists():
            yield from extras.read_text("utf-8").splitlines()


def cmu_partition(source: Path, bench: Path, exclude: set[str], norm, limit=2000):
    """Choose the CMU OOV split once, before preparing *any* English format.

    Keep the historical order/hash policy for a new split and reuse a frozen
    file on every subsequent build, including after it enters the blocklist.
    """
    output = bench / "en_cmudict_oov.jsonl"
    locked = output.exists()
    held = list(read_rows(output)) if locked else []
    if locked and (not held or len({norm(r["text"]) for r in held}) != len(held)):
        raise ValueError(f"Empty or duplicated CMU split: {output}")
    exclude.update(norm(r["text"]) for r in held)
    train = []
    with gzip.open(source, "rt", encoding="utf-8") as fp:
        for line in fp:
            fields = line.split("#", 1)[0].strip().split()
            if len(fields) < 2:
                continue
            w = fields[0].lower()
            if not re.fullmatch(r"[a-z][a-z'\-]*", w) or norm(w) in exclude:
                continue
            phones = " ".join(fields[1:])
            if (not locked and len(held) < limit
                    and int(hashlib.md5(w.encode("utf-8")).hexdigest()[:8], 16) % 100 < 5):
                held.append(dict(id=f"cmu_oov_{len(held):04d}", lang="en", fmt="arpabet",
                                 category="en_cmudict_oov", text=w, expected=phones))
                exclude.add(norm(w))
            else:
                train.append((w, phones))
    if not locked:
        if not held:
            raise ValueError("No eligible CMU holdout")
        save_rows(output, held)
    return train, held


def key(text: str) -> str:
    """Case, half/full width, whitespace, separators and punctuation are not novel inputs."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    stripped = re.sub(r"[\W_]+", "", folded)
    # Retain a nonempty identity even for a punctuation-only dictionary item.
    return stripped or "".join(folded.split())


def english_words(text: str) -> set[str]:
    s = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return set(re.findall("[a-z]+", s)) | {
        key(x) for x in re.findall("[a-z]+(?:['-][a-z]+)+", s)
    }


def stable_bucket(text: str, modulus: int = 10) -> int:
    digest = hashlib.sha256(("unig2p-ext-1\n" + key(text)).encode()).digest()
    return int.from_bytes(digest[:8], "big") % modulus


class Holdout:
    """A single cross-language gate. Never expose references to a data generator."""

    def __init__(self, texts, oov_words):
        self.texts = {key(t) for t in texts}
        self.oov_words = {key(w) for w in oov_words if w.strip()}

    @classmethod
    def from_dir(cls, root: Path = EXT):
        # Both files contain inputs only, including rows excluded from scoring.
        gate = cls(
            (root / "_inputs.txt").read_text("utf-8").splitlines(),
            (root / "_oov.txt").read_text("utf-8").splitlines(),
        )
        if root == EXT and G2PL.exists():
            info = json.loads((G2PL / "manifest.json").read_text("utf-8"))
            for path, name in ((EXT / "manifest.json", "base_manifest"), (G2PL / "_inputs.txt", "inputs")):
                if hashlib.sha256(path.read_bytes()).hexdigest() != info[name + "_sha256"]:
                    raise ValueError(f"Changed supplemental holdout dependency {path}")
            extra = cls.from_dir(G2PL)
            if extra.texts & gate.texts or extra.oov_words:
                raise ValueError("Invalid supplemental holdout")
            gate.texts.update(extra.texts)
        return gate

    def excludes(self, text: str) -> bool:
        if not text.strip() or key(text) in self.texts:
            return True
        return bool(self.oov_words.intersection(english_words(text)))
