"""Zero-PyTorch ONNX Runtime inference engine for unig2p (depends only on onnxruntime + numpy)."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np


_ARPA_VOWELS = frozenset(
    ("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW")
)
_ARPA_CONSONANTS = frozenset(
    ("B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH")
)
_ARPA_PUNCT = frozenset(("/", ".", ",", "!", "?", ";", ":", "-", "'", '"', "(", ")"))
_ARPA_VALID = _ARPA_CONSONANTS | frozenset(f"{v}{s}" for v in _ARPA_VOWELS for s in ("0", "1", "2")) | _ARPA_PUNCT
_ARPA_FIX = {
    "EE0": ("IY0",), "EE1": ("IY1",), "EE2": ("IY2",),
    "EA0": ("IY0",), "EA1": ("IY1",), "EA2": ("IY2",),
    "AR0": ("AA0", "R"), "AR1": ("AA1", "R"), "AR2": ("AA2", "R"),
    "E0": ("EH0",), "E1": ("EH1",), "E2": ("EH2",),
    "A0": ("AH0",), "A1": ("AH1",), "A2": ("AH2",),
    "I0": ("IH0",), "I1": ("IH1",), "I2": ("IH2",),
    "O0": ("OW0",), "O1": ("OW1",), "O2": ("OW2",),
    "U0": ("UH0",), "U1": ("UH1",), "U2": ("UH2",),
    "J": ("JH",), "H": ("HH",), "C": ("K",), "Q": ("K",),
    "X": ("K", "S"), "KH": ("K",), "NY": ("N", "Y"), "SY": ("S", "Y"),
}
_ARPA_PIECES = sorted(
    set(_ARPA_VALID) | set(_ARPA_VOWELS) | set(_ARPA_FIX.keys()),
    key=len,
    reverse=True,
)


def repair_arpabet(text: str) -> str:
    """Dictionary-free ARPAbet grammar repair for rare CTC spacing/stress glitches."""
    if not text:
        return text
    out: list[str] = []
    for raw in text.split():
        if raw in _ARPA_VALID:
            out.append(raw)
            continue
        tok = raw.upper()
        if tok in _ARPA_VALID:
            out.append(tok)
            continue
        if tok in _ARPA_VOWELS:
            out.append(tok + "0")
            continue
        if tok in _ARPA_FIX:
            out.extend(_ARPA_FIX[tok])
            continue
        # Strip misplaced stress digit on a consonant (e.g. Y0 -> Y)
        if len(tok) >= 2 and tok[-1] in "012" and tok[:-1] in _ARPA_CONSONANTS:
            out.append(tok[:-1])
            continue
        # Longest-match greedy segmentation of merged tokens (e.g. LAH0 -> L AH0, SHY -> SH Y)
        i, n = 0, len(tok)
        seg: list[str] = []
        while i < n:
            matched = False
            for piece in _ARPA_PIECES:
                if tok.startswith(piece, i):
                    if piece in _ARPA_VALID:
                        seg.append(piece)
                    elif piece in _ARPA_VOWELS:
                        seg.append(piece + "0")
                    elif piece in _ARPA_FIX:
                        seg.extend(_ARPA_FIX[piece])
                    i += len(piece)
                    matched = True
                    break
            if not matched:
                i += 1
        out.extend(seg)
    # Collapse empty slash runs (e.g. "/ /") and strip dangling edge slashes.
    cleaned: list[str] = []
    for tok in out:
        if tok == "/" and (not cleaned or cleaned[-1] == "/"):
            continue
        cleaned.append(tok)
    while cleaned and cleaned[-1] == "/":
        cleaned.pop()
    return " ".join(cleaned)


_EMOJI_CTRL_RE = re.compile(
    r"(?:[0-9#*]\ufe0f?\u20e3|[\u200d\u20e3\ufe0e\ufe0f\u231a-\u23ff\u2b00-\u2bff\U0001f000-\U0001faff\U00002600-\U000027bf])"
)
_FW_ALNUM_TRANS = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
)
_FW_ALL_TRANS = str.maketrans(
    {chr(c): chr(c - 0xFEE0) for c in range(0xFF01, 0xFF5F)} | {"\u3000": " "}
)
_ABBREV_END_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.$", re.IGNORECASE)


def _sanitize_input(text: str, lang: str) -> str:
    stripped = _EMOJI_CTRL_RE.sub("", text)
    if stripped != text:
        text = re.sub(r"[ \t]{2,}", " ", stripped).strip()
    if lang not in ("ja", "zh", "yue", "ko"):
        text = text.translate(_FW_ALL_TRANS)
    else:
        text = text.translate(_FW_ALNUM_TRANS)
    return text


def _clean_kana_accent(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"'{2,}", "'", text)
    text = re.sub(r"[ \t]*/[ \t]*", " / ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def text_segments(text: str, lang: str, fmt: str):
    """Return (separator, text) pairs. Keep every input character.

    Long Korean IPA sequences use many UTF-8 fallback tokens. Keep word
    boundaries where possible and isolate strings of repeated standalone
    jamo, which otherwise cause unbounded decoder loops. This function
    neither looks up pronunciations nor inserts or copies phone strings.
    """
    if (lang, fmt) != ("ko", "ipa") or not text.strip():
        return [("", text)]
    out: list[tuple[str, str]] = []
    locked = False
    for m in re.finditer(r"(\s*)(\S+)", text):
        space, word = m.groups()
        if re.search(r"([ㄱ-ㆎ])\1{2,}", word):
            for piece in re.split(r"([ㄱ-ㆎ]{2,})", word):
                size = 5 if re.fullmatch("[ㄱ-ㆎ]+", piece) else 16
                for i in range(0, len(piece), size):
                    out.append((space, piece[i:i+size]))
                    space = ""
            locked = True
        elif out and not locked and len(out[-1][1])+len(space)+len(word) <= 16:
            sep, prev = out[-1]
            out[-1] = sep, prev+space+word
        else:
            for i in range(0, len(word), 16):
                out.append((space if i == 0 else "", word[i:i+16]))
            locked = False
    trailing = text[len(text.rstrip()):]
    if trailing:
        sep, last = out[-1]
        out[-1] = sep, last+trailing
    return out


@dataclass(frozen=True)
class OverrideRule:
    surface: str
    reading: str


def load_overrides(path: str | Path) -> list[OverrideRule]:
    """Load override rules from a JSON, TSV, or KEY=VALUE text file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            pairs = list(data.items())
        elif isinstance(data, list):
            pairs = []
            for item in data:
                if not isinstance(item, dict) or "surface" not in item or "reading" not in item:
                    raise ValueError("JSON override list entries need 'surface' and 'reading' keys")
                pairs.append((item["surface"], item["reading"]))
        else:
            raise ValueError("JSON override dictionary must be an object or a list of objects")
        rules: list[OverrideRule] = []
        for surface, reading in pairs:
            if not isinstance(surface, str) or not isinstance(reading, str) or not surface or not reading:
                raise ValueError("Override surfaces and readings must be non-empty strings")
            rules.append(OverrideRule(surface, reading))
        return rules

    rules = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            surface, reading = line.split("\t", 1)
        elif "=" in line:
            surface, reading = line.split("=", 1)
        else:
            raise ValueError(
                f"Invalid override line {lineno}: expected SURFACE<TAB>READING or SURFACE=READING"
            )
        surface, reading = surface.strip(), reading.strip()
        if not surface or not reading:
            raise ValueError(f"Invalid override line {lineno}: empty surface or reading")
        rules.append(OverrideRule(surface, reading))
    return rules


class UniG2POnnx:
    @classmethod
    def from_file(cls, model_path: str | Path, intra_op_threads: int = 1):
        """Open a self-contained model. The codec and config live in ONNX metadata."""
        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        return cls(None, model_path, intra_op_threads=intra_op_threads)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "0yh/unig2p",
        filename: str = "unig2p.int8.onnx",
        revision: str | None = None,
        intra_op_threads: int = 1,
    ):
        """Download a model from the Hugging Face Hub and open it with :meth:`from_file`."""
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "UniG2POnnx.from_pretrained requires huggingface_hub. "
                "Install it with: pip install huggingface_hub"
            ) from exc
        model_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
        )
        return cls.from_file(model_path, intra_op_threads=intra_op_threads)

    def __init__(
        self,
        spec_path: str | Path | None,
        model_dir: str | Path,
        quantized: bool = True,
        intra_op_threads: int = 1,
    ) -> None:
        import onnxruntime as ort
        m_dir = Path(model_dir)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = intra_op_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.single = None
        if m_dir.is_file():
            self.single = ort.InferenceSession(
                str(m_dir), sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )
            props = self.single.get_modelmeta().custom_metadata_map
            self.spec = json.loads(props["unig2p.spec"])
            self.meta = json.loads(props["unig2p.meta"])
        else:
            if spec_path is None:
                raise ValueError("A split encoder/decoder needs spec.json")
            self.spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
            self.meta = json.loads((m_dir / "model_meta.json").read_text(encoding="utf-8"))

        self.norm_form: str = self.spec.get("normalization", "NFC")
        enc = self.spec["encoder"]
        self.enc_byte_offset: int = int(enc["byte_offset"])
        self.bytes_per_char: int = int(enc["bytes_per_char"])
        self.enc_max_len: int = int(enc["max_len"])
        self.langs: dict[str, int] = dict(enc["langs"])
        self.formats: dict[str, int] = dict(enc["formats"])
        sp = enc["special"]
        self.enc_pad = sp["<pad>"]
        self.enc_bos = sp["<bos>"]
        self.enc_eos = sp["<eos>"]
        self.ovr_start = sp["<ovr_start>"]
        self.ovr_sep = sp["<ovr_sep>"]
        self.ovr_end = sp["<ovr_end>"]

        dec = self.spec["decoder"]
        self.dec_byte_offset: int = int(dec["byte_fallback_offset"])
        self.id_to_token: list[str] = list(dec["id_to_token"])
        dsp = dec["special"]
        self.dec_pad = dsp["<pad>"]
        self.dec_bos = dsp["<bos>"]
        self.dec_eos = dsp["<eos>"]
        self.dec_unk = dsp["<unk>"]

        self.is_nar: bool = self.meta.get("arch") == "nar_ctc"
        self.n_dec: int = int(self.meta.get("dec_layers", 0))
        self.n_heads: int = int(self.meta["n_heads"])
        self.head_dim: int = int(self.meta["head_dim"])

        if self.single is not None:
            return

        suffix = ".int8.onnx" if quantized else ".onnx"
        self.enc_sess = ort.InferenceSession(
            str(m_dir / f"encoder{suffix}"), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.dec_sess = ort.InferenceSession(
            str(m_dir / f"decoder_step{suffix}"), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        if self.meta.get("aligned_formats"):
            self.pinyin_sess = ort.InferenceSession(
                str(m_dir / f"pinyin{suffix}"), sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )

    def _norm(self, s: str) -> str:
        return unicodedata.normalize(self.norm_form, s)

    def _encode_input(
        self, text: str, lang: str, fmt: str, overrides: Sequence[OverrideRule] | None = None
    ) -> np.ndarray:
        text = self._norm(text)
        slots: list[list[int]] = [
            [self.enc_bos, 0, 0, 0],
            [self.langs[lang], 0, 0, 0],
            [self.formats[fmt], 0, 0, 0],
        ]

        def add_str(s: str) -> None:
            for ch in s:
                raw = ch.encode("utf-8")
                row = [self.enc_byte_offset + b for b in raw]
                while len(row) < self.bytes_per_char:
                    row.append(self.enc_pad)
                slots.append(row)

        if not overrides:
            add_str(text)
        else:
            rules = sorted(
                [OverrideRule(self._norm(r.surface), self._norm(r.reading)) for r in overrides if r.surface],
                key=lambda r: len(r.surface),
                reverse=True,
            )
            i, n = 0, len(text)
            while i < n:
                hit = next((r for r in rules if text.startswith(r.surface, i)), None)
                if hit is not None:
                    slots.append([self.ovr_start, 0, 0, 0])
                    add_str(hit.surface)
                    slots.append([self.ovr_sep, 0, 0, 0])
                    add_str(hit.reading)
                    slots.append([self.ovr_end, 0, 0, 0])
                    i += len(hit.surface)
                else:
                    add_str(text[i])
                    i += 1

        if len(slots) >= self.enc_max_len:
            if "inline_copy_id" in self.meta:
                raise ValueError(
                    f"Input requires {len(slots)+1} slots including control and override values, "
                    f"but this model accepts at most {self.enc_max_len}. Split it into shorter utterances."
                )
            slots = slots[: self.enc_max_len - 1]
        slots.append([self.enc_eos, 0, 0, 0])
        return np.asarray([slots], dtype=np.int64)

    def _decode_ids(self, ids: Sequence[int]) -> str:
        out: list[str] = []
        buf = bytearray()

        def flush() -> None:
            if buf:
                out.append(buf.decode("utf-8", errors="ignore"))
                buf.clear()

        for tid in ids:
            if tid == self.dec_eos:
                break
            if tid in (self.dec_pad, self.dec_bos, self.dec_unk):
                continue
            if tid >= self.dec_byte_offset:
                buf.append(tid - self.dec_byte_offset)
            elif 4 <= tid < self.dec_byte_offset:
                flush()
                out.append(self.id_to_token[tid])
        flush()
        return "".join(out)

    def _supports_batched_nar(self) -> bool:
        return bool(self.is_nar and self.single is not None and self.meta.get("batched_nar"))

    def _generate_ids_batch(
        self,
        texts: Sequence[str],
        lang: str,
        fmt: str,
        overrides: Sequence[OverrideRule] | None = None,
        max_len: int | None = None,
    ) -> list[list[int]]:
        if not texts:
            return []
        if max_len is not None and not 1 <= max_len <= 512:
            raise ValueError("max_len must be in [1, 512]")
        srcs = [self._encode_input(text, lang, fmt, overrides=overrides) for text in texts]
        max_src_len = max(src.shape[1] for src in srcs)
        batch = np.zeros((len(srcs), max_src_len, 4), dtype=np.int64)
        for row, src in enumerate(srcs):
            batch[row, : src.shape[1]] = src[0]
        raw_batch = self.single.run(["ctc_ids"], {"src_bytes": batch})[0]
        upsample = int((self.meta.get("nar_config") or {}).get("upsample", 6))
        results: list[list[int]] = []
        for row, src in enumerate(srcs):
            raw_ids = raw_batch[row, : (src.shape[1] - 3) * upsample].tolist()
            result = [self.dec_bos]
            prev = -1
            for token in raw_ids:
                if token != prev:
                    if token != self.dec_pad:
                        result.append(token)
                    prev = token
            result.append(self.dec_eos)
            results.append(result)
        return results

    def generate_ids(
        self,
        text: str,
        lang: str,
        fmt: str,
        overrides: Sequence[OverrideRule] | None = None,
        max_len: int | None = None,
        repeat_guard: bool = True,
    ) -> list[int]:
        src = self._encode_input(text, lang, fmt, overrides=overrides)
        aligned = (self.meta.get("aligned_lang") == self.langs[lang]
                   and self.formats[fmt] in self.meta.get("aligned_formats", ())
                   and (self.meta.get("aligned_overrides") or not np.any(src[:, :, 0] == self.ovr_start)))
        # Never cut a legitimate repeated pronunciation provided by a user.
        if aligned or ("inline_copy_id" in self.meta and np.any(src[:, :, 0] == self.ovr_start)):
            repeat_guard = False
        src_len = src.shape[1]
        cap = min(384, src_len * 10 + 32) if max_len is None else max_len
        if cap < 1 or cap > 512:
            raise ValueError("max_len must be in [1, 512]")
        if self.single is not None:
            if self.is_nar:
                raw_ids = self.single.run(["ctc_ids"], {"src_bytes": src})[0][0].tolist()
                result = [self.dec_bos]
                prev = -1
                for token in raw_ids:
                    if token != prev:
                        if token != self.dec_pad:
                            result.append(token)
                        prev = token
                result.append(self.dec_eos)
                return result
            tokens = self.single.run(["generated_ids"], {
                "src_bytes": src, "max_steps": np.asarray(cap, dtype=np.int64),
                "eos_id": np.asarray(self.dec_eos, dtype=np.int64),
            })[0]
            result = [self.dec_bos]
            for token in tokens.tolist():
                result.append(token)
                if token == self.dec_eos:
                    break
                if repeat_guard and len(result) >= 16:
                    tail = result[-16:]
                    if tail[:8] == tail[8:] or len(set(tail[-8:])) == 1:
                        result.append(self.dec_eos)
                        break
            return result

        enc_outs = self.enc_sess.run(None, {"src_bytes": src})
        if aligned:
            ids = self.pinyin_sess.run(["pinyin_ids"], {
                "src_bytes":src, "encoded_memory":enc_outs[-1], "max_steps":np.asarray(cap, np.int64),
            })[0]
            return [self.dec_bos] + ids.tolist()
        src_pad_mask = enc_outs[0]
        cross_kvs = enc_outs[1:]

        past_self = [
            np.zeros((1, self.n_heads, 0, self.head_dim), dtype=np.float32)
            for _ in range(2 * self.n_dec)
        ]

        dec_feed: dict[str, np.ndarray] = {"src_pad_mask": src_pad_mask}
        for i in range(self.n_dec):
            dec_feed[f"cross_k_{i}"] = cross_kvs[2 * i]
            dec_feed[f"cross_v_{i}"] = cross_kvs[2 * i + 1]

        cur_id = np.asarray([[self.dec_bos]], dtype=np.int64)
        generated = [self.dec_bos]

        for step in range(cap):
            dec_feed["tgt_id"] = cur_id
            dec_feed["step"] = np.asarray([step], dtype=np.int64)
            for i in range(self.n_dec):
                dec_feed[f"past_self_k_{i}"] = past_self[2 * i]
                dec_feed[f"past_self_v_{i}"] = past_self[2 * i + 1]

            dec_outs = self.dec_sess.run(None, dec_feed)
            logits = dec_outs[0]
            past_self = dec_outs[1:]

            nxt = int(np.argmax(logits[0]))
            generated.append(nxt)
            if nxt == self.dec_eos:
                break
            if repeat_guard and len(generated) >= 16:
                tail = generated[-16:]
                if tail[:8] == tail[8:] or len(set(tail[-8:])) == 1:
                    generated.append(self.dec_eos)
                    break
            cur_id = np.asarray([[nxt]], dtype=np.int64)

        marker = self.meta.get("inline_copy_id")
        if marker is not None and marker in generated:
            payloads = []
            active = False
            for slot in src[0].tolist():
                if slot[0] == self.ovr_sep:
                    active = True
                    payloads.append([])
                elif slot[0] == self.ovr_end:
                    active = False
                elif active:
                    payloads[-1].extend(
                        x - self.enc_byte_offset + self.dec_byte_offset for x in slot if x >= self.enc_byte_offset
                    )
            pending = iter(payloads)
            generated = [x for tok in generated for x in (next(pending, ()) if tok == marker else (tok,))]
        return generated

    def _build_chunk_units(
        self, text: str, overrides: Sequence[OverrideRule] | None = None
    ) -> list[tuple[str, int, bool]]:
        """Return (surface_piece, slot_cost, is_override) atomic units for chunking."""
        if not overrides:
            return [(ch, 1, False) for ch in text]
        rules = sorted(
            [
                OverrideRule(self._norm(r.surface), self._norm(r.reading))
                for r in overrides
                if r.surface
            ],
            key=lambda r: len(r.surface),
            reverse=True,
        )
        units: list[tuple[str, int, bool]] = []
        i, n = 0, len(text)
        while i < n:
            hit = next((r for r in rules if text.startswith(r.surface, i)), None)
            if hit is not None:
                cost = len(hit.surface) + len(hit.reading) + 3
                units.append((hit.surface, cost, True))
                i += len(hit.surface)
            else:
                units.append((text[i], 1, False))
                i += 1
        return units

    def _plan_chunks_from_units(
        self, text: str, units: Sequence[tuple[str, int, bool]]
    ) -> tuple[list[str], list[str]]:
        """Split normalized text into encoder-sized chunks and boundary separators.

        Override spans are atomic, and boundaries prefer newlines, sentence
        terminators, clause punctuation, whitespace, then hard character cuts.
        """
        budget = self.enc_max_len - 4  # <bos>, <lang>, <fmt>, <eos>
        if budget < 1:
            raise ValueError(f"Encoder max_len {self.enc_max_len} is too small to encode text.")
        n = len(units)
        cost_prefix = [0] * (n + 1)
        offsets = [0] * (n + 1)
        for i, (piece, cost, _) in enumerate(units):
            cost_prefix[i + 1] = cost_prefix[i] + cost
            offsets[i + 1] = offsets[i] + len(piece)
        if cost_prefix[n] <= budget:
            return [text], [""]

        sentence_end = set("。！？.!?")
        clause_end = set("、，,;；:")
        trail_quotes = set("\"'”’」』）)]】》〉〕")

        def choose_boundary(start: int, max_end: int) -> int:
            for k in range(max_end, start, -1):
                end = offsets[k]
                if end > offsets[start] and text[end - 1] == "\n":
                    return k
            for k in range(max_end, start, -1):
                j = offsets[k] - 1
                while j >= offsets[start] and (
                    text[j].isspace() or text[j] in trail_quotes
                ):
                    j -= 1
                if j >= offsets[start] and text[j] in sentence_end:
                    return k
            for k in range(max_end, start, -1):
                j = offsets[k] - 1
                while j >= offsets[start] and text[j].isspace():
                    j -= 1
                if j >= offsets[start] and text[j] in clause_end:
                    return k
            for k in range(max_end, start, -1):
                end = offsets[k]
                if (end > offsets[start] and text[end - 1].isspace()) or (
                    end < len(text) and text[end].isspace()
                ):
                    return k
            return max_end

        chunks: list[str] = []
        separators: list[str] = []
        start = 0
        while start < n:
            max_end = start
            while (
                max_end < n
                and cost_prefix[max_end + 1] - cost_prefix[start] <= budget
            ):
                max_end += 1
            if max_end == start:
                piece, cost, is_override = units[start]
                if is_override:
                    raise ValueError(
                        f"Override span {piece!r} requires {cost} encoder slots, "
                        f"exceeding the per-chunk budget of {budget}. "
                        "Use a shorter override reading."
                    )
                raise ValueError(f"Encoder max_len {self.enc_max_len} is too small to encode text.")
            k = n if max_end == n else choose_boundary(start, max_end)
            chunk_end = k
            sep_parts: list[str] = []
            while (
                chunk_end > start
                and not units[chunk_end - 1][2]
                and units[chunk_end - 1][0].isspace()
            ):
                sep_parts.append(units[chunk_end - 1][0])
                chunk_end -= 1
            sep_parts.reverse()
            next_start = k
            while (
                next_start < n
                and not units[next_start][2]
                and units[next_start][0].isspace()
            ):
                sep_parts.append(units[next_start][0])
                next_start += 1
            if chunk_end == start:
                # The candidate chunk is whitespace-only; keep it intact.
                chunk_end = k
                sep_parts = []
                next_start = k
            chunk_text = "".join(unit[0] for unit in units[start:chunk_end])
            sep = "".join(sep_parts)
            chunks.append(chunk_text)
            separators.append(sep)
            start = next_start
        return chunks, separators

    def _plan_chunks(
        self, text: str, overrides: Sequence[OverrideRule] | None = None
    ) -> tuple[list[str], list[str]]:
        text = self._norm(text)
        return self._plan_chunks_from_units(
            text, self._build_chunk_units(text, overrides)
        )

    @staticmethod
    def _join_chunk_outputs(outputs: Sequence[str], separators: Sequence[str]) -> str:
        if not outputs:
            return ""
        result = outputs[0]
        for sep, nxt in zip(separators, outputs[1:]):
            if not sep:
                result += nxt
                continue
            if "\n" in sep or "\r" in sep:
                glue = sep
                if result.endswith(("\n", "\r")):
                    glue = glue.replace("\r", "").replace("\n", "")
                if nxt.startswith(("\n", "\r")):
                    glue = glue.replace("\r", "").replace("\n", "")
                result += glue + nxt
            else:
                glue = sep
                prev_ws = bool(result) and result[-1].isspace()
                next_ws = bool(nxt) and nxt[0].isspace()
                if prev_ws:
                    glue = glue.lstrip()
                if next_ws:
                    glue = glue.rstrip()
                if prev_ws and next_ws and not glue:
                    nxt = nxt.lstrip()
                result += glue + nxt
        if len(separators) >= len(outputs):
            result += separators[len(outputs) - 1]
        return result

    def _validate_lang_fmt(self, lang: str, fmt: str) -> None:
        if hasattr(self, "langs") and lang not in self.langs:
            raise ValueError(
                f"Unsupported language {lang!r}. Supported: {sorted(self.langs)}"
            )
        if hasattr(self, "formats") and fmt not in self.formats:
            raise ValueError(
                f"Unsupported format {fmt!r}. Supported: {sorted(self.formats)}"
            )

    def _postprocess(self, text: str, fmt: str, repair: bool) -> str:
        if repair:
            text = "\n".join(
                repair_arpabet(line) if line.strip() else ""
                for line in text.split("\n")
            )
        elif fmt == "kana_accent" and self.is_nar:
            text = "\n".join(
                _clean_kana_accent(line) if line.strip() else ""
                for line in text.split("\n")
            )
        return text

    def _predict_chunks(
        self,
        chunks: Sequence[str],
        separators: Sequence[str],
        lang: str,
        fmt: str,
        overrides: Sequence[OverrideRule] | None,
        max_len: int | None,
        exact: bool = True,
    ) -> str:
        if not exact and len(chunks) > 1 and self._supports_batched_nar():
            outputs = [""] * len(chunks)
            active = [i for i, chunk in enumerate(chunks) if chunk]
            if active:
                ids_list = self._generate_ids_batch(
                    [chunks[i] for i in active],
                    lang,
                    fmt,
                    overrides=overrides,
                    max_len=max_len,
                )
                for i, ids in zip(active, ids_list):
                    outputs[i] = self._decode_ids(ids)
        else:
            outputs = [
                self._decode_ids(
                    self.generate_ids(chunk, lang, fmt, overrides=overrides, max_len=max_len)
                )
                if chunk
                else ""
                for chunk in chunks
            ]
        return self._join_chunk_outputs(outputs, separators)

    def _plan_single_line(
        self,
        line: str,
        lang: str,
        fmt: str,
        overrides: Sequence[OverrideRule] | None,
        normalize: bool,
    ) -> list[tuple[str, list[str], list[str], Sequence[OverrideRule] | None]]:
        if not line or not line.strip():
            return []
        line = _sanitize_input(line, lang)
        if not line.strip():
            return []
        budget = self.enc_max_len - 4  # <bos>, <lang>, <fmt>, <eos>
        if not self.is_nar and not overrides and (lang, fmt) == ("ko", "ipa"):
            segments = []
            for sep, part in text_segments(line, lang, fmt):
                if len(self._norm(part)) <= budget:
                    chunks, separators = [part], [""]
                else:
                    chunks, separators = self._plan_chunks(part, None)
                segments.append((sep, chunks, separators, None))
            return segments
        normalized = self._norm(line)
        if not overrides:
            if len(normalized) <= budget:
                chunks, separators = [line], [""]
            else:
                chunks, separators = self._plan_chunks_from_units(
                    normalized, self._build_chunk_units(normalized, None)
                )
            return [("", chunks, separators, None)]
        units = self._build_chunk_units(normalized, overrides)
        if sum(cost for _, cost, _ in units) <= budget:
            chunks, separators = [line], [""]
        else:
            chunks, separators = self._plan_chunks_from_units(normalized, units)
        return [("", chunks, separators, overrides)]

    def _plan_prediction(
        self,
        text: str,
        lang: str,
        fmt: str,
        overrides: Sequence[OverrideRule] | None = None,
        normalize: bool = True,
    ) -> tuple[list[tuple[str, list[str], list[str], Sequence[OverrideRule] | None]], bool]:
        self._validate_lang_fmt(lang, fmt)
        if not text or not text.strip():
            return [], False
        repair = (not overrides) and fmt == "arpabet" and self.is_nar
        if "\n" not in text and "\r" not in text:
            return self._plan_single_line(text, lang, fmt, overrides, normalize), repair

        # Split on line breaks so raw \r/\n bytes never enter the neural model.
        pieces = re.split(r"(\r\n|\r|\n)", text)
        all_segments: list[tuple[str, list[str], list[str], Sequence[OverrideRule] | None]] = []
        pending_nl = ""
        for idx, piece in enumerate(pieces):
            if idx % 2 == 1:
                if all_segments:
                    pending_nl += "\n"
                continue
            line_segs = self._plan_single_line(piece, lang, fmt, overrides, normalize)
            if not line_segs:
                continue
            if pending_nl:
                first_sep, c, s, o = line_segs[0]
                line_segs[0] = (pending_nl + first_sep, c, s, o)
                pending_nl = ""
            all_segments.extend(line_segs)
        return all_segments, repair

    def predict(
        self,
        text: str,
        lang: str,
        fmt: str,
        overrides: Sequence[OverrideRule] | None = None,
        max_len: int | None = None,
        normalize: bool = True,
    ) -> str:
        segments, repair = self._plan_prediction(
            text, lang, fmt, overrides=overrides, normalize=normalize
        )
        if not segments:
            return ""
        parts: list[str] = []
        for sep, chunks, separators, seg_overrides in segments:
            parts.append(
                sep + self._predict_chunks(
                    chunks, separators, lang, fmt, seg_overrides, max_len, exact=True
                )
            )
        result = "".join(parts)
        return self._postprocess(result, fmt, repair)

    def predict_stream(
        self,
        text: str,
        lang: str,
        fmt: str,
        overrides: Sequence[OverrideRule] | None = None,
        max_len: int | None = None,
        normalize: bool = True,
    ) -> Iterator[str]:
        self._validate_lang_fmt(lang, fmt)
        if not text or not text.strip():
            return
        space_fmt = fmt in ("arpabet", "ipa", "pinyin", "pinyin_pron", "romaji")
        emitted = False
        pending_nl = 0
        for raw_seg in self._split_stream_segments(text):
            nl_count = raw_seg.replace("\r\n", "\n").replace("\r", "\n").count("\n")
            body = raw_seg.strip()
            if not body:
                if nl_count and emitted:
                    pending_nl += nl_count
                continue
            out = self.predict(
                body,
                lang,
                fmt,
                overrides=overrides,
                max_len=max_len,
                normalize=normalize,
            )
            if not out:
                continue
            prefix = ""
            if emitted:
                if pending_nl:
                    prefix = "\n" * pending_nl
                elif fmt == "kana_accent":
                    prefix = " / "
                elif space_fmt:
                    prefix = " "
            yield prefix + out
            emitted = True
            pending_nl = nl_count

    @staticmethod
    def _split_stream_segments(text: str) -> Iterator[str]:
        closing = set("\"'”’」』）)]】》〉〕")
        sentence_end = set("。！？!?")
        start = 0
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            is_period = (
                ch == "."
                and (
                    i + 1 == n
                    or text[i + 1].isspace()
                    or text[i + 1] in closing
                    or text[i + 1] in ".!?"
                )
                and not _ABBREV_END_RE.search(text[start : i + 1])
            )
            if ch in sentence_end or is_period:
                i += 1
                while i < n and (text[i] in sentence_end or text[i] == "."):
                    i += 1
                while i < n and text[i] in closing:
                    i += 1
                while i < n and text[i].isspace() and text[i] not in "\r\n":
                    i += 1
                yield text[start:i]
                start = i
            elif ch in "\r\n":
                while i < n and text[i] in "\r\n":
                    i += 1
                yield text[start:i]
                start = i
            else:
                i += 1
        if start < n:
            yield text[start:]

    def predict_batch(
        self,
        texts: Sequence[str],
        lang: str,
        fmt: str,
        overrides: Sequence[OverrideRule] | None = None,
        max_len: int | None = None,
        normalize: bool = True,
        batch_size: int = 16,
        exact: bool = True,
    ) -> list[str]:
        self._validate_lang_fmt(lang, fmt)
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        results = [""] * len(texts)
        decoded_by_text = []
        repairs: list[bool] = []
        pending: list[tuple[int, int, int, str, Sequence[OverrideRule] | None]] = []
        for i, text in enumerate(texts):
            segments, repair = self._plan_prediction(
                text, lang, fmt, overrides=overrides, normalize=normalize
            )
            decoded_segments = []
            for s_idx, (sep, chunks, separators, seg_overrides) in enumerate(segments):
                decoded = [""] * len(chunks)
                for c_idx, chunk in enumerate(chunks):
                    if chunk:
                        pending.append((i, s_idx, c_idx, chunk, seg_overrides))
                decoded_segments.append((sep, separators, decoded))
            decoded_by_text.append(decoded_segments)
            repairs.append(repair)
        if pending:
            if not exact and self._supports_batched_nar():
                for start in range(0, len(pending), batch_size):
                    batch = pending[start : start + batch_size]
                    ids_list = self._generate_ids_batch(
                        [item[3] for item in batch],
                        lang,
                        fmt,
                        overrides=batch[0][4],
                        max_len=max_len,
                    )
                    for (i, s_idx, c_idx, _, _), ids in zip(batch, ids_list):
                        decoded_by_text[i][s_idx][2][c_idx] = self._decode_ids(ids)
            else:
                for i, s_idx, c_idx, chunk, seg_overrides in pending:
                    decoded_by_text[i][s_idx][2][c_idx] = self._decode_ids(
                        self.generate_ids(
                            chunk, lang, fmt, overrides=seg_overrides, max_len=max_len
                        )
                    )
        for i, decoded_segments in enumerate(decoded_by_text):
            parts = []
            for sep, separators, decoded in decoded_segments:
                parts.append(sep + self._join_chunk_outputs(decoded, separators))
            result = "".join(parts)
            results[i] = self._postprocess(result, fmt, repairs[i])
        return results
