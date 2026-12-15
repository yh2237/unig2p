"""Zero-PyTorch ONNX Runtime inference engine for unig2p (depends only on onnxruntime + numpy)."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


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


class UniG2POnnx:
    @classmethod
    def from_file(cls, model_path: str | Path, intra_op_threads: int = 1):
        """Open a self-contained model. The codec and config live in ONNX metadata."""
        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        return cls(None, model_path, intra_op_threads=intra_op_threads)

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
                out.append(buf.decode("utf-8", errors="replace"))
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

    def predict(
        self,
        text: str,
        lang: str,
        fmt: str,
        overrides: Sequence[OverrideRule] | None = None,
        max_len: int | None = None,
    ) -> str:
        if not overrides and (lang, fmt) == ("ko", "ipa"):
            return "".join(
                sep + self._decode_ids(self.generate_ids(part, lang, fmt, max_len=max_len))
                for sep, part in text_segments(text, lang, fmt)
            )
        return self._decode_ids(self.generate_ids(text, lang, fmt, overrides=overrides, max_len=max_len))
