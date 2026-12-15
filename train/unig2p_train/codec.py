"""Deterministic spec.json-driven encoder/decoder for unig2p."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class OverrideRule:
    surface: str
    reading: str


class UniG2PCodec:
    """Asymmetric codec: fixed 4-byte UTF-8 char encoder + 512-token compact decoder."""

    def __init__(self, spec: dict) -> None:
        self.spec = spec
        self.norm_form: str = spec.get("normalization", "NFC")

        enc = spec["encoder"]
        self.enc_vocab_size: int = int(enc["vocab_size"])
        self.enc_byte_offset: int = int(enc["byte_offset"])
        self.bytes_per_char: int = int(enc["bytes_per_char"])
        self.enc_max_len: int = int(enc["max_len"])
        self.enc_special: dict[str, int] = dict(enc["special"])
        self.langs: dict[str, int] = dict(enc["langs"])
        self.formats: dict[str, int] = dict(enc["formats"])

        self.enc_pad_id = self.enc_special["<pad>"]
        self.enc_bos_id = self.enc_special["<bos>"]
        self.enc_eos_id = self.enc_special["<eos>"]
        self.ovr_start_id = self.enc_special["<ovr_start>"]
        self.ovr_sep_id = self.enc_special["<ovr_sep>"]
        self.ovr_end_id = self.enc_special["<ovr_end>"]

        dec = spec["decoder"]
        self.dec_vocab_size: int = int(dec["vocab_size"])
        self.dec_byte_offset: int = int(dec["byte_fallback_offset"])
        self.dec_max_len: int = int(dec["max_len"])
        self.dec_special: dict[str, int] = dict(dec["special"])
        self.id_to_token: list[str] = list(dec["id_to_token"])

        self.dec_pad_id = self.dec_special["<pad>"]
        self.dec_bos_id = self.dec_special["<bos>"]
        self.dec_eos_id = self.dec_special["<eos>"]

        # Direct single-character lookup table for IDs 4..(dec_byte_offset-1)
        self.char_to_dec_id: dict[str, int] = {
            tok: idx
            for idx, tok in enumerate(self.id_to_token[: self.dec_byte_offset])
            if idx >= 4
        }

    @classmethod
    def from_file(cls, path: str | Path) -> "UniG2PCodec":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data)

    def normalize(self, text: str) -> str:
        return unicodedata.normalize(self.norm_form, text)

    def _ctrl_slot(self, token_id: int) -> list[int]:
        return [token_id, 0, 0, 0]

    def _char_slot(self, ch: str) -> list[int]:
        raw = ch.encode("utf-8")
        if len(raw) > self.bytes_per_char:
            raise ValueError(f"UTF-8 char {ch!r} exceeds {self.bytes_per_char} bytes")
        slot = [self.enc_byte_offset + b for b in raw]
        while len(slot) < self.bytes_per_char:
            slot.append(self.enc_pad_id)
        return slot

    def _append_text_slots(self, out: list[list[int]], text: str) -> None:
        for ch in text:
            out.append(self._char_slot(ch))

    def split_with_overrides(
        self, text: str, overrides: Sequence[OverrideRule] | None
    ) -> list[tuple[str, str | None]]:
        """Split text into (segment_text, override_reading_or_None) using longest-match."""
        text = self.normalize(text)
        if not overrides:
            return [(text, None)] if text else []

        # Deduplicate while preserving order, then sort by descending surface length
        norm_rules: list[OverrideRule] = []
        seen: set[str] = set()
        for rule in overrides:
            surf = self.normalize(rule.surface)
            read = self.normalize(rule.reading)
            if not surf or surf in seen:
                continue
            seen.add(surf)
            norm_rules.append(OverrideRule(surface=surf, reading=read))
        norm_rules.sort(key=lambda r: len(r.surface), reverse=True)

        if not norm_rules:
            return [(text, None)] if text else []

        segments: list[tuple[str, str | None]] = []
        buf: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            matched: OverrideRule | None = None
            for rule in norm_rules:
                if text.startswith(rule.surface, i):
                    matched = rule
                    break
            if matched is not None:
                if buf:
                    segments.append(("".join(buf), None))
                    buf.clear()
                segments.append((matched.surface, matched.reading))
                i += len(matched.surface)
            else:
                buf.append(text[i])
                i += 1
        if buf:
            segments.append(("".join(buf), None))
        return segments

    def encode_input(
        self,
        text: str,
        lang: str,
        fmt: str,
        overrides: Sequence[OverrideRule] | None = None,
        max_len: int | None = None,
    ) -> list[list[int]]:
        if lang not in self.langs:
            raise KeyError(f"Unsupported lang: {lang!r}")
        if fmt not in self.formats:
            raise KeyError(f"Unsupported format: {fmt!r}")

        limit = self.enc_max_len if max_len is None else max_len
        slots: list[list[int]] = [
            self._ctrl_slot(self.enc_bos_id),
            self._ctrl_slot(self.langs[lang]),
            self._ctrl_slot(self.formats[fmt]),
        ]

        for seg_text, reading in self.split_with_overrides(text, overrides):
            if reading is None:
                self._append_text_slots(slots, seg_text)
            else:
                slots.append(self._ctrl_slot(self.ovr_start_id))
                self._append_text_slots(slots, seg_text)
                slots.append(self._ctrl_slot(self.ovr_sep_id))
                self._append_text_slots(slots, reading)
                slots.append(self._ctrl_slot(self.ovr_end_id))

        if len(slots) >= limit:
            slots = slots[: limit - 1]
        slots.append(self._ctrl_slot(self.enc_eos_id))
        return slots

    def encode_target(self, text: str, max_len: int | None = None) -> list[int]:
        text = self.normalize(text)
        limit = self.dec_max_len if max_len is None else max_len
        ids: list[int] = [self.dec_bos_id]
        for ch in text:
            tok_id = self.char_to_dec_id.get(ch)
            if tok_id is not None:
                ids.append(tok_id)
            else:
                for b in ch.encode("utf-8"):
                    ids.append(self.dec_byte_offset + b)
        if len(ids) >= limit:
            ids = ids[: limit - 1]
        ids.append(self.dec_eos_id)
        return ids

    def decode_target(self, ids: Iterable[int]) -> str:
        out: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tok_id in ids:
            tok_id = int(tok_id)
            if tok_id == self.dec_eos_id:
                break
            if tok_id in (self.dec_pad_id, self.dec_bos_id, self.dec_special["<unk>"]):
                continue
            if tok_id >= self.dec_byte_offset:
                b = tok_id - self.dec_byte_offset
                if 0 <= b <= 255:
                    byte_buf.append(b)
            elif 4 <= tok_id < self.dec_byte_offset:
                flush_bytes()
                out.append(self.id_to_token[tok_id])
        flush_bytes()
        return "".join(out)
