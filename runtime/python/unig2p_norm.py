"""Lightweight, zero-dependency, dictionary-free text normalization for UniG2P.

The normalizer is intentionally conservative: inputs without digits or symbols
that need expansion take a single-regex fast path and are returned unchanged.
Override rule spans are always split out first and copied verbatim so that a
user-provided surface/reading pair is never altered by normalization.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from unig2p_ort import OverrideRule

__all__ = ["normalize_for_g2p"]


# Fast-path triggers: ASCII/full-width digits and symbols that any language
# normalizer may expand, plus the scheme delimiter used by URLs.
_FAST_TRIGGER_RE = re.compile(r"[0-9０-９%％$€£¥￥＄@]|://")
_ZH_ASCII_PUNCT_RE = re.compile(r"[,\.!\?;:]")
_FULLWIDTH_TRANS = str.maketrans("０１２３４５６７８９％＄", "0123456789%$")
_ZH_PUNCT_TRANS = str.maketrans({
    ",": "，",
    ".": "。",
    "!": "！",
    "?": "？",
    ":": "：",
    ";": "；",
})

_ZH_NUM_PATTERN = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_ZH_NUM_RE = re.compile(_ZH_NUM_PATTERN)
_ZH_PCT_RE = re.compile(rf"({_ZH_NUM_PATTERN})\s*[%％]")
_ZH_DOLLAR_RE = re.compile(rf"\$\s*({_ZH_NUM_PATTERN})")
_ZH_YEN_RE = re.compile(rf"[¥￥]\s*({_ZH_NUM_PATTERN})")
_ZH_EURO_RE = re.compile(rf"€\s*({_ZH_NUM_PATTERN})")
_ZH_POUND_RE = re.compile(rf"£\s*({_ZH_NUM_PATTERN})")
_ZH_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_ZH_YEAR_RE = re.compile(r"(?<!\d)(\d{4})年")
_ZH_LATIN_RE = re.compile(r"[A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*")

_ZH_DIGITS = "零一二三四五六七八九"

_JA_DIGITS = ("ぜろ", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう")
_JA_PHONE_RE = re.compile(r"(?<![\d-])(0\d{1,3}-\d{2,4}-\d{3,4})(?![\d-])")
_JA_POSTAL_RE = re.compile(r"〒?\s*(?<![\d-])(\d{3})-(\d{4})(?![\d-])")
_JA_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]+")
_JA_URL_RE = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%|]+")
_JA_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[%％](引き|引)?")
_JA_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_JA_UNIT_RE = re.compile(
    r"(?<![\d.,])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)[ \t]*"
    r"(ml|km|cm|mm|kg|GB|MB|KB|TB|kHz|MHz|GHz|Hz|mg|ms)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_JA_UNIT_MAP = {
    "ml": "ミリリットル",
    "km": "キロメートル",
    "cm": "センチメートル",
    "mm": "ミリメートル",
    "kg": "キログラム",
    "mg": "ミリグラム",
    "gb": "ギガバイト",
    "mb": "メガバイト",
    "kb": "キロバイト",
    "tb": "テラバイト",
    "hz": "ヘルツ",
    "khz": "キロヘルツ",
    "mhz": "メガヘルツ",
    "ghz": "ギガヘルツ",
    "ms": "ミリセカンド",
}

_EN_NUM_PATTERN = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_EN_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]+")
_EN_URL_RE = re.compile(r"https?://[^\s]+")
_EN_DOLLAR_RE = re.compile(rf"\$\s*({_EN_NUM_PATTERN})")
_EN_POUND_RE = re.compile(rf"£\s*({_EN_NUM_PATTERN})")
_EN_EURO_RE = re.compile(rf"€\s*({_EN_NUM_PATTERN})")
_EN_YEN_RE = re.compile(rf"[¥￥]\s*({_EN_NUM_PATTERN})")
_EN_PCT_RE = re.compile(rf"({_EN_NUM_PATTERN})\s*[%％]")
_EN_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_EN_DECIMAL_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)+)(?!\d)(?!\.\d)")


def normalize_for_g2p(
    text: str,
    lang: str,
    fmt: str,
    overrides: Sequence[OverrideRule] | None = None,
) -> str:
    """Normalize real-world text for UniG2P while preserving overrides verbatim.

    The function is intentionally dictionary-free. Standard benchmark text with
    no digits, currency/percent/email symbols, or (for Chinese pinyin) ASCII
    punctuation is returned as-is without any rewriting.
    """
    if not text:
        return text
    if not _should_process(text, lang, fmt):
        return text
    if not overrides:
        return _normalize_segment(text, lang, fmt)

    rules = sorted(
        [r for r in overrides if getattr(r, "surface", "")],
        key=lambda r: len(r.surface),
        reverse=True,
    )
    if not rules:
        return _normalize_segment(text, lang, fmt)

    parts: list[str] = []
    buf_start = 0
    i, n = 0, len(text)
    while i < n:
        hit = next((r for r in rules if text.startswith(r.surface, i)), None)
        if hit is not None:
            if i > buf_start:
                parts.append(_normalize_segment(text[buf_start:i], lang, fmt))
            parts.append(hit.surface)
            i += len(hit.surface)
            buf_start = i
        else:
            i += 1
    if buf_start < n:
        parts.append(_normalize_segment(text[buf_start:], lang, fmt))
    return "".join(parts)


def _should_process(text: str, lang: str, fmt: str) -> bool:
    if _FAST_TRIGGER_RE.search(text):
        return True
    return (
        lang == "zh"
        and fmt in ("pinyin", "pinyin_pron")
        and bool(_ZH_ASCII_PUNCT_RE.search(text))
    )


def _normalize_segment(seg: str, lang: str, fmt: str) -> str:
    if not seg:
        return seg
    if lang == "zh" and fmt in ("pinyin", "pinyin_pron"):
        return _normalize_zh(seg)
    if lang == "ja" and fmt in ("kana", "kana_pron", "kana_accent"):
        return _normalize_ja(seg)
    if lang == "en":
        return _normalize_en(seg)
    return seg


# ---------------------------------------------------------------------------
# Chinese
# ---------------------------------------------------------------------------

def _int_to_zh(n: int) -> str:
    if n < 0:
        return "负" + _int_to_zh(-n)
    if n == 0:
        return _ZH_DIGITS[0]
    if n >= 100_000_000:
        high, rest = divmod(n, 100_000_000)
        out = _int_to_zh(high) + "亿"
        if rest:
            if rest < 10_000_000:
                out += _ZH_DIGITS[0]
            out += _int_to_zh(rest)
        return out
    if n >= 10_000:
        high, rest = divmod(n, 10_000)
        out = _int_to_zh(high) + "万"
        if rest:
            if rest < 1_000:
                out += _ZH_DIGITS[0]
            out += _int_to_zh(rest)
        return out
    out = ""
    zero_pending = False
    for unit, name in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        if unit == 1:
            if n:
                if zero_pending and out:
                    out += _ZH_DIGITS[0]
                out += _ZH_DIGITS[n]
            break
        digit, n = divmod(n, unit)
        if digit:
            if zero_pending and out:
                out += _ZH_DIGITS[0]
            if not (unit == 10 and digit == 1 and not out):
                out += _ZH_DIGITS[digit]
            out += name
            zero_pending = False
        elif out:
            zero_pending = True
    return out


def _zh_number(token: str) -> str:
    token = token.replace(",", "")
    if "." in token:
        integer, frac = token.split(".", 1)
        frac_zh = "".join(_ZH_DIGITS[int(ch)] for ch in frac)
        return _int_to_zh(int(integer)) + "点" + frac_zh
    return _int_to_zh(int(token))


def _zh_time_repl(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    minute_raw = match.group(2)
    minute = int(minute_raw)
    out = _int_to_zh(hour) + "点"
    if minute == 0:
        return out
    if minute_raw.startswith("0"):
        out += _ZH_DIGITS[0] + _ZH_DIGITS[minute]
    else:
        out += _int_to_zh(minute)
    return out + "分"


def _normalize_zh_plain(seg: str) -> str:
    def pct(m: re.Match[str]) -> str:
        return "百分之" + _zh_number(m.group(1))

    def cur(unit: str):
        def repl(m: re.Match[str]) -> str:
            return _zh_number(m.group(1)) + unit
        return repl

    seg = _ZH_PCT_RE.sub(pct, seg)
    seg = _ZH_DOLLAR_RE.sub(cur("美元"), seg)
    seg = _ZH_YEN_RE.sub(cur("元"), seg)
    seg = _ZH_EURO_RE.sub(cur("欧元"), seg)
    seg = _ZH_POUND_RE.sub(cur("英镑"), seg)

    seg = _ZH_TIME_RE.sub(_zh_time_repl, seg)
    seg = _ZH_YEAR_RE.sub(
        lambda m: "".join(_ZH_DIGITS[int(ch)] for ch in m.group(1)) + "年",
        seg,
    )
    seg = _ZH_NUM_RE.sub(lambda m: _zh_number(m.group(0)), seg)
    seg = seg.translate(_ZH_PUNCT_TRANS)
    return re.sub(r"[ \t]*([，。！？：；])[ \t]*", r"\1", seg)


def _normalize_zh(seg: str) -> str:
    seg = seg.translate(_FULLWIDTH_TRANS)
    # Keep mixed Latin / alphanumeric tokens (AI, iPhone, OpenAI, 5G, MP3...)
    # untouched while normalizing the Chinese/numbers around them.
    out: list[str] = []
    last = 0
    for match in _ZH_LATIN_RE.finditer(seg):
        if match.start() > last:
            out.append(_normalize_zh_plain(seg[last:match.start()]))
        out.append(match.group(0))
        last = match.end()
    if last < len(seg):
        out.append(_normalize_zh_plain(seg[last:]))
    return "".join(out)


# ---------------------------------------------------------------------------
# Japanese
# ---------------------------------------------------------------------------

def _ja_int_to_kana(n: int) -> str:
    if n == 0:
        return _JA_DIGITS[0]
    if n >= 100_000_000:
        high, rest = divmod(n, 100_000_000)
        return _ja_int_to_kana(high) + "おく" + (_ja_int_to_kana(rest) if rest else "")
    if n >= 10_000:
        high, rest = divmod(n, 10_000)
        return _ja_int_to_kana(high) + "まん" + (_ja_int_to_kana(rest) if rest else "")
    out = ""
    digit, n = divmod(n, 1000)
    if digit:
        out += (
            "", "せん", "にせん", "さんぜん", "よんせん", "ごせん",
            "ろくせん", "ななせん", "はっせん", "きゅうせん",
        )[digit]
    digit, n = divmod(n, 100)
    if digit:
        out += (
            "", "ひゃく", "にひゃく", "さんびゃく", "よんひゃく", "ごひゃく",
            "ろっぴゃく", "ななひゃく", "はっぴゃく", "きゅうひゃく",
        )[digit]
    digit, n = divmod(n, 10)
    if digit:
        out += "じゅう" if digit == 1 else _JA_DIGITS[digit] + "じゅう"
    if n:
        out += _JA_DIGITS[n]
    return out


def _ja_number_to_kana(token: str) -> str:
    token = token.replace(",", "")
    if "." in token:
        integer, frac = token.split(".", 1)
        return _ja_int_to_kana(int(integer)) + "てん" + "".join(
            _JA_DIGITS[int(ch)] for ch in frac
        )
    return _ja_int_to_kana(int(token))


def _ja_digit_reading(digits: str, zero: str = "ぜろ") -> str:
    return "".join(zero if ch == "0" else _JA_DIGITS[int(ch)] for ch in digits)


def _ja_spell_symbols(text: str) -> str:
    for src, dst in (
        (".", "ドット"),
        ("_", "アンダーバー"),
        ("-", "ハイフン"),
        ("+", "プラス"),
        ("%", "パーセント"),
        ("@", "アット"),
    ):
        text = text.replace(src, dst)
    return text


def _ja_email_repl(match: re.Match[str]) -> str:
    email = match.group(0)
    local, _, domain = email.partition("@")
    return _ja_spell_symbols(local) + "アット" + _ja_spell_symbols(domain)


def _ja_url_repl(match: re.Match[str]) -> str:
    url = match.group(0)
    if url.startswith("https://"):
        prefix, rest = "エイチティーティーピーエス", url[len("https://"):]
    elif url.startswith("http://"):
        prefix, rest = "エイチティーティーピー", url[len("http://"):]
    else:
        prefix, rest = "", url
    for src, dst in (
        (".", "ドット"),
        ("/", "スラッシュ"),
        (":", "コロン"),
        ("?", "クエスチョン"),
        ("=", "イコール"),
        ("&", "アンド"),
        ("_", "アンダーバー"),
        ("-", "ハイフン"),
        ("%", "パーセント"),
        ("#", "シャープ"),
        ("~", "チルダ"),
        ("@", "アット"),
        ("$", "ドル"),
        ("+", "プラス"),
        ("*", "アスタリスク"),
        ("!", "エクスクラメーション"),
        (",", "カンマ"),
        (";", "セミコロン"),
    ):
        rest = rest.replace(src, dst)
    return prefix + (" " + rest if rest else "")


def _ja_phone_repl(match: re.Match[str]) -> str:
    groups = match.group(1).split("-")
    return " の ".join(_ja_digit_reading(g) for g in groups)


def _ja_postal_repl(match: re.Match[str]) -> str:
    first, second = match.group(1), match.group(2)
    return f"{_ja_digit_reading(first, 'まる')} の {_ja_digit_reading(second, 'まる')}"


def _ja_pct_repl(match: re.Match[str]) -> str:
    number = _ja_number_to_kana(match.group(1))
    out = number + " パーセント"
    if match.group(2):
        out += "びき"
    return out


def _normalize_ja(seg: str) -> str:
    seg = seg.translate(_FULLWIDTH_TRANS)

    protected: list[str] = []

    def protect(value: str) -> str:
        token = f"\x00{len(protected)}\x00"
        protected.append(value)
        return token

    seg = _JA_EMAIL_RE.sub(lambda m: protect(_ja_email_repl(m)), seg)
    seg = _JA_URL_RE.sub(lambda m: protect(_ja_url_repl(m)), seg)
    seg = _JA_PHONE_RE.sub(_ja_phone_repl, seg)
    seg = _JA_POSTAL_RE.sub(_ja_postal_repl, seg)
    seg = _JA_PCT_RE.sub(_ja_pct_repl, seg)

    def unit_repl(match: re.Match[str]) -> str:
        number = match.group(1).replace(".", "てん")
        unit = _JA_UNIT_MAP[match.group(2).lower()]
        # Keep a phrase boundary before an expanded numeric unit so adjacent
        # Japanese text does not fuse the preceding numeral with the unit.
        prefix = (
            " "
            if match.start() > 0 and not seg[match.start() - 1].isspace()
            else ""
        )
        return prefix + number + unit

    seg = _JA_UNIT_RE.sub(unit_repl, seg)
    seg = _JA_DECIMAL_DOT_RE.sub("てん", seg)

    for idx, value in enumerate(protected):
        seg = seg.replace(f"\x00{idx}\x00", value)
    return seg


# ---------------------------------------------------------------------------
# English
# ---------------------------------------------------------------------------

def _en_currency_repl(match: re.Match[str], singular: str, plural: str) -> str:
    number = match.group(1)
    raw = number.replace(",", "")
    unit = singular if raw == "1" else plural
    return f"{raw} {unit}"


def _normalize_en(seg: str) -> str:
    seg = seg.translate(_FULLWIDTH_TRANS)

    protected: list[str] = []

    def protect(value: str) -> str:
        token = f"\x00{len(protected)}\x00"
        protected.append(value)
        return token

    def email_repl(m: re.Match[str]) -> str:
        local, _, domain = m.group(0).partition("@")
        local = local.replace(".", " dot ")
        domain = domain.replace(".", " dot ")
        return protect(local + " at " + domain)

    def url_repl(m: re.Match[str]) -> str:
        url = m.group(0)
        url = url.replace("https://", "https ").replace("http://", "http ")
        url = url.replace(".", " dot ").replace("/", " slash ")
        url = url.replace(":", " colon ").replace("?", " question mark ")
        url = url.replace("&", " and ").replace("=", " equals ")
        return protect(url)

    seg = _EN_EMAIL_RE.sub(email_repl, seg)
    seg = _EN_URL_RE.sub(url_repl, seg)

    seg = _EN_DOLLAR_RE.sub(
        lambda m: _en_currency_repl(m, "dollar", "dollars"), seg
    )
    seg = _EN_POUND_RE.sub(
        lambda m: _en_currency_repl(m, "pound", "pounds"), seg
    )
    seg = _EN_EURO_RE.sub(
        lambda m: _en_currency_repl(m, "euro", "euros"), seg
    )
    seg = _EN_YEN_RE.sub(
        lambda m: _en_currency_repl(m, "yen", "yen"), seg
    )
    seg = _EN_PCT_RE.sub(
        lambda m: m.group(1).replace(",", "") + " percent", seg
    )
    seg = _EN_TIME_RE.sub(lambda m: f"{m.group(1)} {m.group(2)}", seg)

    def decimal_repl(m: re.Match[str]) -> str:
        parts = m.group(1).split(".")
        out = parts[0]
        for part in parts[1:]:
            out += " point " + " ".join(part)
        return out

    seg = _EN_DECIMAL_RE.sub(decimal_repl, seg)

    for idx, value in enumerate(protected):
        seg = seg.replace(f"\x00{idx}\x00", value)
    return seg
