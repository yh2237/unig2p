"""Lightweight, zero-dependency, dictionary-free text normalization for UniG2P.

Inputs without digits, symbols, or titles that need expansion take a single-regex
fast path and are returned unchanged. Override rule spans are always split out
first and copied verbatim so user-provided surface/reading pairs are never altered.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from unig2p_ort import OverrideRule

__all__ = ["normalize_for_g2p"]


_FAST_TRIGGER_RE = re.compile(r"[0-9０-９%％$€£¥￥＄@°℃℉]|://|\b(?:Dr|Mr|Mrs|Ms|Prof)\.")
_ZH_ASCII_PUNCT_RE = re.compile(r"[,\.!\?;:]")
_FULLWIDTH_TRANS = str.maketrans("０１２３４５６７８９％＄＋－", "0123456789%$+-")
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
_ZH_MOBILE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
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
_JA_SLASH_DATE_RE = re.compile(r"(?<!\d)(\d{4})/(\d{1,2})/(\d{1,2})(?!\d)")
_JA_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_JA_SIGNED_NUM_RE = re.compile(r"(?<![\dA-Za-z])([+-])(\d+(?:\.\d+)?)")
_JA_TEMP_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:°C|℃)")
_JA_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]+")
_JA_URL_RE = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%|]+")
_JA_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[%％](引き|引)?")
_JA_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_JA_UNIT_RE = re.compile(
    r"(?<![\d.,])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)[ \t]*"
    r"(ml|km|cm|mm|kg|GB|MB|KB|TB|Gbps|Mbps|Kbps|kHz|MHz|GHz|Hz|mg|ms)(?![A-Za-z0-9])",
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
    "gbps": "ギガビーピーエス",
    "mbps": "メガビーピーエス",
    "kbps": "キロビーピーエス",
    "hz": "ヘルツ",
    "khz": "キロヘルツ",
    "mhz": "メガヘルツ",
    "ghz": "ギガヘルツ",
    "ms": "ミリセカンド",
}

_EN_NUM_PATTERN = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_EN_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]+")
_EN_URL_RE = re.compile(r"https?://[^\s]+")
_EN_TITLE_RE = re.compile(r"\b(Dr|Mr|Mrs|Ms|Prof)\.(?=\s+[A-Z])")
_EN_TITLE_MAP = {
    "Dr": "Doctor",
    "Mr": "Mister",
    "Mrs": "Missus",
    "Ms": "Miz",
    "Prof": "Professor",
}
_EN_PHONE_RE = re.compile(r"(?<![\d-])(\d{3})-(\d{3})-(\d{4})(?![\d-])")
_EN_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_EN_TEMP_RE = re.compile(r"(?<![\dA-Za-z])([+-]?\d+(?:\.\d+)?)\s*(?:°([CF])|(℃)|(℉))")
_EN_DOLLAR_RE = re.compile(rf"\$\s*({_EN_NUM_PATTERN})")
_EN_POUND_RE = re.compile(rf"£\s*({_EN_NUM_PATTERN})")
_EN_EURO_RE = re.compile(rf"€\s*({_EN_NUM_PATTERN})")
_EN_YEN_RE = re.compile(rf"[¥￥]\s*({_EN_NUM_PATTERN})")
_EN_PCT_RE = re.compile(rf"({_EN_NUM_PATTERN})\s*[%％]")
_EN_TIME_AMPM_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})\s*([ap])\.?\s*m\.?(?![A-Za-z])", re.IGNORECASE)
_EN_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_EN_ORDINAL_RE = re.compile(r"(?<!\d)(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_EN_UNIT_RE = re.compile(
    rf"(?<![\d.,])({_EN_NUM_PATTERN})[ \t]*(TB|GB|MB|KB|Gbps|Mbps|Kbps|km|cm|mm|kg|mg|ml|ms|GHz|MHz|kHz|Hz)\b"
)
_EN_UNIT_MAP = {
    "TB": ("terabyte", "terabytes"),
    "GB": ("gigabyte", "gigabytes"),
    "MB": ("megabyte", "megabytes"),
    "KB": ("kilobyte", "kilobytes"),
    "Gbps": ("gigabit per second", "gigabits per second"),
    "Mbps": ("megabit per second", "megabits per second"),
    "Kbps": ("kilobit per second", "kilobits per second"),
    "km": ("kilometer", "kilometers"),
    "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"),
    "kg": ("kilogram", "kilograms"),
    "mg": ("milligram", "milligrams"),
    "ml": ("milliliter", "milliliters"),
    "ms": ("millisecond", "milliseconds"),
    "GHz": ("gigahertz", "gigahertz"),
    "MHz": ("megahertz", "megahertz"),
    "kHz": ("kilohertz", "kilohertz"),
    "Hz": ("hertz", "hertz"),
}
_EN_SIGNED_NUM_RE = re.compile(r"(?<![\dA-Za-z])([+-])(\d+(?:\.\d+)?)")
_EN_DECIMAL_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)+)(?!\d)(?!\.\d)")
_EN_INT_RE = re.compile(r"(?<![\dA-Za-z])(?:\d{1,3}(?:,\d{3})+|\d+)(?![\dA-Za-z])")

_GENERIC_PHONE_RE = re.compile(r"(?<![\d-])(\d{2,4})-(\d{3,4})(?:-(\d{3,4}))?(?![\d-])")
_GENERIC_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_GENERIC_PCT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*[%％]")
_GENERIC_CUR_RE = re.compile(r"(R\$|\$|€|£|¥|￥)\s*(\d{1,3}(?:[.,]\d{3})+|\d+)(?:[.,](\d{1,2}))?")
_GENERIC_CUR_AFTER_RE = re.compile(r"(\d{1,3}(?:[.,]\d{3})+|\d+)(?:[.,](\d{1,2}))?\s*(€|\$|£|¥|￥)")
_GENERIC_NUM_RE = re.compile(
    r"(?<![\dA-Za-z])(?:\d{1,3}(?:[.,]\d{3})+|\d+)(?:[.,]\d+)?(?![\dA-Za-z])"
)
_OTHER_DECIMAL = {"es": "coma", "fr": "virgule", "de": "Komma", "pt": "vírgula", "ko": "점", "vi": "phẩy"}


def normalize_for_g2p(
    text: str,
    lang: str,
    fmt: str,
    overrides: Sequence[OverrideRule] | None = None,
) -> str:
    """Normalize real-world text for UniG2P while preserving overrides verbatim."""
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
    if lang in ("es", "fr", "de", "pt", "ko", "vi"):
        return _normalize_other(seg, lang)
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

    seg = _ZH_MOBILE_RE.sub(
        lambda m: "".join(_ZH_DIGITS[int(ch)] for ch in m.group(1)), seg
    )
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
    out = number + "パーセント"
    if match.group(2):
        out += "びき"
    return out


def _ja_time_repl(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    minute = int(match.group(2))
    if minute == 0:
        return f"{hour}時"
    return f"{hour}時{minute}分"


def _normalize_ja(seg: str) -> str:
    seg = seg.translate(_FULLWIDTH_TRANS)

    protected: list[str] = []

    def protect(value: str) -> str:
        token = f"\x00{chr(0xE000 + len(protected))}\x00"
        protected.append(value)
        return token

    seg = _JA_EMAIL_RE.sub(lambda m: protect(_ja_email_repl(m)), seg)
    seg = _JA_URL_RE.sub(lambda m: protect(_ja_url_repl(m)), seg)
    seg = _JA_SLASH_DATE_RE.sub(
        lambda m: f"{int(m.group(1))}年{int(m.group(2))}月{int(m.group(3))}日", seg
    )
    seg = _JA_TIME_RE.sub(_ja_time_repl, seg)
    seg = _JA_PHONE_RE.sub(_ja_phone_repl, seg)
    seg = _JA_POSTAL_RE.sub(_ja_postal_repl, seg)
    seg = _JA_SIGNED_NUM_RE.sub(
        lambda m: ("マイナス" if m.group(1) == "-" else "プラス") + m.group(2), seg
    )
    seg = _JA_TEMP_RE.sub(lambda m: m.group(1) + "ど", seg)
    seg = _JA_PCT_RE.sub(_ja_pct_repl, seg)

    def unit_repl(match: re.Match[str]) -> str:
        number = match.group(1).replace(".", "てん")
        unit = _JA_UNIT_MAP[match.group(2).lower()]
        prefix = (
            " "
            if match.start() > 0 and not seg[match.start() - 1].isspace()
            else ""
        )
        return prefix + number + unit

    seg = _JA_UNIT_RE.sub(unit_repl, seg)
    seg = _JA_DECIMAL_DOT_RE.sub("てん", seg)

    for idx, value in enumerate(protected):
        seg = seg.replace(f"\x00{chr(0xE000 + idx)}\x00", value)
    return seg


# ---------------------------------------------------------------------------
# English
# ---------------------------------------------------------------------------

_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_EN_ORD_ONES = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth",
    15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
    19: "nineteenth",
}
_EN_ORD_TENS = {
    2: "twentieth", 3: "thirtieth", 4: "fortieth", 5: "fiftieth",
    6: "sixtieth", 7: "seventieth", 8: "eightieth", 9: "ninetieth",
}


def _int_to_en(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_en(-n)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _EN_TENS[tens] + (f" {_EN_ONES[rem]}" if rem else "")
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        return f"{_EN_ONES[hundreds]} hundred" + (f" {_int_to_en(rem)}" if rem else "")
    for scale, name in (
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
    ):
        if n >= scale:
            high, rem = divmod(n, scale)
            return f"{_int_to_en(high)} {name}" + (f" {_int_to_en(rem)}" if rem else "")
    return " ".join(_EN_ONES[int(ch)] for ch in str(n))


def _en_ordinal(n: int) -> str:
    if n in _EN_ORD_ONES:
        return _EN_ORD_ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        if rem == 0:
            return _EN_ORD_TENS[tens]
        return f"{_EN_TENS[tens]} {_EN_ORD_ONES[rem]}"
    base = _int_to_en(n)
    if base.endswith("y"):
        return base[:-1] + "ieth"
    if base.endswith("e"):
        return base[:-1] + "th"
    return base + "th"


def _en_number_words(token: str) -> str:
    raw = token.replace(",", "")
    if "." in raw:
        parts = raw.split(".")
        out = _int_to_en(int(parts[0])) if parts[0] else "zero"
        for part in parts[1:]:
            out += " point " + " ".join(_EN_ONES[int(ch)] for ch in part)
        return out
    if len(raw) > 12:
        return " ".join(_EN_ONES[int(ch)] for ch in raw)
    return _int_to_en(int(raw))


def _en_currency_repl(match: re.Match[str], singular: str, plural: str, cent_s: str = "cent", cent_p: str = "cents") -> str:
    raw = match.group(1).replace(",", "")
    if "." in raw:
        whole_s, frac_s = raw.split(".", 1)
        whole = int(whole_s)
        if len(frac_s) == 2:
            cents = int(frac_s)
            unit = singular if whole == 1 else plural
            if cents == 0:
                return f"{_int_to_en(whole)} {unit}"
            c_unit = cent_s if cents == 1 else cent_p
            return f"{_int_to_en(whole)} {unit} and {_int_to_en(cents)} {c_unit}"
        return f"{_en_number_words(raw)} {plural}"
    whole = int(raw)
    unit = singular if whole == 1 else plural
    return f"{_int_to_en(whole)} {unit}"


def _en_time_words(hour: int, minute_raw: str) -> str:
    minute = int(minute_raw)
    h_str = _int_to_en(hour)
    if minute == 0:
        return h_str
    if minute < 10:
        return f"{h_str} oh {_EN_ONES[minute]}"
    return f"{h_str} {_int_to_en(minute)}"


def _normalize_en(seg: str) -> str:
    seg = seg.translate(_FULLWIDTH_TRANS)

    protected: list[str] = []

    def protect(value: str) -> str:
        token = f"\x00{chr(0xE000 + len(protected))}\x00"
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
    seg = _EN_TITLE_RE.sub(lambda m: _EN_TITLE_MAP[m.group(1)], seg)
    seg = _EN_PHONE_RE.sub(
        lambda m: ", ".join(" ".join(_EN_ONES[int(c)] for c in g) for g in m.groups()),
        seg,
    )
    seg = _EN_ISO_DATE_RE.sub(
        lambda m: f"{_int_to_en(int(m.group(1)))}, {_int_to_en(int(m.group(2)))}, {_int_to_en(int(m.group(3)))}",
        seg,
    )

    def temp_repl(m: re.Match[str]) -> str:
        val = m.group(1)
        sign = ""
        if val.startswith("-"):
            sign = "minus "
            val = val[1:]
        elif val.startswith("+"):
            sign = "plus "
            val = val[1:]
        scale = "Celsius" if (m.group(2) == "C" or m.group(3)) else "Fahrenheit"
        deg = "degree" if val == "1" else "degrees"
        return f"{sign}{_en_number_words(val)} {deg} {scale}"

    seg = _EN_TEMP_RE.sub(temp_repl, seg)
    seg = _EN_DOLLAR_RE.sub(lambda m: _en_currency_repl(m, "dollar", "dollars"), seg)
    seg = _EN_POUND_RE.sub(lambda m: _en_currency_repl(m, "pound", "pounds", "penny", "pence"), seg)
    seg = _EN_EURO_RE.sub(lambda m: _en_currency_repl(m, "euro", "euros"), seg)
    seg = _EN_YEN_RE.sub(lambda m: _en_currency_repl(m, "yen", "yen"), seg)
    seg = _EN_PCT_RE.sub(lambda m: f"{_en_number_words(m.group(1))} percent", seg)
    seg = _EN_TIME_AMPM_RE.sub(
        lambda m: f"{_en_time_words(int(m.group(1)), m.group(2))} {m.group(3).lower()} m",
        seg,
    )
    seg = _EN_TIME_RE.sub(lambda m: _en_time_words(int(m.group(1)), m.group(2)), seg)
    seg = _EN_ORDINAL_RE.sub(lambda m: _en_ordinal(int(m.group(1))), seg)

    def unit_repl(m: re.Match[str]) -> str:
        raw = m.group(1).replace(",", "")
        sing, plur = _EN_UNIT_MAP[m.group(2)]
        unit = sing if raw == "1" else plur
        return f"{_en_number_words(raw)} {unit}"

    seg = _EN_UNIT_RE.sub(unit_repl, seg)
    seg = _EN_SIGNED_NUM_RE.sub(
        lambda m: ("minus " if m.group(1) == "-" else "plus ") + _en_number_words(m.group(2)),
        seg,
    )
    seg = _EN_DECIMAL_RE.sub(lambda m: _en_number_words(m.group(1)), seg)
    seg = _EN_INT_RE.sub(lambda m: _en_number_words(m.group(0)), seg)

    for idx, value in enumerate(protected):
        seg = seg.replace(f"\x00{chr(0xE000 + idx)}\x00", value)
    return seg


# ---------------------------------------------------------------------------
# Other languages (es, fr, de, pt, ko, vi) lightweight number/time/currency
# ---------------------------------------------------------------------------

_OTHER_DIGITS = {
    "es": ("cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"),
    "fr": ("zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf"),
    "de": ("null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"),
    "pt": ("zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove"),
    "ko": ("영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"),
    "vi": ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"),
}
_OTHER_TEENS = {
    "es": ("diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve"),
    "fr": ("dix", "onze", "douze", "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf"),
    "de": ("zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"),
    "pt": ("dez", "onze", "doze", "treze", "catorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove"),
}
_OTHER_TENS = {
    "es": ("", "", "veinte", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"),
    "fr": ("", "", "vingt", "trente", "quarante", "cinquante", "soixante", "soixante-dix", "quatre-vingts", "quatre-vingt-dix"),
    "de": ("", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"),
    "pt": ("", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa"),
}
_OTHER_HUNDRED = {"es": "cien", "fr": "cent", "de": "hundert", "pt": "cem", "ko": "백", "vi": "trăm"}
_OTHER_THOUSAND = {"es": "mil", "fr": "mille", "de": "tausend", "pt": "mil", "ko": "천", "vi": "nghìn"}
_OTHER_PCT = {"es": "por ciento", "fr": "pour cent", "de": "Prozent", "pt": "por cento", "ko": "퍼센트", "vi": "phần trăm"}
_OTHER_CUR = {
    "es": {"$": "dólares", "€": "euros", "£": "libras", "¥": "yenes", "￥": "yenes", "R$": "reales"},
    "fr": {"$": "dollars", "€": "euros", "£": "livres", "¥": "yens", "￥": "yens", "R$": "réaux"},
    "de": {"$": "Dollar", "€": "Euro", "£": "Pfund", "¥": "Yen", "￥": "Yen", "R$": "Real"},
    "pt": {"$": "dólares", "€": "euros", "£": "libras", "¥": "ienes", "￥": "ienes", "R$": "reais"},
    "ko": {"$": "달러", "€": "유로", "£": "파운드", "¥": "엔", "￥": "엔", "R$": "헤알"},
    "vi": {"$": "đô la", "€": "ơ rô", "£": "bảng", "¥": "yên", "￥": "yên", "R$": "real"},
}


def _int_to_other(n: int, lang: str) -> str:
    digs = _OTHER_DIGITS[lang]
    if n < 0:
        return ("minus " if lang == "de" else "menos ") + _int_to_other(-n, lang)
    if n < 10:
        return digs[n]
    if lang == "ko":
        if n >= 10_000:
            hi, rem = divmod(n, 10_000)
            return ("" if hi == 1 else _int_to_other(hi, lang)) + "만" + (_int_to_other(rem, lang) if rem else "")
        out = ""
        for u, name in ((1000, "천"), (100, "백"), (10, "십")):
            d, n = divmod(n, u)
            if d:
                out += ("" if d == 1 else digs[d]) + name
        if n:
            out += digs[n]
        return out
    if lang == "vi":
        if n >= 1000:
            hi, rem = divmod(n, 1000)
            return f"{_int_to_other(hi, lang)} nghìn" + (f" {_int_to_other(rem, lang)}" if rem else "")
        if n >= 100:
            hi, rem = divmod(n, 100)
            return f"{digs[hi]} trăm" + (f" {_int_to_other(rem, lang)}" if rem else "")
        tens, rem = divmod(n, 10)
        if tens == 1:
            return "mười" + (f" {digs[rem]}" if rem else "")
        return f"{digs[tens]} mươi" + (f" {digs[rem]}" if rem else "")
    if n < 20:
        return _OTHER_TEENS[lang][n - 10]
    if n < 100:
        tens, rem = divmod(n, 10)
        if rem == 0:
            return _OTHER_TENS[lang][tens]
        if lang == "de":
            one = "ein" if rem == 1 else digs[rem]
            return f"{one}und{_OTHER_TENS[lang][tens]}"
        if lang == "es":
            return f"veinti{digs[rem]}" if tens == 2 else f"{_OTHER_TENS[lang][tens]} y {digs[rem]}"
        if lang == "pt":
            return f"{_OTHER_TENS[lang][tens]} e {digs[rem]}"
        return f"{_OTHER_TENS[lang][tens]}-{digs[rem]}"
    if n < 1000:
        h, rem = divmod(n, 100)
        if lang == "es":
            h_word = "cien" if (h == 1 and rem == 0) else ("ciento" if h == 1 else f"{digs[h]}cientos")
            return h_word + (f" {_int_to_other(rem, lang)}" if rem else "")
        if lang == "pt":
            pt_h = ("", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos", "seiscentos", "setecentos", "oitocentos", "novecentos")
            h_word = "cem" if (h == 1 and rem == 0) else pt_h[h]
            return h_word + (f" e {_int_to_other(rem, lang)}" if rem else "")
        if lang == "de":
            h_word = "einhundert" if h == 1 else f"{digs[h]}hundert"
            return h_word + (_int_to_other(rem, lang) if rem else "")
        h_word = "cent" if h == 1 else f"{digs[h]} cents"
        return h_word + (f" {_int_to_other(rem, lang)}" if rem else "")
    if n < 1_000_000:
        th, rem = divmod(n, 1000)
        t_word = _OTHER_THOUSAND[lang]
        prefix = t_word if th == 1 else f"{_int_to_other(th, lang)} {t_word}"
        return prefix + (f" {_int_to_other(rem, lang)}" if rem else "")
    return " ".join(digs[int(ch)] for ch in str(n))


def _normalize_other(seg: str, lang: str) -> str:
    seg = seg.translate(_FULLWIDTH_TRANS)
    digs = _OTHER_DIGITS[lang]
    cur_map = _OTHER_CUR[lang]

    def phone_repl(m: re.Match[str]) -> str:
        groups = [g for g in m.groups() if g]
        return ", ".join(" ".join(digs[int(c)] for c in g) for g in groups)

    def cur_repl(m: re.Match[str]) -> str:
        sym, whole_s, frac_s = m.group(1), m.group(2), m.group(3)
        whole = int(re.sub(r"[.,]", "", whole_s))
        unit = cur_map.get(sym, "")
        out = f"{_int_to_other(whole, lang)} {unit}".strip()
        if frac_s and int(frac_s) > 0:
            out += f" {_int_to_other(int(frac_s), lang)}"
        return out

    def cur_after_repl(m: re.Match[str]) -> str:
        whole_s, frac_s, sym = m.group(1), m.group(2), m.group(3)
        whole = int(re.sub(r"[.,]", "", whole_s))
        unit = cur_map.get(sym, "")
        out = f"{_int_to_other(whole, lang)} {unit}".strip()
        if frac_s and int(frac_s) > 0:
            out += f" {_int_to_other(int(frac_s), lang)}"
        return out

    def time_repl(m: re.Match[str]) -> str:
        h, mn = int(m.group(1)), int(m.group(2))
        if mn == 0:
            return _int_to_other(h, lang)
        return f"{_int_to_other(h, lang)} {_int_to_other(mn, lang)}"

    def num_repl(m: re.Match[str]) -> str:
        raw = m.group(0)
        # Pure thousands-grouped integer (e.g. 1.250 or 1,250 or 1.250.000)
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw) or re.fullmatch(r"\d{1,3}(?:,\d{3})+", raw):
            return _int_to_other(int(re.sub(r"[.,]", "", raw)), lang)
        # Integer with fractional part (e.g. 250.5, 250,5, 1.250,50, 1,250.50)
        sep_idx = max(raw.rfind("."), raw.rfind(","))
        if sep_idx != -1:
            int_part = re.sub(r"[.,]", "", raw[:sep_idx])
            frac_part = raw[sep_idx + 1 :]
            frac_words = " ".join(digs[int(c)] for c in frac_part)
            return f"{_int_to_other(int(int_part), lang)} {_OTHER_DECIMAL[lang]} {frac_words}"
        return _int_to_other(int(raw), lang)

    seg = _GENERIC_PHONE_RE.sub(phone_repl, seg)
    seg = _GENERIC_CUR_RE.sub(cur_repl, seg)
    seg = _GENERIC_CUR_AFTER_RE.sub(cur_after_repl, seg)
    seg = _GENERIC_PCT_RE.sub(
        lambda m: f"{num_repl(re.match(r'.+', m.group(1)))} {_OTHER_PCT[lang]}",
        seg,
    )
    seg = _GENERIC_TIME_RE.sub(time_repl, seg)
    seg = _GENERIC_NUM_RE.sub(num_repl, seg)
    return seg
