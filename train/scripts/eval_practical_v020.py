"""Real-world production audit for UtauTTS/UniG2P (v0.2.0 gates).

Evaluates seven practical production gates on a standalone ONNX model:
  1. EN invalid ARPAbet rate (2,000-word CMUdict OOV benchmark)
  2. EN contextual homographs, acronyms, and tech proper nouns (ARPAbet + IPA)
  3. ZH years, percentages, decimals, currencies, times, ASCII punctuation, Latin
  4. JA real-world symbols/numbers/mixed English + kana_accent structure
  5. ES stress retention and inverted punctuation
  6. PT clean UTF-8 (dictionary benchmark + sentences)
  7. Long-text chunking (350-450 chars) and override preservation near slot 190

Usage:
    python train/scripts/eval_practical_v020.py --model out/.../unig2p.int8.onnx
    python train/scripts/eval_practical_v020.py --model ... --out report.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime" / "python"))

from unig2p_ort import OverrideRule, UniG2POnnx  # noqa: E402


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def edit_distance(a: list | str, b: list | str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 4) if d else 0.0


# ---------------------------------------------------------------------------
# Gate 1: English ARPAbet validity
# ---------------------------------------------------------------------------

ARPABET_VOWELS = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
    "IH", "IY", "OW", "OY", "UH", "UW",
}
ARPABET_CONSONANTS = {
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N",
    "NG", "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
}
ARPABET_PUNCT = ".,!?;:\"'()[]{}<>-…—–"
ARPABET_VOWEL_RE = re.compile(
    r"^(?:" + "|".join(sorted(ARPABET_VOWELS)) + r")[012]$"
)


def is_valid_arpabet_token(tok: str) -> bool:
    return tok in ARPABET_CONSONANTS or bool(ARPABET_VOWEL_RE.fullmatch(tok))


def invalid_arpabet_tokens(pred: str) -> list[str]:
    bad: list[str] = []
    for raw in pred.replace("/", " ").split():
        tok = raw.strip(ARPABET_PUNCT)
        if not tok:
            continue
        if not is_valid_arpabet_token(tok):
            bad.append(raw)
    return bad


def normalized_arpabet_sequence(pred: str) -> str:
    toks: list[str] = []
    for raw in pred.replace("/", " ").split():
        tok = raw.strip(ARPABET_PUNCT)
        if tok:
            toks.append(tok)
    return " ".join(toks)


def run_gate1_en_invalid_arpabet(engine: UniG2POnnx) -> dict:
    path = ROOT / "data" / "benchmarks" / "en_cmudict_oov.jsonl"
    rows = load_jsonl(path)
    invalid_rows = 0
    replacement_rows = 0
    empty_rows = 0
    per_err = 0
    per_ref = 0
    invalid_examples: list[dict] = []

    for row in rows:
        pred = engine.predict(row["text"], "en", "arpabet")
        bad = invalid_arpabet_tokens(pred)
        if bad:
            invalid_rows += 1
            if len(invalid_examples) < 10:
                invalid_examples.append(
                    {
                        "id": row.get("id"),
                        "text": row["text"],
                        "expected": row.get("expected"),
                        "pred": pred,
                        "invalid_tokens": bad,
                    }
                )
        if "\ufffd" in pred:
            replacement_rows += 1
        if not pred.strip():
            empty_rows += 1
        ref_toks = row["expected"].split()
        per_err += edit_distance(pred.split(), ref_toks)
        per_ref += max(len(ref_toks), 1)

    result = {
        "n": len(rows),
        "invalid_arpabet_rows": invalid_rows,
        "invalid_arpabet_pct": round(pct(invalid_rows, len(rows)), 4),
        "replacement_char_rows": replacement_rows,
        "replacement_char_pct": round(pct(replacement_rows, len(rows)), 4),
        "empty_rows": empty_rows,
        "per_1_minus_per": round(1.0 - per_err / max(per_ref, 1), 4),
        "top_invalid_examples": invalid_examples,
    }
    print(
        f"[Gate 1] EN invalid ARPAbet: {invalid_rows}/{len(rows)} rows "
        f"({result['invalid_arpabet_pct']:.4f}%) | "
        f"U+FFFD rows={replacement_rows} | 1-PER={result['per_1_minus_per']*100:.2f}%"
    )
    if invalid_examples:
        print("  Top invalid examples:")
        for ex in invalid_examples[:10]:
            print(
                f"    {ex['text']}: pred={ex['pred']!r} "
                f"bad={ex['invalid_tokens']} expected={ex['expected']!r}"
            )
    return result


# ---------------------------------------------------------------------------
# Gate 2: English homographs, acronyms, and tech proper nouns
# ---------------------------------------------------------------------------

# (word, sense, sentence, accepted ARPAbet sequences, IPA sense regex)
HOMOGRAPH_CASES: list[tuple[str, str, str, list[str], str]] = [
    # read: present /riːd/ vs past /rɛd/
    ("read", "present", "Please read this aloud.", ["R IY1 D"], r"(ɹ|r)i[ː:]?d"),
    ("read", "present", "Can you read the manual?", ["R IY1 D"], r"(ɹ|r)i[ː:]?d"),
    ("read", "present", "I want to read a book.", ["R IY1 D"], r"(ɹ|r)i[ː:]?d"),
    ("read", "past", "She read the report yesterday.", ["R EH1 D"], r"(ɹ|r)ɛd"),
    ("read", "past", "I have already read this page.", ["R EH1 D"], r"(ɹ|r)ɛd"),
    ("read", "past", "I read a book yesterday.", ["R EH1 D"], r"(ɹ|r)ɛd"),
    # live: verb /lɪv/ vs adjective /laɪv/
    ("live", "verb", "They live in Tokyo.", ["L IH1 V"], r"lɪv"),
    ("live", "verb", "Where do you live now?", ["L IH1 V"], r"lɪv"),
    ("live", "adjective", "Watch the live broadcast tonight.", ["L AY1 V"], r"la[ɪi]v"),
    ("live", "adjective", "This is a live concert.", ["L AY1 V"], r"la[ɪi]v"),
    # lead: verb /liːd/ vs noun (metal) /lɛd/
    ("lead", "verb", "She will lead the team.", ["L IY1 D"], r"li[ː:]?d"),
    ("lead", "verb", "They lead the project together.", ["L IY1 D"], r"li[ː:]?d"),
    ("lead", "noun", "The pipe is made of lead.", ["L EH1 D"], r"lɛd"),
    ("lead", "noun", "Heavy lead weights sank fast.", ["L EH1 D"], r"lɛd"),
    ("lead", "noun", "The lead pipe is heavy.", ["L EH1 D"], r"lɛd"),
    # wind: noun /wɪnd/ vs verb /waɪnd/
    ("wind", "noun", "The cold wind blew hard.", ["W IH1 N D"], r"wɪnd"),
    ("wind", "noun", "The wind is strong today.", ["W IH1 N D"], r"wɪnd"),
    ("wind", "verb", "Please wind the clock up.", ["W AY1 N D"], r"waɪnd"),
    ("wind", "verb", "Do not wind the cable too tight.", ["W AY1 N D"], r"waɪnd"),
    ("wind", "verb", "Wind the clock.", ["W AY1 N D"], r"waɪnd"),
    # record: noun /ˈrɛkərd/ vs verb /rɪˈkɔrd/
    (
        "record", "noun", "She broke the world record.",
        ["R EH1 K ER0 D", "R EH1 K AO0 R D"], r"(ɹ|r)ɛk.{0,4}d",
    ),
    (
        "record", "noun", "I bought a new record.",
        ["R EH1 K ER0 D", "R EH1 K AO0 R D"], r"(ɹ|r)ɛk.{0,4}d",
    ),
    (
        "record", "verb", "We will record the voice today.",
        ["R IH0 K AO1 R D", "R IY0 K AO1 R D", "R AH0 K AO1 R D"],
        r"(ɹ|r)[ɪiə].{0,3}k[ɔo]",
    ),
    (
        "record", "verb", "Record the audio now.",
        ["R IH0 K AO1 R D", "R IY0 K AO1 R D", "R AH0 K AO1 R D"],
        r"(ɹ|r)[ɪiə].{0,3}k[ɔo]",
    ),
    # close: verb /kloʊz/ vs adjective /kloʊs/
    ("close", "verb", "Please close the door now.", ["K L OW1 Z"], r"klo[ʊu]z"),
    ("close", "verb", "Close the window before leaving.", ["K L OW1 Z"], r"klo[ʊu]z"),
    ("close", "adjective", "Stay close to the exit.", ["K L OW1 S"], r"klo[ʊu]s"),
    ("close", "adjective", "We sat close to the stage.", ["K L OW1 S"], r"klo[ʊu]s"),
    # tear: noun /tɪr/ vs verb /tɛr/
    ("tear", "noun", "A tear rolled down her face.", ["T IH1 R"], r"tɪ(ɹ|r)"),
    ("tear", "noun", "The tear rolled down.", ["T IH1 R"], r"tɪ(ɹ|r)"),
    ("tear", "verb", "Do not tear the paper.", ["T EH1 R"], r"tɛ(ɹ|r)"),
    ("tear", "verb", "Be careful not to tear the fabric.", ["T EH1 R"], r"tɛ(ɹ|r)"),
    # present: noun /ˈprɛzənt/ vs verb /prɪˈzɛnt/
    (
        "present", "noun", "I bought a birthday present.",
        ["P R EH1 Z AH0 N T", "P R EH1 Z AH0 N"], r"(ɹ|r)ɛz.{0,4}n?t?",
    ),
    (
        "present", "noun", "She received a present.",
        ["P R EH1 Z AH0 N T", "P R EH1 Z AH0 N"], r"(ɹ|r)ɛz.{0,4}n?t?",
    ),
    (
        "present", "verb", "They will present the results.",
        ["P R IH0 Z EH1 N T", "P R IY0 Z EH1 N T", "P R AH0 Z EH1 N T"],
        r"p(ɹ|r)[ɪi].{0,2}zɛnt",
    ),
    (
        "present", "verb", "Present your results.",
        ["P R IH0 Z EH1 N T", "P R IY0 Z EH1 N T", "P R AH0 Z EH1 N T"],
        r"p(ɹ|r)[ɪi].{0,2}zɛnt",
    ),
]

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
EN_PUNCT = ".,!?;:\"'()[]{}"

# expected ARPAbet regex patterns (="phonetic patterns") for acronyms/tech terms
TECH_EXPECTED: dict[str, list[str]] = {
    "CPU": [r"^S IY1 P IY1 Y UW1$", r"^S IY1 P Y UW1$"],
    "GPU": [r"^JH IY1 P IY1 Y UW1$", r"^JH IY1 P Y UW1$"],
    "OpenAI": [r"^OW1 P AH0 N EY1 AY1$", r"^OW1 P AH0 N EY[12] AY[12]$"],
    "README": [r"^R IY1 D M IY[12]$"],
    "USA": [r"^Y UW[12] EH[12] S EY1$"],
    "API": [r"^EY1 P IY1 AY1$"],
    "URL": [r"^Y UW1 AA1 R EH1 L$"],
    "PyTorch": [r"^P AY1 T AO[12] R CH$"],
    "DeepSeek": [r"^D IY1 P S IY[12] K$"],
    "Kubernetes": [r"^K UW[12] B ER0 N EH1 T IY0 Z$"],
    "WiFi": [r"^W AY1 F AY[02]$"],
    "iPhone": [r"^AY1 F OW[02] N$"],
    "JSON": [r"^JH EY1 S AH0 N$"],
    "ONNX": [r"^AA1 N (?:IH0 )?K S$"],
    "HTML": [r"^EY1 CH T IY1 EH1 M EH1 L$"],
}


def _find_word_index(sentence: str, target: str) -> int | None:
    words = WORD_RE.findall(sentence)
    for idx, word in enumerate(words):
        if word.lower() == target.lower():
            return idx
    return None


def _target_arpabet(sentence: str, target: str, pred: str) -> tuple[str | None, str | None]:
    idx = _find_word_index(sentence, target)
    if idx is None:
        return None, "target_word_not_in_sentence"
    segments = [seg.strip() for seg in pred.split("/") if seg.strip()]
    if idx >= len(segments):
        return None, f"segment_missing(idx={idx},segments={len(segments)})"
    return normalized_arpabet_sequence(segments[idx]), None


def _target_ipa_word(sentence: str, target: str, pred: str) -> tuple[str | None, str | None]:
    idx = _find_word_index(sentence, target)
    if idx is None:
        return None, "target_word_not_in_sentence"
    tokens = []
    for raw in pred.split():
        tok = raw.strip(EN_PUNCT)
        if tok:
            tokens.append(tok)
    if idx >= len(tokens):
        return None, f"ipa_token_missing(idx={idx},tokens={len(tokens)})"
    return tokens[idx], None


def run_gate2_en_homographs_and_tech(engine: UniG2POnnx) -> dict:
    homo_details: list[dict] = []
    homo_ok = 0
    homo_ipa_ok = 0
    homo_repl = 0
    for word, sense, sentence, accepted, ipa_re in HOMOGRAPH_CASES:
        pred_ar = engine.predict(sentence, "en", "arpabet")
        pred_ipa = engine.predict(sentence, "en", "ipa")
        if "\ufffd" in pred_ar or "\ufffd" in pred_ipa:
            homo_repl += 1
        phone, err = _target_arpabet(sentence, word, pred_ar)
        ar_ok = err is None and phone in accepted
        ipa_word, ipa_err = _target_ipa_word(sentence, word, pred_ipa)
        ipa_ok = (
            ipa_err is None
            and ipa_word is not None
            and bool(re.search(ipa_re, ipa_word))
        )
        homo_ok += int(ar_ok)
        homo_ipa_ok += int(ipa_ok)
        homo_details.append(
            {
                "word": word,
                "sense": sense,
                "text": sentence,
                "expected_arpabet": accepted,
                "pred_arpabet": pred_ar,
                "target_arpabet": phone,
                "arpabet_ok": ar_ok,
                "note": err,
                "pred_ipa": pred_ipa,
                "target_ipa": ipa_word,
                "ipa_ok": ipa_ok,
                "ipa_note": ipa_err,
            }
        )

    tech_details: list[dict] = []
    tech_ok = 0
    tech_valid = 0
    tech_ipa_clean = 0
    for word, patterns in TECH_EXPECTED.items():
        pred_ar = engine.predict(word, "en", "arpabet")
        pred_ipa = engine.predict(word, "en", "ipa")
        seq = normalized_arpabet_sequence(pred_ar)
        bad = invalid_arpabet_tokens(pred_ar)
        valid = not bad and "\ufffd" not in pred_ar and bool(seq)
        matched = any(re.fullmatch(pat, seq) for pat in patterns)
        ok = valid and matched
        ipa_clean = bool(pred_ipa.strip()) and "\ufffd" not in pred_ipa
        tech_valid += int(valid)
        tech_ok += int(ok)
        tech_ipa_clean += int(ipa_clean)
        tech_details.append(
            {
                "word": word,
                "pred_arpabet": pred_ar,
                "normalized_arpabet": seq,
                "invalid_tokens": bad,
                "expected_patterns": patterns,
                "valid_arpabet": valid,
                "expected_match": matched,
                "pass": ok,
                "pred_ipa": pred_ipa,
                "ipa_clean": ipa_clean,
            }
        )

    result = {
        "homographs": {
            "n": len(homo_details),
            "arpabet_correct": homo_ok,
            "arpabet_acc_pct": round(pct(homo_ok, len(homo_details)), 2),
            "ipa_correct": homo_ipa_ok,
            "ipa_acc_pct": round(pct(homo_ipa_ok, len(homo_details)), 2),
            "replacement_char_rows": homo_repl,
            "details": homo_details,
        },
        "tech_terms": {
            "n": len(tech_details),
            "valid_arpabet": tech_valid,
            "correct": tech_ok,
            "pass_pct": round(pct(tech_ok, len(tech_details)), 2),
            "ipa_clean": tech_ipa_clean,
            "details": tech_details,
        },
    }
    print(
        f"[Gate 2] EN homographs: ARPAbet {homo_ok}/{len(homo_details)} "
        f"({result['homographs']['arpabet_acc_pct']:.2f}%), "
        f"IPA {homo_ipa_ok}/{len(homo_details)} "
        f"({result['homographs']['ipa_acc_pct']:.2f}%) | "
        f"tech terms {tech_ok}/{len(tech_details)} "
        f"({result['tech_terms']['pass_pct']:.2f}%)"
    )
    print("  Homograph predictions:")
    for d in homo_details:
        mark = "OK" if d["arpabet_ok"] else "FAIL"
        print(
            f"    [{mark}] {d['word']}({d['sense']}): ar={d['target_arpabet']!r} "
            f"expected={d['expected_arpabet']} | ipa={d['target_ipa']!r} "
            f"ok={d['ipa_ok']} | {d['text']}"
        )
    print("  Acronyms / tech proper nouns:")
    for d in tech_details:
        mark = "OK" if d["pass"] else "FAIL"
        print(
            f"    [{mark}] {d['word']}: arpabet={d['pred_arpabet']!r} "
            f"ipa={d['pred_ipa']!r} valid={d['valid_arpabet']} "
            f"pattern={d['expected_match']}"
        )
    return result


# ---------------------------------------------------------------------------
# Gate 3: Chinese practical text
# ---------------------------------------------------------------------------

# Toneless Hanyu Pinyin syllables (derived from pypinyin's pinyin_dict, plus lv/nv).
PINYIN_BASES = set(
    """
    a ai an ang ao ba bai ban bang bao bei ben beng bi bian biang biao bie bin bing bo bong bu
    ca cai can cang cao ce cei cen ceng cha chai chan chang chao che chen cheng chi chong chou
    chu chua chuai chuan chuang chui chun chuo ci cong cou cu cuan cui cun cuo da dai dan dang dao
    de dei den deng di dia dian diao die din ding diu dong dou du duan dui dun duo e ei en eng er
    fa fan fang fei fen feng fiao fo fou fu ga gai gan gang gao ge gei gen geng gong gou gu gua
    guai guan guang gui gun guo ha hai han hang hao he hei hen heng hm hng hong hou hu hua huai
    huan huang hui hun huo ji jia jian jiang jiao jie jin jing jiong jiu ju juan jue jun ka kai
    kan kang kao ke kei ken keng kong kou ku kua kuai kuan kuang kui kun kuo la lai lan lang lao
    le lei len leng li lia lian liang liao lie lin ling liu lo long lou lu luan lue lun luo lv lve
    m ma mai man mang mao me mei men meng mi mian miao mie min ming miu mo mou mu n na nai nan
    nang nao ne nei nen neng ng ni nia nian niang niao nie nin ning niu nong nou nu nuan nue nun
    nuo nv nve o ou pa pai pan pang pao pei pen peng pi pian piao pie pin ping po pou pu qi qia
    qian qiang qiao qie qin qing qiong qiu qu quan que qun ran rang rao re ren reng ri rong rou
    ru rua ruan rui run ruo sa sai san sang sao se sen seng sha shai shan shang shao she shei shen
    sheng shi shou shu shua shuai shuan shuang shui shun shuo si song sou su suan sui sun suo ta
    tai tan tang tao te tei teng ti tian tiao tie ting tong tou tu tuan tui tun tuo wa wai wan
    wang wei wen weng wo wong wu xi xia xian xiang xiao xie xin xing xiong xiu xu xuan xue xun ya
    yan yang yao ye yi yin ying yo yong you yu yuan yue yun za zai zan zang zao ze zei zen zeng
    zha zhai zhan zhang zhao zhe zhei zhen zheng zhi zhong zhou zhu zhua zhuai zhuan zhuang zhui
    zhun zhuo zi zong zou zu zuan zui zun zuo
    """.split()
)
PINYIN_SYLLABLE_RE = re.compile(r"^([a-z]+)([1-5])$")
ZH_PUNCT_CHARS = set("。，、！？；：,.!?;:…—–-()（）\"'“”‘’《》[]{}<>/")

ZH_CASES: list[tuple[str, str]] = [
    ("year", "2026年我们发布了新产品。"),
    ("date", "今天是2026年12月15日。"),
    ("percent", "价格上涨了10%。"),
    ("percent_decimal", "利率是35.5%。"),
    ("percent_exclaim", "今年销售额增长了50%!"),
    ("decimal", "圆周率约为3.14。"),
    ("decimal_currency", "价格是19.99元。"),
    ("currency", "这件衣服100元。"),
    ("currency_dollar", "美元汇率是$50。"),
    ("currency_comma", "一共需要1,500元。"),
    ("time", "会议在12:30开始。"),
    ("time_leading_zero", "火车在08:05出发。"),
    ("ascii_punct", "你好, 世界! 今天天气怎么样?"),
    ("ascii_punct", "请下载文件, 然后打开它."),
    ("ascii_punct", "这个名字是: 测试; 完毕."),
    ("mixed_latin", "使用AI和iPhone以及WiFi测试。"),
    ("mixed_latin", "OpenAI的CPU很快。"),
    ("mixed_latin", "请打开WiFi设置。"),
    ("mixed_latin", "这个API返回JSON数据。"),
    ("mixed_latin", "DeepSeek和PyTorch都很好用。"),
    ("mixed_latin", "URL和HTML需要检查。"),
    ("mixed_latin", "我用GPU训练模型。"),
    ("polyphone", "银行行长去重庆旅行。"),
]


def zh_malformed_tokens(pred: str) -> list[str]:
    bad: list[str] = []
    for tok in pred.split():
        if all(ch in ZH_PUNCT_CHARS for ch in tok):
            continue
        m = PINYIN_SYLLABLE_RE.fullmatch(tok)
        if m is None or m.group(1) not in PINYIN_BASES:
            bad.append(tok)
    return bad


def run_gate3_zh_practical(engine: UniG2POnnx) -> dict:
    details: list[dict] = []
    pass_count = 0
    replacement_rows = 0
    empty_rows = 0
    malformed_rows = 0
    malformed_examples: list[dict] = []
    for category, text in ZH_CASES:
        pred = engine.predict(text, "zh", "pinyin")
        repl = "\ufffd" in pred
        empty = not pred.strip()
        bad = zh_malformed_tokens(pred)
        ok = (not repl) and (not empty) and not bad
        pass_count += int(ok)
        replacement_rows += int(repl)
        empty_rows += int(empty)
        malformed_rows += int(bool(bad))
        if bad and len(malformed_examples) < 10:
            malformed_examples.append(
                {"text": text, "pred": pred, "malformed_tokens": bad}
            )
        details.append(
            {
                "category": category,
                "text": text,
                "pred": pred,
                "replacement_char": repl,
                "empty": empty,
                "malformed_tokens": bad,
                "pass": ok,
            }
        )

    result = {
        "n": len(details),
        "pass": pass_count,
        "pass_pct": round(pct(pass_count, len(details)), 2),
        "replacement_char_rows": replacement_rows,
        "empty_rows": empty_rows,
        "malformed_rows": malformed_rows,
        "malformed_examples": malformed_examples,
        "details": details,
    }
    print(
        f"[Gate 3] ZH practical: pass {pass_count}/{len(details)} "
        f"({result['pass_pct']:.2f}%) | U+FFFD rows={replacement_rows} | "
        f"empty rows={empty_rows} | malformed rows={malformed_rows}"
    )
    print("  Samples:")
    for d in details[:8]:
        mark = "OK" if d["pass"] else "FAIL"
        print(f"    [{mark}] {d['text']} => {d['pred']!r}")
    if malformed_examples:
        print("  Malformed token examples:")
        for ex in malformed_examples:
            print(f"    {ex['text']}: bad={ex['malformed_tokens']} pred={ex['pred']!r}")
    return result


# ---------------------------------------------------------------------------
# Gate 4: Japanese symbols + pitch accent
# ---------------------------------------------------------------------------

JA_PRON_CASES: list[dict] = [
    {"category": "postal", "text": "郵便番号は123-4567です。",
     "groups": [["ひゃくにじゅーさん", "ひゃくにじゅうさん", "いちにさん"]]},
    {"category": "postal", "text": "郵便番号は100-0001です。",
     "groups": [["ひゃく", "いちまる"]]},
    {"category": "percent", "text": "10%引きのセール中です。",
     "groups": [["じゅっぴき", "じっぴき", "じゅうぱーせんとびき", "ぱーせんとびき"]]},
    {"category": "percent", "text": "全品20%引きです。",
     "groups": [["にじゅっぴき", "にじっぴき", "にじゅうぱーせんとびき"]]},
    {"category": "percent", "text": "売上が15%増加しました。",
     "groups": [["じゅうごぱーせんと", "じゅーごぱーせんと"]]},
    {"category": "date", "text": "2026年12月15日に会議があります。",
     "groups": [["にせんにじゅーろくねん", "にせんにじゅうろくねん"],
                ["じゅーにがつ", "じゅうにがつ"],
                ["じゅーごにち", "じゅうごにち"]]},
    {"category": "date", "text": "2026年1月3日に発売されます。",
     "groups": [["にせんにじゅーろくねん", "にせんにじゅうろくねん"],
                ["いちがつ"],
                ["みっか"]]},
    {"category": "currency", "text": "価格は1,500円です。",
     "groups": [["せんごひゃくえん", "いっせんごひゃくえん"]]},
    {"category": "currency", "text": "合計金額は12,800円になります。",
     "groups": [["いちまんにせんはっぴゃくえん", "いちまんにせんはっぴゃく"]]},
    {"category": "time", "text": "時間は14時30分です。",
     "groups": [["じゅーよじ", "じゅうよじ"],
                ["さんじゅっぷん", "さんじっぷん", "さんじゅうぷん"]]},
    {"category": "time", "text": "電車は9:05に出発します。",
     "groups": [["くじ", "きゅーじ", "きゅうじ"],
                ["ごふん", "ごっぷん"]]},
    {"category": "unit", "text": "容量は500mlです。",
     "groups": [["ごひゃくみり", "ごひゃくえむえる", "ごひゃくみりりっとる"]]},
    {"category": "unit", "text": "距離は3.5kmあります。",
     "groups": [["さんてんごけーえむ", "さんてんごきろめーとる", "さんてんごきろ"]]},
    {"category": "unit", "text": "重さは2.5kgです。",
     "groups": [["にてんごきろぐらむ", "にてんごきろ"]]},
    {"category": "phone_hyphen", "text": "電話番号は03-1234-5678です。",
     "groups": [["ぜろさん", "れいさん"], ["の"]]},
    {"category": "version", "text": "バージョン1.2.3を公開しました。",
     "groups": [["いちてんにてんさん"]]},
    {"category": "mixed_english", "text": "OpenAIのAPIを使う。",
     "groups": [["おーぷんえーあい"], ["えーぴーあい"]]},
    {"category": "mixed_english", "text": "GitHubでREADMEを読む。",
     "groups": [["ぎっとはぶ"], ["りーどみー"]]},
    {"category": "mixed_english", "text": "PyTorchとCUDAをインストールする。",
     "groups": [["ぱいとーち", "ぱいとぉーち"], ["くーだ"]]},
    {"category": "mixed_english", "text": "WiFiとiPhoneを設定する。",
     "groups": [["わいふぁい"], ["あいふぉーん"]]},
]

JA_ACCENT_TEXTS: list[str] = [
    "今日はいい天気ですね。",
    "明日は東京に行きます。",
    "私は毎朝コーヒーを飲みます。",
    "郵便番号は123-4567です。",
    "10%引きのセールです。",
    "2026年12月15日に会議があります。",
    "価格は1,500円です。",
    "時間は14時30分です。",
    "電話番号は03-1234-5678です。",
    "OpenAIのAPIを使う。",
]

JA_BASE_PUNCT = set(".,!?、。・:; ")


def is_hiragana_char(ch: str) -> bool:
    code = ord(ch)
    return 0x3041 <= code <= 0x3096 or 0x309D <= code <= 0x309F or ch == "ー"


def is_clean_kana_output(pred: str, *, accent: bool = False) -> bool:
    extra = set("'/") if accent else set()
    allowed = JA_BASE_PUNCT | extra
    if not pred.strip():
        return False
    if "\ufffd" in pred:
        return False
    return all(is_hiragana_char(ch) or ch in allowed for ch in pred)


def run_gate4_ja_symbols_and_accent(engine: UniG2POnnx) -> dict:
    pron_details: list[dict] = []
    clean_count = 0
    keyword_ok_count = 0
    pron_repl = 0
    pron_empty = 0
    for case in JA_PRON_CASES:
        text = case["text"]
        pred = engine.predict(text, "ja", "kana_pron")
        clean = is_clean_kana_output(pred)
        repl = "\ufffd" in pred
        empty = not pred.strip()
        keyword_ok = all(
            any(opt in pred for opt in group) for group in case["groups"]
        )
        clean_count += int(clean)
        keyword_ok_count += int(keyword_ok)
        pron_repl += int(repl)
        pron_empty += int(empty)
        pron_details.append(
            {
                "category": case["category"],
                "text": text,
                "pred": pred,
                "clean_kana": clean,
                "replacement_char": repl,
                "empty": empty,
                "keyword_groups": case["groups"],
                "keyword_ok": keyword_ok,
            }
        )

    accent_details: list[dict] = []
    accent_ok_count = 0
    accent_repl = 0
    accent_empty = 0
    for text in JA_ACCENT_TEXTS:
        pred = engine.predict(text, "ja", "kana_accent")
        repl = "\ufffd" in pred
        empty = not pred.strip()
        has_phrase_sep = "/" in pred
        has_nucleus = "'" in pred
        clean_kana = is_clean_kana_output(pred, accent=True)
        ok = (not repl) and (not empty) and has_phrase_sep and has_nucleus and clean_kana
        accent_ok_count += int(ok)
        accent_repl += int(repl)
        accent_empty += int(empty)
        accent_details.append(
            {
                "text": text,
                "pred": pred,
                "replacement_char": repl,
                "empty": empty,
                "has_phrase_sep": has_phrase_sep,
                "has_accent_nucleus": has_nucleus,
                "clean_kana": clean_kana,
                "pass": ok,
            }
        )

    result = {
        "kana_pron": {
            "n": len(pron_details),
            "clean_kana": clean_count,
            "clean_pct": round(pct(clean_count, len(pron_details)), 2),
            "keyword_ok": keyword_ok_count,
            "keyword_pct": round(pct(keyword_ok_count, len(pron_details)), 2),
            "replacement_char_rows": pron_repl,
            "empty_rows": pron_empty,
            "details": pron_details,
        },
        "kana_accent": {
            "n": len(accent_details),
            "pass": accent_ok_count,
            "pass_pct": round(pct(accent_ok_count, len(accent_details)), 2),
            "replacement_char_rows": accent_repl,
            "empty_rows": accent_empty,
            "details": accent_details,
        },
    }
    print(
        f"[Gate 4] JA kana_pron: clean {clean_count}/{len(pron_details)} "
        f"({result['kana_pron']['clean_pct']:.2f}%), symbol-keyword "
        f"{keyword_ok_count}/{len(pron_details)} | U+FFFD={pron_repl} | "
        f"kana_accent pass {accent_ok_count}/{len(accent_details)} "
        f"({result['kana_accent']['pass_pct']:.2f}%)"
    )
    print("  kana_pron samples:")
    for d in pron_details[:8]:
        mark = "OK" if d["clean_kana"] else "FAIL"
        print(f"    [{mark}] {d['text']} => {d['pred']!r} keyword={d['keyword_ok']}")
    print("  kana_accent predictions:")
    for d in accent_details:
        mark = "OK" if d["pass"] else "FAIL"
        print(
            f"    [{mark}] {d['text']} => {d['pred']!r} "
            f"slash={d['has_phrase_sep']} nucleus={d['has_accent_nucleus']} "
            f"clean={d['clean_kana']}"
        )
    return result


# ---------------------------------------------------------------------------
# Gate 5: Spanish stress/punctuation & Portuguese clean UTF-8
# ---------------------------------------------------------------------------

ES_CASES: list[tuple[str, str]] = [
    ("inverted_question", "¿Qué tal?"),
    ("inverted_exclamation", "¡Hola mundo!"),
    ("multiword", "El niño come manzanas."),
    ("inverted_question", "¿Dónde está la biblioteca?"),
    ("multiword", "Mañana compraremos café y pan."),
    ("inverted_exclamation", "¡Qué hermosa canción!"),
    ("multiword", "El perro corre rápidamente."),
    ("inverted_question", "¿Cuántos años tienes?"),
    ("multiword", "Buenos días, señor García."),
    ("multiword", "La computadora funciona perfectamente."),
    ("multiword", "Este es un mensaje de prueba en español."),
]

ES_VOWELS = set("aeiouɐɛɪɔʊʌəɨɯɤøœæɑɒɜɝɚɵɘɞʉɤ")
ES_PUNCT = ".,!?;:\"'()[]{}¿¡"


def es_stress_stats(pred: str) -> tuple[int, int]:
    poly = 0
    stressed = 0
    for raw in pred.split():
        tok = raw.strip(ES_PUNCT)
        if not tok:
            continue
        # Ignore tokens that contain no phonetic letters (e.g. stray punctuation).
        if not any(ch.isalpha() for ch in tok):
            continue
        vowel_count = sum(1 for ch in tok if ch in ES_VOWELS)
        if vowel_count >= 2:
            poly += 1
            if "ˈ" in tok:
                stressed += 1
    return poly, stressed


def run_gate5_es_pt(engine: UniG2POnnx) -> tuple[dict, dict]:
    # --- Spanish ---
    es_details: list[dict] = []
    es_pass = 0
    es_repl = 0
    es_empty = 0
    es_poly = 0
    es_stressed = 0
    es_inverted_ok = 0
    es_inverted_total = 0
    for category, text in ES_CASES:
        pred = engine.predict(text, "es", "ipa")
        repl = "\ufffd" in pred
        empty = not pred.strip()
        punct_ok = True
        stripped_in = text.strip()
        stripped_pred = pred.strip()
        if "¿" in stripped_in:
            es_inverted_total += 1
            punct_ok = punct_ok and ("¿" in pred)
        if "¡" in stripped_in:
            es_inverted_total += 1
            punct_ok = punct_ok and ("¡" in pred)
        if stripped_in and stripped_in[-1] in ".!?":
            punct_ok = punct_ok and stripped_pred.endswith(stripped_in[-1])
        poly, stressed = es_stress_stats(pred)
        stress_ok = poly == 0 or stressed == poly
        if "¿" in stripped_in or "¡" in stripped_in:
            inverted_preserved = (
                ("¿" in pred if "¿" in stripped_in else True)
                and ("¡" in pred if "¡" in stripped_in else True)
            )
            es_inverted_ok += int(inverted_preserved)
        ok = (not repl) and (not empty) and punct_ok and stress_ok
        es_pass += int(ok)
        es_repl += int(repl)
        es_empty += int(empty)
        es_poly += poly
        es_stressed += stressed
        es_details.append(
            {
                "category": category,
                "text": text,
                "pred": pred,
                "replacement_char": repl,
                "empty": empty,
                "punct_ok": punct_ok,
                "polysyllabic_tokens": poly,
                "stressed_tokens": stressed,
                "stress_ok": stress_ok,
                "pass": ok,
            }
        )

    es_result = {
        "n": len(es_details),
        "pass": es_pass,
        "pass_pct": round(pct(es_pass, len(es_details)), 2),
        "replacement_char_rows": es_repl,
        "empty_rows": es_empty,
        "polysyllabic_tokens": es_poly,
        "stressed_tokens": es_stressed,
        "stress_pct": round(pct(es_stressed, es_poly), 2),
        "inverted_punctuation_preserved": es_inverted_ok,
        "inverted_punctuation_total": es_inverted_total,
        "details": es_details,
    }

    # --- Portuguese dictionary ---
    pt_path = ROOT / "data" / "benchmarks" / "pt_ipa_dict.jsonl"
    pt_rows = load_jsonl(pt_path)
    pt_bench_repl = 0
    pt_bench_empty = 0
    pt_bench_per_err = 0
    pt_bench_per_ref = 0
    pt_bench_repl_examples: list[dict] = []
    for row in pt_rows:
        pred = engine.predict(row["text"], "pt", "ipa")
        if "\ufffd" in pred:
            pt_bench_repl += 1
            if len(pt_bench_repl_examples) < 10:
                pt_bench_repl_examples.append(
                    {"text": row["text"], "expected": row["expected"], "pred": pred}
                )
        if not pred.strip():
            pt_bench_empty += 1
        p_chars = [c for c in pred if not c.isspace()]
        r_chars = [c for c in row["expected"] if not c.isspace()]
        pt_bench_per_err += edit_distance(p_chars, r_chars)
        pt_bench_per_ref += max(len(r_chars), 1)

    # --- Portuguese sentences ---
    pt_sentences = [
        "Olá, tudo bem?",
        "Não sei.",
        "Esta é uma mensagem de teste em português.",
        "O coração está batendo rápido.",
        "Você já almoçou?",
        "A informação é importante.",
        "Ele não gosta de café.",
        "Precisamos de mais atenção, por favor!",
        "São Paulo é uma cidade enorme.",
    ]
    pt_sent_details: list[dict] = []
    pt_sent_repl = 0
    pt_sent_empty = 0
    for text in pt_sentences:
        pred = engine.predict(text, "pt", "ipa")
        repl = "\ufffd" in pred
        empty = not pred.strip()
        pt_sent_repl += int(repl)
        pt_sent_empty += int(empty)
        pt_sent_details.append(
            {
                "text": text,
                "pred": pred,
                "replacement_char": repl,
                "empty": empty,
                "pass": not repl and not empty,
            }
        )

    pt_result = {
        "dictionary": {
            "n": len(pt_rows),
            "replacement_char_rows": pt_bench_repl,
            "empty_rows": pt_bench_empty,
            "per_1_minus_per": round(1.0 - pt_bench_per_err / max(pt_bench_per_ref, 1), 4),
            "replacement_char_examples": pt_bench_repl_examples,
        },
        "sentences": {
            "n": len(pt_sent_details),
            "pass": sum(int(d["pass"]) for d in pt_sent_details),
            "replacement_char_rows": pt_sent_repl,
            "empty_rows": pt_sent_empty,
            "details": pt_sent_details,
        },
    }

    print(
        f"[Gate 5a] ES stress/punctuation: pass {es_pass}/{len(es_details)} "
        f"({es_result['pass_pct']:.2f}%) | stressed poly tokens "
        f"{es_stressed}/{es_poly} ({es_result['stress_pct']:.2f}%) | "
        f"inverted punct {es_inverted_ok}/{es_inverted_total} | U+FFFD={es_repl}"
    )
    print("  ES predictions:")
    for d in es_details:
        mark = "OK" if d["pass"] else "FAIL"
        print(
            f"    [{mark}] {d['text']} => {d['pred']!r} "
            f"stress={d['stressed_tokens']}/{d['polysyllabic_tokens']} "
            f"punct={d['punct_ok']}"
        )
    print(
        f"[Gate 6] PT clean UTF-8: dict {len(pt_rows)} rows: U+FFFD={pt_bench_repl}, "
        f"empty={pt_bench_empty}, 1-PER={pt_result['dictionary']['per_1_minus_per']*100:.2f}% | "
        f"sentences: U+FFFD={pt_sent_repl}, empty={pt_sent_empty} "
        f"({pt_result['sentences']['pass']}/{len(pt_sent_details)} clean)"
    )
    for d in pt_sent_details[:5]:
        print(f"    {d['text']} => {d['pred']!r}")
    return es_result, pt_result


# ---------------------------------------------------------------------------
# Gate 6/7: Long-text chunking + override preservation
# ---------------------------------------------------------------------------

EN_LONG_PREFIX = "The quick brown fox jumps over the lazy dog. " * 4 + "Hi there. "
EN_SUFFIX_SENT = "This is a production test sentence for long text chunking. "
EN_LONG_SUFFIX = " " + EN_SUFFIX_SENT * 4

ZH_LONG_PREFIX = "今天天气很好，我们一起去公园散步。" * 11 + "你好。"
ZH_LONG_SUFFIX = "这个模型可以自动处理很长的中文文本。" * 7

JA_LONG_PREFIX = "今日はいい天気ですね。" * 17 + "はい。"
JA_LONG_SUFFIX = "明日は雨が降るでしょう。" * 16 + "私は毎朝コーヒーを飲みます。" * 2


def run_gate7_chunking_and_overrides(engine: UniG2POnnx) -> dict:
    cases = [
        {
            "name": "ja_350plus",
            "lang": "ja",
            "fmt": "kana_pron",
            "prefix": JA_LONG_PREFIX,
            "surface": "東京タワー",
            "reading": "とんとんたわー",
            "suffix": JA_LONG_SUFFIX,
            "min_chars": 350,
            "not_truncated": lambda pred, text: (
                len(pred) >= int(0.75 * len(text)) and pred.rstrip().endswith(".")
            ),
        },
        {
            "name": "en_400plus",
            "lang": "en",
            "fmt": "arpabet",
            "prefix": EN_LONG_PREFIX,
            "surface": "Kubernetes",
            "reading": "K OW1 B ER0",
            "suffix": EN_LONG_SUFFIX,
            "min_chars": 400,
            "not_truncated": lambda pred, text: (
                pred.count("/") >= int(0.70 * len(WORD_RE.findall(text)))
                and pred.rstrip().endswith(".")
            ),
        },
        {
            "name": "zh_300plus",
            "lang": "zh",
            "fmt": "pinyin",
            "prefix": ZH_LONG_PREFIX,
            "surface": "人工智能",
            "reading": "mou3 jia3 mo2 xing2",
            "suffix": ZH_LONG_SUFFIX,
            "min_chars": 300,
            "not_truncated": lambda pred, text: (
                len(pred.split()) >= int(0.75 * len(text))
                and pred.rstrip().endswith(("。", ".", "！", "!"))
            ),
        },
    ]

    details: list[dict] = []
    pass_count = 0
    override_ok_count = 0
    not_truncated_count = 0
    for case in cases:
        text = case["prefix"] + case["surface"] + case["suffix"]
        override_pos = len(case["prefix"])
        rule = OverrideRule(case["surface"], case["reading"])
        pred = engine.predict(text, case["lang"], case["fmt"], overrides=[rule])
        replacement = "\ufffd" in pred
        override_present = case["reading"] in pred
        not_truncated = bool(case["not_truncated"](pred, text))
        size_ok = len(text) >= case["min_chars"]
        pos_ok = 185 <= override_pos <= 195
        ok = (
            size_ok
            and pos_ok
            and override_present
            and not_truncated
            and not replacement
        )
        pass_count += int(ok)
        override_ok_count += int(override_present)
        not_truncated_count += int(not_truncated)
        details.append(
            {
                "name": case["name"],
                "lang": case["lang"],
                "fmt": case["fmt"],
                "input_chars": len(text),
                "min_chars": case["min_chars"],
                "override_surface": case["surface"],
                "override_reading": case["reading"],
                "override_char_index": override_pos,
                "override_position_ok": pos_ok,
                "prediction_chars": len(pred),
                "override_preserved": override_present,
                "not_truncated": not_truncated,
                "replacement_char": replacement,
                "pass": ok,
                "prediction_preview": pred[:200],
                "prediction_tail": pred[-200:],
            }
        )

    result = {
        "n": len(details),
        "pass": pass_count,
        "pass_pct": round(pct(pass_count, len(details)), 2),
        "override_preserved": override_ok_count,
        "not_truncated": not_truncated_count,
        "details": details,
    }
    print(
        f"[Gate 7] Long-text chunking & override: pass {pass_count}/{len(details)} | "
        f"override preserved {override_ok_count}/{len(details)} | "
        f"not truncated {not_truncated_count}/{len(details)}"
    )
    for d in details:
        mark = "OK" if d["pass"] else "FAIL"
        print(
            f"    [{mark}] {d['name']}: chars={d['input_chars']} "
            f"override@{d['override_char_index']} preserved={d['override_preserved']} "
            f"not_truncated={d['not_truncated']} out_chars={d['prediction_chars']} "
            f"repl={d['replacement_char']}"
        )
        print(f"      head: {d['prediction_preview']!r}")
        print(f"      tail: {d['prediction_tail']!r}")
    return result


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def build_summary(
    g1: dict,
    g2: dict,
    g3: dict,
    g4: dict,
    es: dict,
    pt: dict,
    g7: dict,
) -> list[dict]:
    homo_acc = g2["homographs"]["arpabet_acc_pct"]
    tech_acc = g2["tech_terms"]["pass_pct"]
    rows = [
        {
            "id": 1,
            "gate": "EN Invalid ARPAbet Rate",
            "status": "PASS"
            if g1["invalid_arpabet_pct"] < 0.1 and g1["replacement_char_rows"] == 0
            else "FAIL",
            "summary": (
                f"invalid={g1['invalid_arpabet_rows']}/{g1['n']} "
                f"({g1['invalid_arpabet_pct']:.4f}%), "
                f"U+FFFD={g1['replacement_char_rows']}, "
                f"1-PER={g1['per_1_minus_per']*100:.2f}%"
            ),
            "target": "invalid < 0.1%, 0 U+FFFD",
        },
        {
            "id": 2,
            "gate": "EN Homographs & Tech Proper Nouns",
            "status": "PASS"
            if homo_acc >= 90.0 and tech_acc >= 90.0 and g2["homographs"]["replacement_char_rows"] == 0
            else "FAIL",
            "summary": (
                f"homographs ARPAbet {g2['homographs']['arpabet_correct']}/{g2['homographs']['n']} "
                f"({homo_acc:.2f}%), IPA {g2['homographs']['ipa_correct']}/{g2['homographs']['n']} "
                f"({g2['homographs']['ipa_acc_pct']:.2f}%), "
                f"tech {g2['tech_terms']['correct']}/{g2['tech_terms']['n']} ({tech_acc:.2f}%)"
            ),
            "target": "homographs >= 90%, tech >= 90%",
        },
        {
            "id": 3,
            "gate": "ZH Numbers/Punctuation/Mixed Latin",
            "status": "PASS"
            if g3["pass"] == g3["n"]
            and g3["replacement_char_rows"] == 0
            and g3["empty_rows"] == 0
            and g3["malformed_rows"] == 0
            else "FAIL",
            "summary": (
                f"pass={g3['pass']}/{g3['n']} ({g3['pass_pct']:.2f}%), "
                f"U+FFFD={g3['replacement_char_rows']}, empty={g3['empty_rows']}, "
                f"malformed={g3['malformed_rows']}"
            ),
            "target": "100% valid, 0 U+FFFD/empty",
        },
        {
            "id": 4,
            "gate": "JA Symbols & Pitch Accent",
            "status": "PASS"
            if g4["kana_pron"]["clean_kana"] == g4["kana_pron"]["n"]
            and g4["kana_pron"]["keyword_ok"] == g4["kana_pron"]["n"]
            and g4["kana_accent"]["pass"] == g4["kana_accent"]["n"]
            and g4["kana_pron"]["replacement_char_rows"] == 0
            and g4["kana_accent"]["replacement_char_rows"] == 0
            else "FAIL",
            "summary": (
                f"kana_pron clean={g4['kana_pron']['clean_kana']}/{g4['kana_pron']['n']} "
                f"({g4['kana_pron']['clean_pct']:.2f}%), "
                f"symbol-keyword={g4['kana_pron']['keyword_ok']}/{g4['kana_pron']['n']} "
                f"({g4['kana_pron']['keyword_pct']:.2f}%), "
                f"kana_accent={g4['kana_accent']['pass']}/{g4['kana_accent']['n']} "
                f"({g4['kana_accent']['pass_pct']:.2f}%)"
            ),
            "target": "clean kana 100%, accent structure 100%",
        },
        {
            "id": 5,
            "gate": "ES Stress & Inverted Punctuation",
            "status": "PASS"
            if es["pass"] == es["n"]
            and es["replacement_char_rows"] == 0
            and es["inverted_punctuation_preserved"] == es["inverted_punctuation_total"]
            else "FAIL",
            "summary": (
                f"pass={es['pass']}/{es['n']} ({es['pass_pct']:.2f}%), "
                f"stress={es['stressed_tokens']}/{es['polysyllabic_tokens']} "
                f"({es['stress_pct']:.2f}%), "
                f"inverted={es['inverted_punctuation_preserved']}/"
                f"{es['inverted_punctuation_total']}, U+FFFD={es['replacement_char_rows']}"
            ),
            "target": "100% stress + punctuation, 0 U+FFFD",
        },
        {
            "id": 6,
            "gate": "PT Clean UTF-8",
            "status": "PASS"
            if pt["dictionary"]["replacement_char_rows"] == 0
            and pt["dictionary"]["empty_rows"] == 0
            and pt["sentences"]["replacement_char_rows"] == 0
            and pt["sentences"]["empty_rows"] == 0
            else "FAIL",
            "summary": (
                f"dict U+FFFD={pt['dictionary']['replacement_char_rows']}/"
                f"{pt['dictionary']['n']}, empty={pt['dictionary']['empty_rows']}, "
                f"1-PER={pt['dictionary']['per_1_minus_per']*100:.2f}%; "
                f"sentences U+FFFD={pt['sentences']['replacement_char_rows']}, "
                f"empty={pt['sentences']['empty_rows']} "
                f"({pt['sentences']['pass']}/{pt['sentences']['n']} clean)"
            ),
            "target": "0 U+FFFD, 0 empty",
        },
        {
            "id": 7,
            "gate": "Long-Text Chunking & Override",
            "status": "PASS"
            if g7["pass"] == g7["n"]
            else "FAIL",
            "summary": (
                f"pass={g7['pass']}/{g7['n']} ({g7['pass_pct']:.2f}%), "
                f"override={g7['override_preserved']}/{g7['n']}, "
                f"not_truncated={g7['not_truncated']}/{g7['n']}"
            ),
            "target": "100% preserved & not truncated",
        },
    ]
    return rows


def print_summary_table(summary: list[dict]) -> None:
    print("\n" + "=" * 118)
    print("UTAUTTS REAL-WORLD PRODUCTION GATE SUMMARY (v0.2.0 audit)")
    print("=" * 118)
    print(f"{'#':<2} {'Gate':<37} {'Status':<7} {'Observed metrics'}")
    print("-" * 118)
    for row in summary:
        print(f"{row['id']:<2} {row['gate']:<37} {row['status']:<7} {row['summary']}")
    print("-" * 118)
    passed = sum(1 for r in summary if r["status"] == "PASS")
    print(f"Overall: {passed}/{len(summary)} gates PASS")
    print("=" * 118)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to standalone unig2p ONNX model")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report")
    args = parser.parse_args()

    model_path = Path(args.model)
    engine = UniG2POnnx.from_file(model_path)
    print(f"Loaded model: {model_path}")
    print(
        f"Model meta: arch={engine.meta.get('arch')} | "
        f"enc_max_len={engine.enc_max_len} | "
        f"langs={sorted(engine.langs)} | formats={sorted(engine.formats)}"
    )

    g1 = run_gate1_en_invalid_arpabet(engine)
    g2 = run_gate2_en_homographs_and_tech(engine)
    g3 = run_gate3_zh_practical(engine)
    g4 = run_gate4_ja_symbols_and_accent(engine)
    es, pt = run_gate5_es_pt(engine)
    g7 = run_gate7_chunking_and_overrides(engine)

    summary = build_summary(g1, g2, g3, g4, es, pt, g7)
    print_summary_table(summary)

    report = {
        "model": str(model_path),
        "model_meta": {
            "arch": engine.meta.get("arch"),
            "enc_max_len": engine.enc_max_len,
            "langs": sorted(engine.langs),
            "formats": sorted(engine.formats),
        },
        "summary": summary,
        "gates": {
            "gate1_en_invalid_arpabet": g1,
            "gate2_en_homographs_and_tech": g2,
            "gate3_zh_practical": g3,
            "gate4_ja_symbols_and_accent": g4,
            "gate5_es_stress_and_punctuation": es,
            "gate6_pt_clean_utf8": pt,
            "gate7_long_text_chunking_and_override": g7,
        },
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Saved JSON report: {args.out}")


if __name__ == "__main__":
    main()
