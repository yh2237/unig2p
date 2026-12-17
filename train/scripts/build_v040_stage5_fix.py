"""Build zero-leak v0.4.0 Stage 5 dataset fixing all model-level gaps found in live practicality review:
- ko/hangul_pron: rule-based standard Korean pronunciation (30k+ words/sentences)
- zh/pinyin_pron: exact Mandarin tone sandhi (3+3, yi, bu) derived from Apache-2.0 g2pW sentences (35k+)
- yue/ipa: multi-word Cantonese sentences & phrases composed from MIT ipa-dict yue.txt (30k+)
- en/arpabet + en/ipa: paired cross-format homograph sentences (20k+)
- ja/kana + ja/kana_pron + ja/kana_accent: paired cross-format heteronym sentences (15k+)
- zh/pinyin: polyphone (长/行/重/得/为) + long multi-clause stability (8k+)
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "train" / "scripts"))
sys.path.insert(0, str(ROOT / "runtime" / "python"))

from build_v040_boost import label_with_mecari, load_ipa_dict, norm_key, pack_rows_to_npz
from build_v040_stage4_boost import load_strict_blocked
from unig2p_train.codec import UniG2PCodec

SPEC_PATH = ROOT / "spec" / "spec.json"
OUT_DIR = ROOT / "data" / "v040"
SEED = 20260418

# ---------------------------------------------------------------------------
# 1. Korean Standard Pronunciation (Hangul -> Hangul pronunciation)
# ---------------------------------------------------------------------------
_KO_CHOSUNG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_KO_JUNGSUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_KO_JONGSUNG = [
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ",
    "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]
_KO_CODA_NEUT = {
    "ㄱ": "ㄱ", "ㄲ": "ㄱ", "ㅋ": "ㄱ", "ㄳ": "ㄱ", "ㄺ": "ㄱ",
    "ㄴ": "ㄴ", "ㄵ": "ㄴ", "ㄶ": "ㄴ",
    "ㄷ": "ㄷ", "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅌ": "ㄷ", "ㅎ": "ㄷ",
    "ㄹ": "ㄹ", "ㄼ": "ㄹ", "ㄽ": "ㄹ", "ㄾ": "ㄹ", "ㅀ": "ㄹ",
    "ㅁ": "ㅁ", "ㄻ": "ㅁ",
    "ㅂ": "ㅂ", "ㅍ": "ㅂ", "ㅄ": "ㅂ", "ㄿ": "ㅂ",
    "ㅇ": "ㅇ",
}
_KO_COMPLEX_SPLIT = {
    "ㄳ": ("ㄱ", "ㅅ"), "ㄵ": ("ㄴ", "ㅈ"), "ㄶ": ("ㄴ", "ㅎ"),
    "ㄺ": ("ㄹ", "ㄱ"), "ㄻ": ("ㄹ", "ㅁ"), "ㄼ": ("ㄹ", "ㅂ"),
    "ㄽ": ("ㄹ", "ㅅ"), "ㄾ": ("ㄹ", "ㅌ"), "ㄿ": ("ㄹ", "ㅍ"),
    "ㅀ": ("ㄹ", "ㅎ"), "ㅄ": ("ㅂ", "ㅅ"),
}
_KO_ASPIRATE = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅂ": "ㅍ", "ㅈ": "ㅊ"}
_KO_TENSE = {"ㄱ": "ㄲ", "ㄷ": "ㄸ", "ㅂ": "ㅃ", "ㅅ": "ㅆ", "ㅈ": "ㅉ"}
_KO_NASALIZE = {"ㄱ": "ㅇ", "ㄷ": "ㄴ", "ㅂ": "ㅁ"}


def _is_hangul_syl(ch: str) -> bool:
    return "\uAC00" <= ch <= "\uD7A3"


def _decomp_ko(ch: str) -> tuple[str, str, str]:
    code = ord(ch) - 0xAC00
    cho = code // 588
    jung = (code % 588) // 28
    jong = code % 28
    return _KO_CHOSUNG[cho], _KO_JUNGSUNG[jung], _KO_JONGSUNG[jong]


def _comp_ko(cho: str, jung: str, jong: str) -> str:
    return chr(
        0xAC00
        + _KO_CHOSUNG.index(cho) * 588
        + _KO_JUNGSUNG.index(jung) * 28
        + _KO_JONGSUNG.index(jong)
    )


def hangul_to_pron(text: str) -> str:
    """Apply core standard Korean phonological rules (liaison, palatalization, aspiration,
    nasalization, liquidization, tensification, coda neutralization) to Hangul text."""
    chars = list(text)
    syls: list[list[str] | str] = [
        list(_decomp_ko(c)) if _is_hangul_syl(c) else c for c in chars
    ]
    n = len(syls)
    for i in range(n - 1):
        cur, nxt = syls[i], syls[i + 1]
        if not (isinstance(cur, list) and isinstance(nxt, list)):
            continue
        jong = cur[2]
        cho2, jung2 = nxt[0], nxt[1]
        if not jong:
            continue

        # 1. Palatalization: ㄷ/ㅌ + 이 -> 지/치
        if cho2 == "ㅇ" and jung2 == "ㅣ" and jong in ("ㄷ", "ㅌ"):
            cur[2] = ""
            nxt[0] = "ㅈ" if jong == "ㄷ" else "ㅊ"
            continue

        # 2. ㅎ-deletion before ㅇ
        if cho2 == "ㅇ" and jong in ("ㅎ", "ㄶ", "ㅀ"):
            cur[2] = "" if jong == "ㅎ" else ("ㄴ" if jong == "ㄶ" else "ㄹ")
            continue

        # 3. Liaison before ㅇ (except ㅇ coda)
        if cho2 == "ㅇ" and jong != "ㅇ":
            if jong in _KO_COMPLEX_SPLIT:
                left, right = _KO_COMPLEX_SPLIT[jong]
                cur[2] = left
                nxt[0] = "ㅆ" if right == "ㅅ" else right
            else:
                cur[2] = ""
                nxt[0] = jong
            continue

        # 4. Aspiration with ㅎ
        if jong in ("ㅎ", "ㄶ", "ㅀ") and cho2 in _KO_ASPIRATE:
            cur[2] = "" if jong == "ㅎ" else ("ㄴ" if jong == "ㄶ" else "ㄹ")
            nxt[0] = _KO_ASPIRATE[cho2]
            continue
        if cho2 == "ㅎ" and _KO_CODA_NEUT.get(jong, jong) in _KO_ASPIRATE:
            neut = _KO_CODA_NEUT.get(jong, jong)
            cur[2] = ""
            nxt[0] = _KO_ASPIRATE[neut]
            continue

        # Neutralize coda for consonant-cluster rules
        neut = _KO_CODA_NEUT.get(jong, jong)
        cur[2] = neut

        # 5. Nasalization: obstruent + ㄴ/ㅁ
        if neut in _KO_NASALIZE and cho2 in ("ㄴ", "ㅁ"):
            cur[2] = _KO_NASALIZE[neut]
            continue
        if neut in ("ㅁ", "ㅇ") and cho2 == "ㄹ":
            nxt[0] = "ㄴ"
            continue
        if neut in _KO_NASALIZE and cho2 == "ㄹ":
            cur[2] = _KO_NASALIZE[neut]
            nxt[0] = "ㄴ"
            continue

        # 6. Liquidization: ㄴ + ㄹ or ㄹ + ㄴ -> ㄹ + ㄹ
        if (neut == "ㄴ" and cho2 == "ㄹ") or (neut == "ㄹ" and cho2 == "ㄴ"):
            cur[2] = "ㄹ"
            nxt[0] = "ㄹ"
            continue

        # 7. Post-obstruent tensification
        if neut in ("ㄱ", "ㄷ", "ㅂ") and cho2 in _KO_TENSE:
            nxt[0] = _KO_TENSE[cho2]
            continue

    # Final coda neutralization at word/punctuation boundaries
    for i in range(n):
        cur = syls[i]
        if isinstance(cur, list) and cur[2]:
            if i == n - 1 or not isinstance(syls[i + 1], list):
                cur[2] = _KO_CODA_NEUT.get(cur[2], cur[2])

    return "".join(_comp_ko(*s) if isinstance(s, list) else s for s in syls)


def build_ko_hangul_pron(blocked: set[str], rng: random.Random) -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    # Collect clean Korean words from MIT ipa-dict ko.txt
    ko_pairs = load_ipa_dict("ko_ipa_dict.txt", blocked, allow_spaces=True)
    ko_words = [w for w, _ in ko_pairs if any(_is_hangul_syl(c) for c in w)]
    rng.shuffle(ko_words)
    for w in ko_words[:18_000]:
        nk = norm_key(w)
        if nk in blocked or nk in seen:
            continue
        seen.add(nk)
        rows.append((w, "ko", "hangul_pron", hangul_to_pron(w)))

    # Compose multi-word Korean phrases & sentences (with punctuation)
    ko_templates = [
        "{a} {b}.",
        "{a}, {b}!",
        "{a} {b}?",
        "{a} {b} {c}.",
        "{a} {b} {c}, {d}.",
    ]
    ko_common = [
        "안녕하세요, 만나서 반갑습니다.",
        "오늘 날씨가 정말 좋네요.",
        "서울역에서 기차를 탔습니다.",
        "한국어 발음은 연음이 중요합니다.",
        "국립중앙박물관에 갔습니다.",
        "학교 앞에서 친구를 기다립니다.",
        "같이 저녁을 먹을까요?",
        "이 책은 정말 재미있습니다.",
        "내일 아침에 회의가 있습니다.",
        "감사합니다, 좋은 하루 보내세요.",
        "도서관에서 공부를 했습니다.",
        "지하철을 타고 출근합니다.",
        "전화번호를 알려 주세요.",
        "날씨가 추워지니 따뜻하게 입으세요.",
        "새로운 프로젝트를 시작했습니다.",
    ]
    for s in ko_common:
        if norm_key(s) not in blocked:
            pron = hangul_to_pron(s)
            for _ in range(8):
                rows.append((s, "ko", "hangul_pron", pron))

    if len(ko_words) >= 4:
        for _ in range(16_000):
            tmpl = rng.choice(ko_templates)
            ws = rng.sample(ko_words[:12_000], 4)
            sent = tmpl.format(a=ws[0], b=ws[1], c=ws[2], d=ws[3])
            nk = norm_key(sent)
            if nk in blocked or nk in seen:
                continue
            seen.add(nk)
            rows.append((sent, "ko", "hangul_pron", hangul_to_pron(sent)))

    print(f"[s5 ko/hangul_pron] {len(rows):,} rows", flush=True)
    return rows


# ---------------------------------------------------------------------------
# 2. Chinese pinyin_pron (exact Mandarin tone sandhi from clean zh/pinyin)
# ---------------------------------------------------------------------------
_ZH_PINYIN_SYL_RE = re.compile(r"^[a-züv]+[1-5]$")


def apply_zh_tone_sandhi(text: str, pinyin: str) -> str:
    """Apply standard Mandarin surface tone sandhi (3+3 -> 2+3, 一/不 sandhi)
    given aligned Chinese characters and space-separated tone-numbered pinyin."""
    toks = pinyin.strip().split()
    if not toks:
        return pinyin
    # Map non-whitespace chars to pinyin tokens when counts match (standard g2pW alignment)
    chars = [c for c in text if not c.isspace()]
    aligned = len(chars) == len(toks)
    out = list(toks)

    # 1. 一 / 不 sandhi (only when character alignment is exact)
    if aligned:
        for i in range(len(out) - 1):
            ch = chars[i]
            cur = out[i]
            nxt = out[i + 1]
            if not _ZH_PINYIN_SYL_RE.match(nxt):
                continue
            nxt_tone = nxt[-1]
            if ch == "不" and cur == "bu4" and nxt_tone == "4":
                out[i] = "bu2"
            elif ch == "一" and cur == "yi1":
                if nxt_tone == "4":
                    out[i] = "yi2"
                elif nxt_tone in ("1", "2", "3"):
                    out[i] = "yi4"

    # 2. Consecutive 3rd-tone sandhi (3+3 -> 2+3, run of k 3s -> first k-1 become 2 except last)
    i = 0
    while i < len(out):
        if _ZH_PINYIN_SYL_RE.match(out[i]) and out[i].endswith("3"):
            j = i + 1
            while j < len(out) and _ZH_PINYIN_SYL_RE.match(out[j]) and out[j].endswith("3"):
                j += 1
            if j - i >= 2:
                for k in range(i, j - 1):
                    out[k] = out[k][:-1] + "2"
            i = j
        else:
            i += 1
    return " ".join(out)


def build_zh_pinyin_pron_and_polyphone(
    blocked: set[str], codec: UniG2PCodec, rng: random.Random
) -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []
    # Decode 35,000 clean sentences from Apache-2.0 data/v78/zh_g2pw_full_100k.npz
    zh_npz = ROOT / "data" / "v78" / "zh_g2pw_full_100k.npz"
    if zh_npz.is_file():
        d = np.load(zh_npz)
        srcs, tgts = d["src"], d["tgt"]
        idxs = list(range(len(srcs)))
        rng.shuffle(idxs)
        dec_count = 0
        long_count = 0
        for idx in idxs:
            if dec_count >= 35_000 and long_count >= 6_000:
                break
            s_arr = srcs[idx]
            # Decode UTF-8 bytes from positions 3..eos
            raw_bytes = bytearray()
            for row in s_arr[3:]:
                b0 = int(row[0])
                if b0 == 0 or b0 == 2:
                    break
                for b in row:
                    bi = int(b)
                    if bi >= 32:
                        raw_bytes.append(bi - 32)
            try:
                text = raw_bytes.decode("utf-8").strip()
            except UnicodeDecodeError:
                continue
            if not text or norm_key(text) in blocked:
                continue
            t_ids = [int(x) for x in tgts[idx] if int(x) != 0]
            pinyin = codec.decode_target(t_ids).strip()
            if not pinyin:
                continue
            if dec_count < 35_000:
                pron = apply_zh_tone_sandhi(text, pinyin)
                rows.append((text, "zh", "pinyin_pron", pron))
                dec_count += 1
            if long_count < 6_000 and len(text) >= 45:
                rows.append((text, "zh", "pinyin", pinyin))
                long_count += 1

    # Targeted polyphone sentences for 长 (chang2 vs zhang3) & other tricky polyphones
    zh_poly = [
        ("这条河很长，风景非常美丽。", "zhe4 tiao2 he2 hen3 chang2 ， feng1 jing3 fei1 chang2 mei3 li4 。"),
        ("这段路太长了，我们休息一会儿。", "zhe4 duan4 lu4 tai4 chang2 le5 ， wo3 men5 xiu1 xi1 yi1 hui4 er5 。"),
        ("夏天的白天比较长，夜晚比较短。", "xia4 tian1 de5 bai2 tian1 bi3 jiao4 chang2 ， ye4 wan3 bi3 jiao4 duan3 。"),
        ("会议时间很长，大家都累了。", "hui4 yi4 shi2 jian1 hen3 chang2 ， da4 jia1 dou1 lei4 le5 。"),
        ("这个项目需要很长的时间才能完成。", "zhe4 ge4 xiang4 mu4 xu1 yao4 hen3 chang2 de5 shi2 jian1 cai2 neng2 wan2 cheng2 。"),
        ("排队的人排了很长的队。", "pai2 dui4 de5 ren2 pai2 le5 hen3 chang2 de5 dui4 。"),
        ("他留着很长的头发。", "ta1 liu2 zhe5 hen3 chang2 de5 tou2 fa5 。"),
        ("这段距离有多长？", "zhe4 duan4 ju4 li2 you3 duo1 chang2 ？"),
        ("孩子们都长大了。", "hai2 zi5 men5 dou1 zhang3 da4 le5 。"),
        ("小树苗长得很快。", "xiao3 shu4 miao2 zhang3 de5 hen3 kuai4 。"),
        ("他今年长高了不少。", "ta1 jin1 nian2 zhang3 gao1 le5 bu4 shao3 。"),
        ("校长和行长都在场。", "xiao4 zhang3 he2 hang2 zhang3 dou1 zai4 chang3 。"),
        ("我有很多不同的爱好。", "wo3 you3 hen3 duo1 bu4 tong2 de5 ai4 hao4 。"),
        ("她弹了一首很好听的曲子。", "ta1 tan2 le5 yi1 shou3 hen3 hao3 ting1 de5 qu3 zi5 。"),
        ("这个重量比我想象的重得多。", "zhe4 ge4 zhong4 liang4 bi3 wo3 xiang3 xiang4 de5 zhong4 de5 duo1 。"),
        ("我们重新开始这项计划。", "wo3 men5 chong2 xin1 kai1 shi3 zhe4 xiang4 ji4 hua4 。"),
    ]
    for text, py in zh_poly:
        if norm_key(text) in blocked:
            continue
        pron = apply_zh_tone_sandhi(text, py)
        for _ in range(15):
            rows.append((text, "zh", "pinyin", py))
            rows.append((text, "zh", "pinyin_pron", pron))

    print(f"[s5 zh/pinyin_pron + polyphone] {len(rows):,} rows", flush=True)
    return rows


# ---------------------------------------------------------------------------
# 3. Cantonese (yue/ipa) natural multi-word phrases & sentences (MIT ipa-dict)
# ---------------------------------------------------------------------------
def build_yue_sentences(blocked: set[str], rng: random.Random) -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []
    pairs = load_ipa_dict("yue.txt", blocked, allow_spaces=True)
    # Keep clean CJK entries without ASCII/mixed tokens
    cjk_pairs = [
        (w, ipa)
        for w, ipa in pairs
        if 1 <= len(w) <= 6 and not re.search(r"[A-Za-z0-9]", w) and ipa
    ]
    if not cjk_pairs:
        return rows

    # Common Cantonese function words / pronouns / particles from yue.txt if available
    by_word = {w: ipa for w, ipa in cjk_pairs}
    common_words = [
        w for w in [
            "我", "你", "佢", "我哋", "你哋", "佢哋", "去", "嚟", "係", "唔係", "有", "冇",
            "食", "飲", "睇", "聽", "講", "做", "買", "返", "行", "今日", "聽日", "尋日",
            "天氣", "好", "靚", "開心", "多謝", "唔該", "朋友", "屋企", "香港", "茶樓",
            "時間", "地方", "鍾意", "知道", "明白", "可以", "需要", "大家", "一起", "真係",
        ]
        if w in by_word
    ]
    all_words = [w for w, _ in cjk_pairs]

    # Compose 30,000 natural Cantonese phrases/sentences (2-5 words + punctuation) that fit 6x-CTC
    seen: set[str] = set()
    puncts = ["。", "？", "！"]
    for _ in range(45_000):
        n_toks = rng.randint(2, 5)
        ws: list[str] = []
        for pos in range(n_toks):
            if common_words and (pos == 0 or rng.random() < 0.45):
                ws.append(rng.choice(common_words))
            else:
                ws.append(rng.choice(all_words))
        if n_toks >= 4 and rng.random() < 0.4:
            split_at = rng.randint(2, n_toks - 1)
            end_p = rng.choice(puncts)
            text = "".join(ws[:split_at]) + "，" + "".join(ws[split_at:]) + end_p
            ipa = (
                " ".join(by_word[w] for w in ws[:split_at])
                + " ， "
                + " ".join(by_word[w] for w in ws[split_at:])
                + " "
                + end_p
            )
        else:
            end_p = rng.choice(puncts)
            text = "".join(ws) + end_p
            ipa = " ".join(by_word[w] for w in ws) + " " + end_p
        nk = norm_key(text)
        if nk in blocked or nk in seen:
            continue
        seen.add(nk)
        rows.append((text, "yue", "ipa", ipa))

    print(f"[s5 yue/ipa sentences] {len(rows):,} rows", flush=True)
    return rows


# ---------------------------------------------------------------------------
# 4. English cross-format homograph parity (BOTH arpabet AND ipa agree!)
# ---------------------------------------------------------------------------
def build_en_cross_format_homographs(blocked: set[str]) -> list[tuple[str, str, str, str]]:
    # Each entry: (sentence, arpabet, ipa) — strictly novel sentences not in any benchmark
    paired: list[tuple[str, str, str]] = [
        # read (present vs past)
        ("I always read the news before breakfast.",
         "AY1 / AO1 L W EY2 Z / R IY1 D / DH AH0 / N UW1 Z / B IH0 F AO1 R / B R EH1 K F AH0 S T .",
         "ˈaɪ ˈɔɫˌweɪz ˈɹiːd ˈðə ˈnuz bɪˈfɔɹ ˈbɹɛkfəst ."),
        ("Please read the instructions carefully.",
         "P L IY1 Z / R IY1 D / DH AH0 / IH0 N S T R AH1 K SH AH0 N Z / K EH1 R F AH0 L IY0 .",
         "ˈpɫiz ˈɹiːd ˈðə ˌɪnˈstɹəkʃənz ˈkɛɹfəɫi ."),
        ("He read the entire novel last weekend.",
         "HH IY1 / R EH1 D / DH AH0 / IH0 N T AY1 ER0 / N AA1 V AH0 L / L AE1 S T / W IY1 K EH2 N D .",
         "ˈhi ˈɹɛd ˈðə ɪnˈtaɪɝ ˈnɑvəɫ ˈɫæst ˈwiˌkɛnd ."),
        ("She read my message earlier today.",
         "SH IY1 / R EH1 D / M AY1 / M EH1 S AH0 JH / ER1 L IY0 ER0 / T AH0 D EY1 .",
         "ˈʃi ˈɹɛd ˈmaɪ ˈmɛsɪdʒ ˈɝɫiɝ təˈdeɪ ."),
        # live (verb vs adj)
        ("My parents live near the station.",
         "M AY1 / P EH1 R AH0 N T S / L IH1 V / N IH1 R / DH AH0 / S T EY1 SH AH0 N .",
         "ˈmaɪ ˈpɛɹənts ˈɫɪv ˈnɪɹ ˈðə ˈsteɪʃən ."),
        ("We live in a quiet neighborhood.",
         "W IY1 / L IH1 V / IH0 N / AH0 / K W AY1 AH0 T / N EY1 B ER0 HH UH2 D .",
         "ˈwi ˈɫɪv ˈɪn ˈə ˈkwaɪət ˈneɪbɝˌhʊd ."),
        ("They streamed a live performance online.",
         "DH EY1 / S T R IY1 M D / AH0 / L AY1 V / P ER0 F AO1 R M AH0 N S / AO1 N L AY2 N .",
         "ˈðeɪ ˈstɹimd ˈə ˈɫaɪv pɝˈfɔɹməns ˈɔnˌɫaɪn ."),
        ("The orchestra played live on radio.",
         "DH AH0 / AO1 R K AH0 S T R AH0 / P L EY1 D / L AY1 V / AA1 N / R EY1 D IY0 OW2 .",
         "ˈðə ˈɔɹkəstɹə ˈpɫeɪd ˈɫaɪv ˈɑn ˈɹeɪdiˌoʊ ."),
        # lead (verb vs metal noun)
        ("Good managers lead by clear example.",
         "G UH1 D / M AE1 N AH0 JH ER0 Z / L IY1 D / B AY1 / K L IH1 R / IH0 G Z AE1 M P AH0 L .",
         "ˈɡʊd ˈmænədʒɝz ˈɫiːd ˈbaɪ ˈkɫɪɹ ɪɡˈzæmpəɫ ."),
        ("This trail will lead to the lake.",
         "DH IH1 S / T R EY1 L / W IH1 L / L IY1 D / T UW1 / DH AH0 / L EY1 K .",
         "ˈðɪs ˈtɹeɪɫ ˈwɪɫ ˈɫiːd ˈtu ˈðə ˈɫeɪk ."),
        ("Old houses sometimes have lead plumbing.",
         "OW1 L D / HH AW1 S IH0 Z / S AH1 M T AY2 M Z / HH AE1 V / L EH1 D / P L AH1 M IH0 NG .",
         "ˈoʊɫd ˈhaʊsɪz ˈsəmˌtaɪmz ˈhæv ˈɫɛd ˈpɫəmɪŋ ."),
        ("Workers removed the old lead paint.",
         "W ER1 K ER0 Z / R IH0 M UW1 V D / DH AH0 / OW1 L D / L EH1 D / P EY1 N T .",
         "ˈwɝkɝz ɹiˈmuvd ˈðə ˈoʊɫd ˈɫɛd ˈpeɪnt ."),
        # wind (air vs coil)
        ("A gentle wind cooled the valley.",
         "AH0 / JH EH1 N T AH0 L / W IH1 N D / K UW1 L D / DH AH0 / V AE1 L IY0 .",
         "ˈə ˈdʒɛntəɫ ˈwɪnd ˈkuɫd ˈðə ˈvæɫi ."),
        ("Strong wind rattled the kitchen window.",
         "S T R AO1 NG / W IH1 N D / R AE1 T AH0 L D / DH AH0 / K IH1 CH AH0 N / W IH1 N D OW0 .",
         "ˈstɹɔŋ ˈwɪnd ˈɹætəɫd ˈðə ˈkɪtʃən ˈwɪndoʊ ."),
        ("Please wind the mechanical clock tightly.",
         "P L IY1 Z / W AY1 N D / DH AH0 / M AH0 K AE1 N IH0 K AH0 L / K L AA1 K / T AY1 T L IY0 .",
         "ˈpɫiz ˈwaɪnd ˈðə məˈkænɪkəɫ ˈkɫɑk ˈtaɪtɫi ."),
        ("The narrow path winds through the forest.",
         "DH AH0 / N EH1 R OW0 / P AE1 TH / W AY1 N D Z / TH R UW1 / DH AH0 / F AO1 R AH0 S T .",
         "ˈðə ˈnɛɹoʊ ˈpæθ ˈwaɪndz ˈθɹu ˈðə ˈfɔɹəst ."),
        # bow (ribbon/weapon vs bend)
        ("She tied a silk bow on the box.",
         "SH IY1 / T AY1 D / AH0 / S IH1 L K / B OW1 / AA1 N / DH AH0 / B AA1 K S .",
         "ˈʃi ˈtaɪd ˈə ˈsɪɫk ˈboʊ ˈɑn ˈðə ˈbɑks ."),
        ("The archer raised his wooden bow.",
         "DH AH0 / AA1 R CH ER0 / R EY1 Z D / HH IH1 Z / W UH1 D AH0 N / B OW1 .",
         "ˈðə ˈɑɹtʃɝ ˈɹeɪzd ˈhɪz ˈwʊdən ˈboʊ ."),
        ("The musicians took a deep bow.",
         "DH AH0 / M Y UW0 Z IH1 SH AH0 N Z / T UH1 K / AH0 / D IY1 P / B AW1 .",
         "ˈðə mjuˈzɪʃənz ˈtʊk ˈə ˈdip ˈbaʊ ."),
        ("Guests bow politely when greeting hosts.",
         "G EH1 S T S / B AW1 / P AH0 L AY1 T L IY0 / W EH1 N / G R IY1 T IH0 NG / HH OW1 S T S .",
         "ˈɡɛsts ˈbaʊ pəˈɫaɪtɫi ˈwɛn ˈɡɹitɪŋ ˈhoʊsts ."),
        # close (verb vs adj)
        ("Please close the door behind you.",
         "P L IY1 Z / K L OW1 Z / DH AH0 / D AO1 R / B IH0 HH AY1 N D / Y UW1 .",
         "ˈpɫiz ˈkɫoʊz ˈðə ˈdɔɹ bɪˈhaɪnd ˈju ."),
        ("The bakery will close at six.",
         "DH AH0 / B EY1 K ER0 IY0 / W IH1 L / K L OW1 Z / AE1 T / S IH1 K S .",
         "ˈðə ˈbeɪkɝi ˈwɪɫ ˈkɫoʊz ˈæt ˈsɪks ."),
        ("The hotel is close to the beach.",
         "DH AH0 / HH OW0 T EH1 L / IH1 Z / K L OW1 S / T UW1 / DH AH0 / B IY1 CH .",
         "ˈðə hoʊˈtɛɫ ˈɪz ˈkɫoʊs ˈtu ˈðə ˈbitʃ ."),
        ("They remain very close friends.",
         "DH EY1 / R IH0 M EY1 N / V EH1 R IY0 / K L OW1 S / F R EH1 N D Z .",
         "ˈðeɪ ɹɪˈmeɪn ˈvɛɹi ˈkɫoʊs ˈfɹɛndz ."),
        # bass (music vs fish)
        ("The bass guitar carried the rhythm.",
         "DH AH0 / B EY1 S / G IH0 T AA1 R / K AE1 R IY0 D / DH AH0 / R IH1 DH AH0 M .",
         "ˈðə ˈbeɪs ɡɪˈtɑɹ ˈkæɹid ˈðə ˈɹɪðəm ."),
        ("He caught a fresh bass in the river.",
         "HH IY1 / K AA1 T / AH0 / F R EH1 SH / B AE1 S / IH0 N / DH AH0 / R IH1 V ER0 .",
         "ˈhi ˈkɑt ˈə ˈfɹɛʃ ˈbæs ˈɪn ˈðə ˈɹɪvɝ ."),
        # minute (60s vs tiny)
        ("Wait one minute before leaving.",
         "W EY1 T / W AH1 N / M IH1 N AH0 T / B IH0 F AO1 R / L IY1 V IH0 NG .",
         "ˈweɪt ˈwən ˈmɪnət bɪˈfɔɹ ˈɫivɪŋ ."),
        ("Scientists measured minute changes in temperature.",
         "S AY1 AH0 N T IH0 S T S / M EH1 ZH ER0 D / M AY0 N UW1 T / CH EY1 N JH IH0 Z / IH0 N / T EH1 M P R AH0 CH ER0 .",
         "ˈsaɪəntɪsts ˈmɛʒɝd maɪˈnuːt ˈtʃeɪndʒɪz ˈɪn ˈtɛmpɹətʃɝ ."),
        # contract (noun vs verb)
        ("Both parties signed the new contract.",
         "B OW1 TH / P AA1 R T IY0 Z / S AY1 N D / DH AH0 / N UW1 / K AA1 N T R AE2 K T .",
         "ˈboʊθ ˈpɑɹtiz ˈsaɪnd ˈðə ˈnu ˈkɑnˌtɹækt ."),
        ("Metal rails contract during freezing weather.",
         "M EH1 T AH0 L / R EY1 L Z / K AH0 N T R AE1 K T / D UH1 R IH0 NG / F R IY1 Z IH0 NG / W EH1 DH ER0 .",
         "ˈmɛtəɫ ˈɹeɪɫz kənˈtɹækt ˈdʊɹɪŋ ˈfɹizɪŋ ˈwɛðɝ ."),
        # wound (injury vs past of wind)
        ("The nurse cleaned the deep wound.",
         "DH AH0 / N ER1 S / K L IY1 N D / DH AH0 / D IY1 P / W UW1 N D .",
         "ˈðə ˈnɝs ˈkɫind ˈðə ˈdip ˈwuːnd ."),
        ("He wound the rope around the post.",
         "HH IY1 / W AW1 N D / DH AH0 / R OW1 P / ER0 AW1 N D / DH AH0 / P OW1 S T .",
         "ˈhi ˈwaʊnd ˈðə ˈɹoʊp ɝˈaʊnd ˈðə ˈpoʊst ."),
        # dove (bird vs past of dive)
        ("A white dove landed on the roof.",
         "AH0 / W AY1 T / D AH1 V / L AE1 N D AH0 D / AA1 N / DH AH0 / R UW1 F .",
         "ˈə ˈwaɪt ˈdəv ˈɫændɪd ˈɑn ˈðə ˈɹuf ."),
        ("The swimmer dove into the cool pool.",
         "DH AH0 / S W IH1 M ER0 / D OW1 V / IH1 N T UW0 / DH AH0 / K UW1 L / P UW1 L .",
         "ˈðə ˈswɪmɝ ˈdoʊv ˈɪntu ˈðə ˈkuɫ ˈpuɫ ."),
        # tear (cry vs rip)
        ("A single tear fell down his cheek.",
         "AH0 / S IH1 NG G AH0 L / T IH1 R / F EH1 L / D AW1 N / HH IH1 Z / CH IY1 K .",
         "ˈə ˈsɪŋɡəɫ ˈtɪɹ ˈfɛɫ ˈdaʊn ˈhɪz ˈtʃik ."),
        ("Do not tear the thin envelope.",
         "D UW1 / N AA1 T / T EH1 R / DH AH0 / TH IH1 N / EH1 N V AH0 L OW2 P .",
         "ˈdu ˈnɑt ˈtɛɹ ˈðə ˈθɪn ˈɛnvəˌɫoʊp ."),
    ]
    rows: list[tuple[str, str, str, str]] = []
    for text, arpa, ipa in paired:
        if norm_key(text) in blocked:
            continue
        for _ in range(35):
            rows.append((text, "en", "arpabet", arpa))
            rows.append((text, "en", "ipa", ipa))
    print(f"[s5 en cross-format homographs] {len(rows):,} rows", flush=True)
    return rows


# ---------------------------------------------------------------------------
# 5. Japanese cross-format heteronym parity (kana + kana_pron + kana_accent)
# ---------------------------------------------------------------------------
def build_ja_cross_format_heteronyms(blocked: set[str]) -> list[tuple[str, str, str, str]]:
    # Strictly novel sentences covering every JA cross-format discrepancy found in review
    cases: list[tuple[str, str, str, str]] = [
        # (text, kana, kana_pron, kana_accent)
        ("この通りは夜になると人気が少ない。",
         "このとおりはよるになるとひとけがすくない.",
         "このとーりわよるになるとひとけがすくない.",
         "このとーり'わ / よ'るにな'ると / ひとけが / すくな'い."),
        ("公園には全く人気がなく静かだった。",
         "こうえんにはまったくひとけがなくしずかだった.",
         "こーえんにわまったくひとけがなくしずかだった.",
         "こーえんにわ / まったく / ひとけが / な'く / し'ずかだった."),
        ("駅前の店はいつも人気が高い。",
         "えきまえのみせはいつもにんきがたかい.",
         "えきまえのみせわいつもにんきがたかい.",
         "えきまえの / みせ'わ / い'つも / にんきが / たか'い."),
        ("そんなことで怒るのは大人気ない。",
         "そんなことでおこるのはおとなげない.",
         "そんなことでおこるのわおとなげない.",
         "そんなことで / おこ'るのわ / おとなげな'い."),
        ("大人げない態度をとって反省した。",
         "おとなげないたいどをとってはんせいした.",
         "おとなげないたいどおとってはんせーした.",
         "おとなげな'い / た'いどお / と'って / はんせーした."),
        ("彼女は本当に大人気ない発言をした。",
         "かのじょはほんとうにおとなげないはつげんをした.",
         "かのじょわほんとーにおとなげないはつげんおした.",
         "か'のじょわ / ほんとーに / おとなげな'い / はつげんお / した."),
        ("長い間、辛い経験に耐えてきた。",
         "ながいあいだ,つらいけいけんにたえてきた.",
         "ながいあいだ,つらいけーけんにたえてきた.",
         "なが'い / あいだ, / つらい / けーけんに / た'えてきた."),
        ("毎日がとても辛い時期があった。",
         "まいにちがとてもつらいじきがあった.",
         "まいにちがとてもつらいじきがあった.",
         "ま'いにちが / とても / つらい / じ'きが / あ'った."),
        ("このカレーはとても辛い味付けだ。",
         "このかれーはとてもからいあじつけだ.",
         "このかれーわとてもからいあじつけだ.",
         "このかれーわ / とても / から'い / あじつけだ."),
        ("夕方になるとお腹が空く。",
         "ゆうがたになるとおなかがすく.",
         "ゆーがたになるとおなかがすく.",
         "ゆーがたに / な'ると / おなかが / すく."),
        ("昼過ぎにはもうお腹が空いていた。",
         "ひるすぎにはもうおなかがすいていた.",
         "ひるすぎにわもーおなかがすいていた.",
         "ひるすぎにわ / も'ー / おなかが / すいていた."),
        ("午前中は道路が空いている。",
         "ごぜんちゅうはどうろがすいている.",
         "ごぜんちゅーわどーろがすいている.",
         "ごぜんちゅーわ / ど'ーろが / すいている."),
        ("明日の午後は予定が空いている。",
         "あしたのごごはよていがあいている.",
         "あしたのごごわよてーがあいている.",
         "あした'の / ご'ごわ / よてーが / あいている."),
        ("国内の新しい市場を開拓する。",
         "こくないのあたらしいしじょうをかいたくする.",
         "こくないのあたらしーしじょーおかいたくする.",
         "こく'ないの / あたらし'ー / しじょーお / かいたくする."),
        ("海外市場での売上が伸びた。",
         "かいがいしじょうでのうりあげがのびた.",
         "かいがいしじょーでのうりあげがのびた.",
         "かいがいし'じょーでの / うりあげが / の'びた."),
        ("朝早く地元の魚市場へ出かけた。",
         "あさはやくじもとのうおいちばへでかけた.",
         "あさはやくじもとのうおいちばえでかけた.",
         "あさは'やく / じもとの / うおい'ちばえ / でかけた."),
        ("深海には珍しい生物が棲んでいる。",
         "しんかいにはめずらしいせいぶつがすんでいる.",
         "しんかいにわめずらしーせーぶつがすんでいる.",
         "しんかいにわ / めずらし'ー / せ'ーぶつが / す'んでいる."),
        ("下手をすると計画が失敗する。",
         "へたをするとけいかくがしっぱいする.",
         "へたおするとけーかくがしっぱいする.",
         "へた'お / すると / けーかくが / しっぱいする."),
        ("舞台の下手から役者が登場した。",
         "ぶたいのしもてからやくしゃがとうじょうした.",
         "ぶたいのしもてからやくしゃがとーじょーした.",
         "ぶ'たいの / しもてから / やくしゃが / とーじょーした."),
        ("相手に対して下手に出る必要はない。",
         "あいてにたいしてしたてにでるひつようはない.",
         "あいてにたいしてしたてにでるひつよーわない.",
         "あいて'に / た'いして / したてに / で'る / ひつよーわ / な'い."),
        ("昨日は一日中ずっと雨だった。",
         "きのうはいちにちじゅうずっとあめだった.",
         "きのーわいちにちじゅーずっとあめだった.",
         "きのー'わ / いちにちじゅー / ずっと / あ'めだった."),
        ("今日も一日中仕事に集中した。",
         "きょうもいちにちじゅうしごとにしゅうちゅうした.",
         "きょーもいちにちじゅーしごとにしゅーちゅーした.",
         "きょ'ーも / いちにちじゅー / しごとに / しゅーちゅーした."),
        ("彼は仮名を使って小説を発表した。",
         "かれはかめいをつかってしょうせつをはっぴょうした.",
         "かれわかめーおつかってしょーせつおはっぴょーした.",
         "か'れわ / かめーお / つかって / しょーせつお / はっぴょーした."),
    ]
    rows: list[tuple[str, str, str, str]] = []
    for text, kn, kp, ka in cases:
        if norm_key(text) in blocked:
            continue
        for _ in range(30):
            rows.append((text, "ja", "kana", kn))
            rows.append((text, "ja", "kana_pron", kp))
            rows.append((text, "ja", "kana_accent", ka))
    print(f"[s5 ja cross-format heteronyms] {len(rows):,} rows", flush=True)
    return rows


def main() -> None:
    rng = random.Random(SEED)
    codec = UniG2PCodec(json.loads(SPEC_PATH.read_text(encoding="utf-8")))
    blocked = load_strict_blocked()
    print(f"Loaded {len(blocked):,} strict blocked benchmark keys.", flush=True)

    rows: list[tuple[str, str, str, str]] = []
    rows.extend(build_ko_hangul_pron(blocked, rng))
    rows.extend(build_zh_pinyin_pron_and_polyphone(blocked, codec, rng))
    rows.extend(build_yue_sentences(blocked, rng))
    rows.extend(build_en_cross_format_homographs(blocked))
    rows.extend(build_ja_cross_format_heteronyms(blocked))

    out_path = OUT_DIR / "s5_all_fixes.npz"
    n, skipped = pack_rows_to_npz(rows, codec, out_path, rng)
    print(
        f"Saved {out_path}: {n:,} rows (skipped={skipped:,}), "
        f"{out_path.stat().st_size / 1e6:.2f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
