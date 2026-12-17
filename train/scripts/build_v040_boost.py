"""Build zero-leak v0.4.0 targeted boost datasets (EN, ZH/YUE, JA)."""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "runtime" / "python"))

from tn_teacher import normalize_for_g2p
from unig2p_train.codec import UniG2PCodec

SPEC_PATH = ROOT / "spec" / "spec.json"
IPA_DIR = ROOT / "data" / "benchmarks_raw" / "ipa_dict"
MECARI_DIR = ROOT / "data" / "mecari_cache"
OUT_DIR = ROOT / "data" / "v040"
SEED = 20260401


def norm_key(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().lower()


def load_blocked_inputs() -> set[str]:
    blocked: set[str] = set()
    bench_root = ROOT / "data" / "benchmarks"
    for path in bench_root.rglob("*.jsonl"):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for key in ("text", "surface", "input", "src", "word"):
                    val = row.get(key)
                    if isinstance(val, str) and val.strip():
                        blocked.add(norm_key(val))
    wiki_dir = ROOT / "data" / "benchmarks_raw" / "wiki_homograph" / "eval"
    if wiki_dir.is_dir():
        for tsv in wiki_dir.glob("*.tsv"):
            with tsv.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    for col in line.strip().split("\t"):
                        if len(col) > 8:
                            blocked.add(norm_key(col))
    return blocked


def pack_rows_to_npz(
    rows: list[tuple[str, str, str, str]],
    codec: UniG2PCodec,
    out_path: Path,
    rng: random.Random,
) -> tuple[int, int]:
    """rows: list of (text, lang, fmt, target)"""
    enc_srcs: list[np.ndarray] = []
    enc_tgts: list[list[int]] = []
    max_src = 0
    skipped = 0
    for text, lang, fmt, tgt in rows:
        s_ids = codec.encode_input(text, lang, fmt)
        t_ids = codec.encode_target(tgt)
        sl = len(s_ids)
        tl = len(t_ids) - 2
        if sl > 192 or len(t_ids) > 256 or tl <= 0 or ((sl - 3) * 6) < (tl + 2):
            skipped += 1
            continue
        enc_srcs.append(np.asarray(s_ids, dtype=np.uint16))
        enc_tgts.append(t_ids)
        if sl > max_src:
            max_src = sl

    n = len(enc_srcs)
    order = list(range(n))
    rng.shuffle(order)

    src_np = np.zeros((n, max_src, 4), dtype=np.uint16)
    tgt_np = np.zeros((n, 256), dtype=np.uint16)
    for new_i, old_i in enumerate(order):
        s_arr = enc_srcs[old_i]
        t_list = enc_tgts[old_i]
        src_np[new_i, : len(s_arr)] = s_arr
        tgt_np[new_i, : len(t_list)] = t_list

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, src=src_np, tgt=tgt_np)
    return n, skipped


def load_ipa_dict(filename: str, blocked: set[str], allow_spaces: bool = True) -> list[tuple[str, str]]:
    path = IPA_DIR / filename
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or "\t" not in line:
                continue
            word, raw_ipa = line.split("\t", 1)
            word = unicodedata.normalize("NFC", word.strip())
            if not word or (not allow_spaces and " " in word):
                continue
            k = norm_key(word)
            if k in blocked or k in seen:
                continue
            ipa = raw_ipa.split(",", 1)[0].strip().strip("/").strip()
            if not ipa:
                continue
            seen.add(k)
            pairs.append((word, ipa))
    return pairs


def build_en_boost(blocked: set[str], rng: random.Random) -> list[tuple[str, str, str, str]]:
    from nltk.corpus import cmudict

    cmu_raw = cmudict.dict()
    cmu_clean: dict[str, str] = {}
    for w, prons in cmu_raw.items():
        if not re.fullmatch(r"[a-z]+", w):
            continue
        if norm_key(w) in blocked:
            continue
        cmu_clean[w] = " ".join(prons[0])

    en_ipa_pairs = load_ipa_dict("en_ipa_dict.txt", blocked, allow_spaces=False)
    en_ipa_map = {w.lower(): ipa for w, ipa in en_ipa_pairs}

    rows: list[tuple[str, str, str, str]] = []

    # 1. Contextual English homographs (both ARPAbet and IPA)
    # Each entry: (word, arpabet, ipa, [sentence templates with {w}])
    homographs: list[tuple[str, str, str, list[str]]] = [
        ("read", "R IY1 D", "ɹiːd", [
            "Please {w} the notice carefully.",
            "Can you {w} this chapter aloud?",
            "They want to {w} more articles.",
            "We will {w} the draft tomorrow.",
            "Do not forget to {w} the instructions.",
            "You should {w} the contract before signing.",
        ]),
        ("read", "R EH1 D", "ɹɛd", [
            "She {w} the entire paper last night.",
            "He has already {w} the summary.",
            "They {w} the message twice yesterday.",
            "I {w} that novel during the flight.",
            "We had {w} the report before noon.",
            "The teacher {w} the poem to the class.",
        ]),
        ("live", "L IH1 V", "lɪv", [
            "They {w} near the central station.",
            "Where do you {w} these days?",
            "We used to {w} in a small town.",
            "Many birds {w} along the river.",
            "She wants to {w} closer to work.",
        ]),
        ("live", "L AY1 V", "laɪv", [
            "Watch the {w} broadcast tonight.",
            "This is a {w} concert from Osaka.",
            "Be careful around {w} wires.",
            "The band gave a great {w} performance.",
            "Stream the {w} match on your phone.",
        ]),
        ("lead", "L IY1 D", "liːd", [
            "She will {w} the engineering group.",
            "These paths {w} directly to the lake.",
            "He took the {w} in the final lap.",
            "They {w} the project with clear goals.",
        ]),
        ("lead", "L EH1 D", "lɛd", [
            "The old pipe is made of {w}.",
            "Heavy {w} weights sank to the bottom.",
            "Check the paint for {w} contamination.",
            "The box felt as heavy as {w}.",
        ]),
        ("wind", "W IH1 N D", "wɪnd", [
            "A cold {w} blew across the valley.",
            "Strong {w} knocked down the branches.",
            "The {w} direction changed at sunset.",
            "Sailors waited for a steady {w}.",
        ]),
        ("wind", "W AY1 N D", "waɪnd", [
            "Please {w} the clock before bedtime.",
            "Narrow roads {w} through the hills.",
            "We need to {w} up the cable neatly.",
            "Let us {w} down after a long day.",
        ]),
        ("tear", "T IH1 R", "tɪɹ", [
            "A single {w} rolled down her cheek.",
            "He wiped away a {w} of joy.",
            "Not a {w} fell during the farewell.",
        ]),
        ("tear", "T EH1 R", "tɛɹ", [
            "Do not {w} the envelope open roughly.",
            "Be careful not to {w} the thin fabric.",
            "She might {w} the page by mistake.",
        ]),
        ("close", "K L OW1 Z", "kloʊz", [
            "Please {w} the window before leaving.",
            "Shops {w} early on Sunday evenings.",
            "We will {w} the account next week.",
        ]),
        ("close", "K L OW1 S", "kloʊs", [
            "We sat very {w} to the front row.",
            "The station is {w} to the hotel.",
            "That was a {w} call on the highway.",
        ]),
        ("bow", "B OW1", "boʊ", [
            "She tied a red {w} around the gift.",
            "He drew the {w} and aimed at the target.",
            "The violinist lifted her {w} gracefully.",
        ]),
        ("bow", "B AW1", "baʊ", [
            "The actors took a deep {w} on stage.",
            "Waves crashed against the {w} of the ship.",
            "Guests {w} politely when greeting.",
        ]),
        ("minute", "M IH1 N AH0 T", "ˈmɪnət", [
            "Wait just one {w} before starting.",
            "The train arrives in a {w}.",
            "Every {w} counts during the exam.",
        ]),
        ("minute", "M AY0 N UW1 T", "maɪˈnjuːt", [
            "Inspect the {w} details under the lens.",
            "Only a {w} amount of dust remained.",
            "The sensor detects {w} changes in pressure.",
        ]),
        ("present", "P R EH1 Z AH0 N T", "ˈpɹɛzənt", [
            "I bought a birthday {w} for my sister.",
            "All members were {w} at the meeting.",
            "Focus on the {w} moment.",
        ]),
        ("present", "P R IH0 Z EH1 N T", "pɹɪˈzɛnt", [
            "They will {w} the findings on Monday.",
            "Allow me to {w} our guest speaker.",
            "She plans to {w} a new proposal.",
        ]),
        ("record", "R EH1 K ER0 D", "ˈɹɛkɚd", [
            "She broke the school {w} in swimming.",
            "Keep a written {w} of every expense.",
            "He played an old vinyl {w}.",
        ]),
        ("record", "R IH0 K AO1 R D", "ɹɪˈkɔɹd", [
            "Press the red button to {w} audio.",
            "Sensors {w} temperature every second.",
            "We will {w} the lecture for students.",
        ]),
        ("object", "AA1 B JH EH0 K T", "ˈɑbdʒɛkt", [
            "A bright {w} appeared in the sky.",
            "Place the metal {w} on the scale.",
            "The main {w} of the study is clarity.",
        ]),
        ("object", "AH0 B JH EH1 K T", "əbˈdʒɛkt", [
            "Several residents {w} to the new rule.",
            "I must {w} to that unfair claim.",
            "Nobody chose to {w} during the vote.",
        ]),
        ("project", "P R AA1 JH EH0 K T", "ˈpɹɑdʒɛkt", [
            "Our team finished the {w} ahead of time.",
            "This open source {w} grows rapidly.",
            "She manages a large research {w}.",
        ]),
        ("project", "P R AH0 JH EH1 K T", "pɹəˈdʒɛkt", [
            "Analysts {w} steady growth next year.",
            "Speak clearly to {w} your voice.",
            "The lamp will {w} shadows on the wall.",
        ]),
        ("content", "K AA1 N T EH0 N T", "ˈkɑntɛnt", [
            "Check the table of {w} first.",
            "The video {w} is updated weekly.",
            "Measure the moisture {w} of the soil.",
        ]),
        ("content", "K AH0 N T EH1 N T", "kənˈtɛnt", [
            "He felt completely {w} with the result.",
            "The cat seemed {w} beside the heater.",
            "She was {w} to stay home and rest.",
        ]),
        ("desert", "D EH1 Z ER0 T", "ˈdɛzɚt", [
            "Camels crossed the dry {w} slowly.",
            "Nights in the {w} can be freezing.",
            "Rare flowers bloom in the {w}.",
        ]),
        ("desert", "D IH0 Z ER1 T", "dɪˈzɝt", [
            "A loyal friend will never {w} you.",
            "Soldiers were ordered not to {w} their post.",
        ]),
        ("produce", "P R OW1 D UW0 S", "ˈpɹoʊduːs", [
            "Buy fresh {w} at the local market.",
            "The farm sells organic {w} daily.",
        ]),
        ("produce", "P R AH0 D UW1 S", "pɹəˈduːs", [
            "Solar panels {w} clean electricity.",
            "The factory can {w} ten thousand units.",
        ]),
        ("refuse", "R EH1 F Y UW0 S", "ˈɹɛfjuːs", [
            "Sort household {w} into proper bins.",
            "Trucks collect municipal {w} at dawn.",
        ]),
        ("refuse", "R IH0 F Y UW1 Z", "ɹɪˈfjuːz", [
            "They may {w} the sudden request.",
            "I politely {w} to sign without reading.",
        ]),
        ("use", "Y UW1 S", "juːs", [
            "Make good {w} of your spare time.",
            "The tool is ready for immediate {w}.",
            "There is no {w} in worrying now.",
        ]),
        ("use", "Y UW1 Z", "juːz", [
            "You can {w} this script on Linux.",
            "We {w} clean datasets for training.",
            "Please {w} the main entrance.",
        ]),
        ("row", "R OW1", "ɹoʊ", [
            "Sit in the third {w} from the front.",
            "They learned to {w} across the pond.",
        ]),
        ("row", "R AW1", "ɹaʊ", [
            "A loud {w} broke out in the hallway.",
            "Neighbors heard a terrible {w} outside.",
        ]),
        ("bass", "B EY1 S", "beɪs", [
            "He plays electric {w} in a jazz band.",
            "Turn up the {w} on the speaker.",
        ]),
        ("bass", "B AE1 S", "bæs", [
            "They caught a large {w} in the lake.",
            "Grilled sea {w} is on the dinner menu.",
        ]),
        ("wound", "W UW1 N D", "wuːnd", [
            "The nurse cleaned the deep {w} gently.",
            "His {w} healed within two weeks.",
        ]),
        ("wound", "W AW1 N D", "waʊnd", [
            "She {w} the yarn into a neat ball.",
            "The trail {w} around the steep cliff.",
        ]),
        ("sow", "S OW1", "soʊ", [
            "Farmers {w} wheat seeds in autumn.",
            "What you {w} is what you harvest.",
        ]),
        ("sow", "S AW1", "saʊ", [
            "A large {w} rested with her piglets.",
            "The farmer fed the {w} every morning.",
        ]),
        ("does", "D AH1 Z", "dʌz", [
            "He {w} his best on every task.",
            "When {w} the next bus depart?",
        ]),
        ("does", "D OW1 Z", "doʊz", [
            "Three {w} grazed quietly in the meadow.",
            "Several {w} crossed the forest path.",
        ]),
        ("dove", "D AH1 V", "dʌv", [
            "A white {w} landed on the roof.",
            "The {w} is a symbol of peace.",
        ]),
        ("dove", "D OW1 V", "doʊv", [
            "She {w} straight into the clear pool.",
            "The hawk {w} toward the tall grass.",
        ]),
        ("polish", "P AA1 L IH0 SH", "ˈpɑlɪʃ", [
            "Please {w} the shoes until they shine.",
            "We need to {w} the final draft.",
        ]),
        ("Polish", "P OW1 L IH0 SH", "ˈpoʊlɪʃ", [
            "She speaks fluent {w} and German.",
            "They enjoyed traditional {w} dumplings.",
        ]),
        ("invalid", "IH0 N V AE1 L IH0 D", "ɪnˈvælɪd", [
            "The server rejected the {w} token.",
            "An {w} password triggers an error.",
        ]),
        ("invalid", "IH1 N V AH0 L IH0 D", "ˈɪnvəlɪd", [
            "The nurse cared for the elderly {w}.",
        ]),
        ("resume", "R IH0 Z UW1 M", "ɹɪˈzuːm", [
            "Classes will {w} after the holiday.",
            "Please {w} playback when ready.",
        ]),
        ("permit", "P ER1 M IH0 T", "ˈpɝmɪt", [
            "You need a parking {w} for this lot.",
            "Apply for a building {w} online.",
        ]),
        ("permit", "P ER0 M IH1 T", "pɚˈmɪt", [
            "Weather conditions do not {w} takeoff.",
            "Rules do not {w} flash photography.",
        ]),
        ("contract", "K AA1 N T R AE0 K T", "ˈkɑntɹækt", [
            "Review the employment {w} carefully.",
            "Both parties signed the {w} today.",
        ]),
        ("contract", "K AH0 N T R AE1 K T", "kənˈtɹækt", [
            "Metals {w} as the temperature drops.",
            "Muscles {w} rapidly during sprinting.",
        ]),
        ("conduct", "K AA1 N D AH0 K T", "ˈkɑndʌkt", [
            "Follow the code of {w} at all times.",
            "Her professional {w} earned respect.",
        ]),
        ("conduct", "K AH0 N D AH1 K T", "kənˈdʌkt", [
            "Copper wires {w} electricity well.",
            "They will {w} a survey next month.",
        ]),
        ("increase", "IH1 N K R IY0 S", "ˈɪnkɹiːs", [
            "We saw a sharp {w} in daily traffic.",
            "A modest {w} in speed helped everyone.",
        ]),
        ("increase", "IH0 N K R IY1 S", "ɪnˈkɹiːs", [
            "We want to {w} model accuracy further.",
            "Temperatures will {w} by Friday.",
        ]),
        ("separate", "S EH1 P R AH0 T", "ˈsɛpɹət", [
            "Store raw files in a {w} folder.",
            "They arrived on two {w} flights.",
        ]),
        ("separate", "S EH1 P ER0 EY2 T", "ˈsɛpɚˌeɪt", [
            "Filters {w} clean water from sand.",
            "Please {w} plastic from paper waste.",
        ]),
    ]

    def sentence_to_arpabet(sent: str, target_word: str, target_arpa: str) -> str | None:
        toks = re.findall(r"[A-Za-z]+|[.,!?;:]", sent)
        out: list[str] = []
        for tok in toks:
            if tok in ".,!?;:":
                out.append(tok)
                continue
            if tok.lower() == target_word.lower():
                p = target_arpa
            else:
                p = cmu_clean.get(tok.lower())
                if p is None:
                    prons = cmu_raw.get(tok.lower())
                    if not prons:
                        return None
                    p = " ".join(prons[0])
            if out and out[-1] not in ".,!?;:":
                out.append("/")
            out.append(p)
        return " ".join(out)

    def sentence_to_ipa(sent: str, target_word: str, target_ipa: str) -> str | None:
        toks = re.findall(r"[A-Za-z]+|[.,!?;:]", sent)
        out: list[str] = []
        for tok in toks:
            if tok in ".,!?;:":
                out.append(tok)
                continue
            if tok.lower() == target_word.lower():
                out.append(target_ipa)
            else:
                p = en_ipa_map.get(tok.lower())
                if not p:
                    return None
                out.append(p)
        return " ".join(out)

    # Expand homograph contexts with natural prefix/suffix variations (zero-leak checked)
    prefixes = [
        "", "Today, ", "Actually, ", "In fact, ", "Usually, ", "Right now, ",
        "By the way, ", "At school, ", "At work, ", "In practice, ",
    ]
    for word, arpa, ipa, templates in homographs:
        for tmpl in templates:
            base_sent = tmpl.format(w=word)
            for pref in prefixes:
                sent = (pref + base_sent[0].lower() + base_sent[1:]) if pref else base_sent
                if norm_key(sent) in blocked:
                    continue
                ar = sentence_to_arpabet(sent, word, arpa)
                if ar:
                    rows.append((sent, "en", "arpabet", ar))
                ip = sentence_to_ipa(sent, word, ipa)
                if ip:
                    rows.append((sent, "en", "ipa", ip))

    # 2. CMUdict & en_ipa_dict morphological / compound OOV synthesis + multi-word phrases
    prefixes_morph: list[tuple[str, str, str]] = [
        ("un", "AH0 N", "ən"),
        ("re", "R IY0", "ɹi"),
        ("pre", "P R IY0", "pɹi"),
        ("non", "N AA1 N", "nɑn"),
        ("over", "OW1 V ER0", "ˈoʊvɚ"),
        ("under", "AH1 N D ER0", "ˈʌndɚ"),
        ("out", "AW1 T", "aʊt"),
        ("sub", "S AH1 B", "sʌb"),
        ("mis", "M IH1 S", "mɪs"),
        ("multi", "M AH1 L T IY0", "ˈmʌlti"),
        ("auto", "AO1 T OW0", "ˈɔtoʊ"),
        ("semi", "S EH1 M IY0", "ˈsɛmi"),
        ("anti", "AE1 N T IY0", "ˈænti"),
        ("micro", "M AY1 K R OW0", "ˈmaɪkɹoʊ"),
        ("super", "S UW1 P ER0", "ˈsuːpɚ"),
    ]
    cmu_words = list(cmu_clean.keys())
    rng.shuffle(cmu_words)

    # Single CMUdict words (ALL non-blocked entries for maximum OOV generalization)
    for w in cmu_words:
        rows.append((w, "en", "arpabet", cmu_clean[w]))
        if w in en_ipa_map:
            rows.append((w, "en", "ipa", en_ipa_map[w]))

    # Morphological prefix + stem OOV synthesis
    for _ in range(25_000):
        pfx, p_ar, p_ip = rng.choice(prefixes_morph)
        stem = cmu_words[rng.randrange(len(cmu_words))]
        if len(stem) < 4 or len(stem) > 10:
            continue
        comb = pfx + stem
        if comb in cmu_raw or norm_key(comb) in blocked:
            continue
        rows.append((comb, "en", "arpabet", f"{p_ar} {cmu_clean[stem]}"))
        if stem in en_ipa_map:
            rows.append((comb, "en", "ipa", f"{p_ip}{en_ipa_map[stem]}"))

    # Hyphenated compounds & 2-4 word phrases
    for _ in range(15_000):
        k = rng.randint(2, 4)
        ws = [cmu_words[rng.randrange(len(cmu_words))] for _ in range(k)]
        if rng.random() < 0.35 and k == 2:
            src = f"{ws[0]}-{ws[1]}"
            ar = f"{cmu_clean[ws[0]]} / {cmu_clean[ws[1]]}"
        else:
            src = " ".join(ws)
            if rng.random() < 0.5:
                src = src[0].upper() + src[1:] + "."
                ar = " / ".join(cmu_clean[w] for w in ws) + " ."
            else:
                ar = " / ".join(cmu_clean[w] for w in ws)
        if norm_key(src) in blocked:
            continue
        rows.append((src, "en", "arpabet", ar))

    return rows


def build_zh_yue_boost(blocked: set[str], rng: random.Random) -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []

    # 1. zh_ipa_dict (MIT) full train split + multi-word synthetic sentences
    zh_pairs = load_ipa_dict("zh_ipa_dict.txt", blocked, allow_spaces=True)
    for w, ipa in zh_pairs:
        rows.append((w, "zh", "ipa", ipa))
    zh_short = [(w, p) for w, p in zh_pairs if len(w) <= 4 and "，" not in w and "、" not in w]
    for _ in range(20_000):
        k = rng.randint(2, 4)
        ws = [zh_short[rng.randrange(len(zh_short))] for _ in range(k)]
        src = "".join(w for w, _ in ws)
        tgt = " ".join(p for _, p in ws)
        if rng.random() < 0.4:
            src += "。"
            tgt += " 。"
        if norm_key(src) not in blocked:
            rows.append((src, "zh", "ipa", tgt))

    # 2. yue_ipa_dict (MIT) full train split + multi-word synthetic sentences
    yue_pairs = load_ipa_dict("yue.txt", blocked, allow_spaces=False)
    for w, ipa in yue_pairs:
        rows.append((w, "yue", "ipa", ipa))
    yue_clean = [(w, p) for w, p in yue_pairs if re.fullmatch(r"[\u4e00-\u9fff]{1,4}", w)]
    for _ in range(25_000):
        k = rng.randint(2, 5)
        ws = [yue_clean[rng.randrange(len(yue_clean))] for _ in range(k)]
        src = "".join(w for w, _ in ws)
        tgt = " ".join(p for _, p in ws)
        if rng.random() < 0.35:
            src += "。"
            tgt += " 。"
        if norm_key(src) not in blocked:
            rows.append((src, "yue", "ipa", tgt))

    # 3. ZH practical time + number + mixed-Latin stabilization (pinyin)
    zh_digits = ["ling2", "yi1", "er4", "san1", "si4", "wu3", "liu4", "qi1", "ba1", "jiu3"]
    zh_han = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"]

    def num_to_zh_py(n: int) -> tuple[str, str]:
        if n == 0:
            return "零", "ling2"
        if n < 10:
            return zh_han[n], zh_digits[n]
        if n < 20:
            if n == 10:
                return "十", "shi2"
            return "十" + zh_han[n % 10], "shi2 " + zh_digits[n % 10]
        t, o = divmod(n, 10)
        if o == 0:
            return zh_han[t] + "十", zh_digits[t] + " shi2"
        return zh_han[t] + "十" + zh_han[o], zh_digits[t] + " shi2 " + zh_digits[o]

    time_frames = [
        ("会议在{t}开始。", "hui4 yi4 zai4 {py} kai1 shi3 。"),
        ("火车在{t}出发。", "huo3 che1 zai4 {py} chu1 fa1 。"),
        ("活动于{t}结束。", "huo2 dong4 yu2 {py} jie2 shu4 。"),
        ("请于{t}到达现场。", "qing3 yu2 {py} dao4 da2 xian4 chang3 。"),
        ("现在是{t}。", "xian4 zai4 shi4 {py} 。"),
        ("明天{t}集合。", "ming2 tian1 {py} ji2 he2 。"),
        ("节目从{t}播出。", "jie2 mu4 cong2 {py} bo1 chu1 。"),
        ("航班在{t}起飞。", "hang2 ban1 zai4 {py} qi3 fei1 。"),
    ]
    for _ in range(4_000):
        h = rng.randint(0, 23)
        m = rng.randint(0, 59)
        h_han, h_py = num_to_zh_py(h)
        if m == 0:
            t_han, t_py = f"{h_han}点", f"{h_py} dian3"
        elif m < 10:
            t_han, t_py = f"{h_han}点零{zh_han[m]}分", f"{h_py} dian3 ling2 {zh_digits[m]} fen1"
        else:
            m_han, m_py = num_to_zh_py(m)
            t_han, t_py = f"{h_han}点{m_han}分", f"{h_py} dian3 {m_py} fen1"
        t_raw = f"{h:02d}:{m:02d}" if rng.random() < 0.6 else f"{h}:{m:02d}"
        s_tmpl, p_tmpl = rng.choice(time_frames)
        for text_var in (s_tmpl.format(t=t_han), s_tmpl.format(t=t_raw)):
            if norm_key(text_var) not in blocked:
                rows.append((text_var, "zh", "pinyin", p_tmpl.format(py=t_py)))

    latin_terms = [
        "AI", "API", "JSON", "CPU", "GPU", "WiFi", "iPhone", "OpenAI",
        "Python", "PyTorch", "DeepSeek", "URL", "HTML", "HTTP", "Linux",
        "Docker", "GitHub", "ONNX", "TTS", "G2P", "USB", "SSD", "PDF",
    ]
    latin_frames = [
        ("使用{a}和{b}测试。", "shi3 yong4 {a} he2 {b} ce4 shi4 。"),
        ("请打开{a}设置。", "qing3 da3 kai1 {a} she4 zhi4 。"),
        ("这个{a}返回{b}数据。", "zhe4 ge4 {a} fan3 hui2 {b} shu4 ju4 。"),
        ("我用{a}训练模型。", "wo3 yong4 {a} xun4 lian4 mo2 xing2 。"),
        ("{a}的{b}很快。", "{a} de5 {b} hen3 kuai4 。"),
        ("{a}和{b}都很好用。", "{a} he2 {b} dou1 hen3 hao3 yong4 。"),
        ("{a}需要更新。", "{a} xu1 yao4 geng1 xin1 。"),
    ]
    for _ in range(3_000):
        a, b = rng.sample(latin_terms, 2)
        s_tmpl, p_tmpl = rng.choice(latin_frames)
        src = s_tmpl.format(a=a, b=b)
        if norm_key(src) not in blocked:
            rows.append((src, "zh", "pinyin", p_tmpl.format(a=a, b=b)))

    return rows


def label_with_mecari(texts: list[str]) -> list[dict]:
    worker = MECARI_DIR / "label_worker.js"
    if not worker.is_file():
        raise FileNotFoundError(f"Mecari worker not found: {worker}")
    with tempfile.TemporaryDirectory(prefix="unig2p_v040_ja_") as td:
        in_p = Path(td) / "in.txt"
        out_p = Path(td) / "out.jsonl"
        in_p.write_text("\n".join(texts) + "\n", encoding="utf-8")
        proc = subprocess.run(
            ["node", str(worker), str(in_p), str(out_p)],
            cwd=str(MECARI_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        _ = proc
        out: list[dict] = []
        with out_p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out


def build_ja_boost(blocked: set[str], rng: random.Random) -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []

    # 1. Modern IT / katakana English terms in natural Japanese sentences (exact clean readings)
    it_terms = [
        ("PyTorch", "ぱいとーち", "ぱいとーち"),
        ("CUDA", "くーだ", "くーだ"),
        ("WiFi", "わいふぁい", "わいふぁい"),
        ("Wi-Fi", "わいふぁい", "わいふぁい"),
        ("iPhone", "あいふぉーん", "あいふぉーん"),
        ("OpenAI", "おーぷんえーあい", "おーぷんえーあい"),
        ("ChatGPT", "ちゃっとじーぴーてぃー", "ちゃっとじーぴーてぃー"),
        ("GitHub", "ぎっとはぶ", "ぎっとはぶ"),
        ("Python", "ぱいそん", "ぱいそん"),
        ("TypeScript", "たいぷすくりぷと", "たいぷすくりぷと"),
        ("JavaScript", "じゃばすくりぷと", "じゃばすくりぷと"),
        ("Docker", "どっかー", "どっかー"),
        ("Linux", "りなっくす", "りなっくす"),
        ("Windows", "うぃんどうず", "うぃんどーず"),
        ("ONNX", "おにきす", "おにきす"),
        ("API", "えーぴーあい", "えーぴーあい"),
        ("JSON", "じぇいそん", "じぇいそん"),
        ("URL", "ゆーあーるえる", "ゆーあーるえる"),
        ("HTML", "えいちてぃーえむえる", "えいちてぃーえむえる"),
        ("CSS", "しーえすえす", "しーえすえす"),
        ("GPU", "じーぴーゆー", "じーぴーゆー"),
        ("CPU", "しーぴーゆー", "しーぴーゆー"),
        ("LLM", "えるえるえむ", "えるえるえむ"),
        ("TTS", "てぃーてぃーえす", "てぃーてぃーえす"),
        ("G2P", "じーつーぴー", "じーつーぴー"),
        ("DeepSeek", "でぃーぷしーく", "でぃーぷしーく"),
        ("Claude", "くろーど", "くろーど"),
        ("Gemini", "じぇみに", "じぇみに"),
        ("Bluetooth", "ぶるーとぅーす", "ぶるーとぅーす"),
        ("YouTube", "ゆーちゅーぶ", "ゆーちゅーぶ"),
        ("Google", "ぐーぐる", "ぐーぐる"),
        ("Android", "あんどろいど", "あんどろいど"),
        ("macOS", "まっくおーえす", "まっくおーえす"),
    ]
    it_frames = [
        ("{a}と{b}をインストールする。", "{ka}と{kb}おいんすとーるする.", "{pa}と{pb}おいんすとーるする."),
        ("{a}と{b}を設定する。", "{ka}と{kb}おせっていする.", "{pa}と{pb}おせってーする."),
        ("{a}で{b}を動かす。", "{ka}で{kb}おうごかす.", "{pa}で{pb}おうごかす."),
        ("{a}の{b}を使う。", "{ka}の{kb}おつかう.", "{pa}の{kb}おつかう."),
        ("最新の{a}を公開しました。", "さいしんの{ka}おこうかいしました.", "さいしんの{pa}おこーかいしました."),
        ("{a}から{b}へ移行する。", "{ka}から{kb}えいこうする.", "{pa}から{pb}えいこーする."),
        ("{a}と{b}の比較を行う。", "{ka}と{kb}のひかくおおこなう.", "{pa}と{pb}のひかくおおこなう."),
        ("{a}のバージョンを確認した。", "{ka}のばーじょんおかくにんした.", "{pa}のばーじょんおかくにんした."),
    ]
    for _ in range(4_000):
        (a, ka, pa), (b, kb, pb) = rng.sample(it_terms, 2)
        s_tmpl, k_tmpl, p_tmpl = rng.choice(it_frames)
        src = s_tmpl.format(a=a, b=b)
        if norm_key(src) in blocked:
            continue
        rows.append((src, "ja", "kana", k_tmpl.format(ka=ka, kb=kb)))
        rows.append((src, "ja", "kana_pron", p_tmpl.format(pa=pa, pb=pb, ka=ka, kb=kb)))

    # Version numbers & numeric units (preventing 2->にー lengthening and 500ml gemination)
    ja_d = ["ぜろ", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"]
    ver_frames = [
        ("バージョン{v}を公開しました。", "ばーじょん{pv}おこーかいしました."),
        ("バージョン{v}に更新する。", "ばーじょん{pv}にこーしんする."),
        ("最新版は{v}です。", "さいしんばんわ{pv}です."),
        ("リリース{v}を試した。", "りりーす{pv}おためした."),
    ]
    for _ in range(2_500):
        a, b, c = rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 9)
        v = f"{a}.{b}.{c}"
        pv = f"{ja_d[a]}てん{ja_d[b]}てん{ja_d[c]}"
        s_tmpl, p_tmpl = rng.choice(ver_frames)
        src = s_tmpl.format(v=v)
        if norm_key(src) not in blocked:
            tgt_pron = p_tmpl.format(pv=pv)
            tgt_kana = tgt_pron.replace("こー", "こう").replace("わ", "は")
            for variant in dict.fromkeys((src, normalize_for_g2p(src, "ja", "kana_pron"))):
                rows.append((variant, "ja", "kana_pron", tgt_pron))
                rows.append((variant, "ja", "kana", tgt_kana))

    unit_pairs = [
        ("ml", "みりりっとる"), ("kg", "きろぐらむ"), ("km", "きろめーとる"),
        ("cm", "せんちめーとる"), ("mm", "みりめーとる"), ("g", "ぐらむ"),
    ]
    int_num_ja = [
        ("100", "ひゃく"), ("200", "にひゃく"), ("250", "にひゃくごじゅー"),
        ("300", "さんびゃく"), ("400", "よんひゃく"), ("500", "ごひゃく"),
        ("600", "ろっぴゃく"), ("750", "ななひゃくごじゅー"), ("800", "はっぴゃく"),
        ("10", "じゅー"), ("20", "にじゅー"), ("50", "ごじゅー"),
    ]
    unit_frames = [
        ("容量は{n}{u}です。", "よーりょーわ{pn}{pu}です."),
        ("重さは{n}{u}です。", "おもさわ{pn}{pu}です."),
        ("距離は{n}{u}あります。", "きょりわ{pn}{pu}あります."),
        ("長さは{n}{u}です。", "ながさわ{pn}{pu}です."),
        ("{n}{u}ほど必要です。", "{pn}{pu}ほどひつよーです."),
    ]
    for _ in range(2_500):
        u, pu = rng.choice(unit_pairs)
        if rng.random() < 0.5:
            n_str, pn = rng.choice(int_num_ja)
        else:
            d1, d2 = rng.randint(1, 9), rng.randint(1, 9)
            n_str = f"{d1}.{d2}"
            pn = f"{ja_d[d1]}てん{ja_d[d2]}"
        s_tmpl, p_tmpl = rng.choice(unit_frames)
        src = s_tmpl.format(n=n_str, u=u)
        if norm_key(src) not in blocked:
            tgt_pron = p_tmpl.format(pn=pn, pu=pu)
            tgt_kana = tgt_pron.replace("よーりょー", "ようりょう").replace("ひつよー", "ひつよう").replace("わ", "は")
            for variant in dict.fromkeys((src, normalize_for_g2p(src, "ja", "kana_pron"))):
                rows.append((variant, "ja", "kana_pron", tgt_pron))
                rows.append((variant, "ja", "kana", tgt_kana))

    # 2. Hard Japanese homographs & contextual reading/pitch sentences distilled via Apache-2.0 Mecari
    ja_homograph_sents = [
        "新しい計画を行う予定だ。", "明日は東京へ行くつもりだ。", "会議は午後三時に行われる。",
        "彼は日本語が上手に話せる。", "川の少し上手に橋が見える。", "舞台の上手から登場する。",
        "料理は下手だが食べるのは好きだ。", "下手に動かすと壊れてしまう。", "舞台の下手に待機する。",
        "店の入り口が大きく開く。", "新しい時代が開かれる。", "本を開いて内容を確かめる。",
        "この料理はとても辛い。", "長い別れは本当に辛い。", "辛いカレーを一口食べた。",
        "その映画は若い人に人気がある。", "夜の公園は人気がなくて静かだ。", "人気を集める新製品だ。",
        "今日は朝から雨模様だ。", "今日の世界情勢について語る。", "今日までの努力が実を結ぶ。",
        "明日は早起きして出発する。", "明日の社会を担う若者たち。", "明日の会議資料を準備する。",
        "一時的に通信が途絶えた。", "集合時間は午後一時です。", "一時はどうなるかと思った。",
        "日本全国から参加者が集まる。", "日本橋の近くで昼食をとった。", "日本酒を少しだけ味わう。",
        "強い風が窓を揺らしている。", "昔ながらの風情が残る町だ。", "そんな風に考えなくてもいい。",
        "表のドアに鍵をかけた。", "一覧表を見て数値を比べる。", "気持ちを言葉に表すのは難しい。",
        "用紙の裏に名前を書いてください。", "家の裏庭で野菜を育てている。", "話の裏にある意図を探る。",
        "次の角を右に曲がってください。", "鹿の角が立派に伸びている。", "角が立たないように説明する。",
        "財布の中の金を数える。", "金メダルを目指して練習する。", "金色の光が水面を照らす。",
        "深海には珍しい生物がいる。", "生ものは冷蔵庫で保存する。", "生物の授業で細胞を観察した。",
        "あの人は音楽界の大家だ。", "毎月大家さんに家賃を払う。", "大家族で食卓を囲む。",
        "手順を少し工夫して時間を短縮した。", "工事現場で工夫が作業している。",
        "平仮名と片仮名を使い分ける。", "書類に仮名を記入する。", "仮名遣いに気をつけて書く。",
        "橋の上から川の流れを眺める。", "箸を使って上手に豆をつかむ。", "机の端にノートを置いた。",
        "雨が降ってきたので傘をさす。", "甘い飴を子供に渡した。", "飴と鞭を使い分ける。",
        "白い雲がゆっくり流れている。", "庭の隅に小さな蜘蛛がいた。",
        "庭の柿が赤く実っている。", "冬は新鮮な牡蠣がおいしい。", "下記の内容をご確認ください。",
        "神社の境内で手を合わせる。", "白い紙に図を描いて説明する。", "美容院で髪を短く切った。",
        "花びらが風に乗って舞い落ちる。", "鼻が詰まって息がしにくい。", "話の続きを聞かせてください。",
        "熱いお茶をゆっくり飲む。", "分厚い辞書を机に並べた。", "今日はとても暑い一日だった。",
        "冷たい水をコップに注ぐ。", "新しい服に着替えて出かける。", "駅に着いたら連絡してね。",
        "時計の針が十二時を指す。", "手紙をポストに投函した。", "大切な書類を丁寧に保管する。",
        "毎朝六時三十分の電車に乗る。", "距離は三・五キロメートルある。", "重さは二・五キログラムです。",
        "売上が十五パーセント増加した。", "価格は千九百八十円です。", "電話番号は〇三の一二三四の五六七八です。",
    ]

    # Augment with phase1/ja_sentences.jsonl if present (strictly non-blocked)
    phase1_ja = ROOT / "data" / "phase1" / "ja_sentences.jsonl"
    extra_sents: list[str] = []
    if phase1_ja.is_file():
        with phase1_ja.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = obj.get("text") or obj.get("src") or ""
                t = unicodedata.normalize("NFC", t.strip())
                if 6 <= len(t) <= 80 and norm_key(t) not in blocked:
                    extra_sents.append(t)

    rng.shuffle(extra_sents)
    mecari_inputs: list[str] = []
    seen_ja: set[str] = set()
    for s in ja_homograph_sents * 12 + extra_sents[:15_000]:
        nk = norm_key(s)
        if nk in blocked:
            continue
        if len(mecari_inputs) < 16_000:
            if nk not in seen_ja or s in ja_homograph_sents:
                mecari_inputs.append(s)
                seen_ja.add(nk)

    print(f"[ja_boost] labeling {len(mecari_inputs):,} sentences via Apache-2.0 Mecari WASM...", flush=True)
    # Deduplicate before calling Mecari, then re-expand weights for homographs
    uniq_inputs = list(dict.fromkeys(mecari_inputs))
    labeled = label_with_mecari(uniq_inputs)
    label_map = {item["text"]: item for item in labeled if item.get("kana_pron") and item.get("kana_accent")}
    for s in mecari_inputs:
        item = label_map.get(s)
        if not item:
            continue
        rows.append((s, "ja", "kana", item["kana"]))
        rows.append((s, "ja", "kana_pron", item["kana_pron"]))
        rows.append((s, "ja", "kana_accent", item["kana_accent"]))

    return rows


def main() -> None:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    codec = UniG2PCodec(spec)
    rng = random.Random(SEED)
    blocked = load_blocked_inputs()
    print(f"[v040] loaded blocked benchmark keys: {len(blocked):,}", flush=True)

    en_rows = build_en_boost(blocked, rng)
    n_en, sk_en = pack_rows_to_npz(en_rows, codec, OUT_DIR / "en_v040_boost.npz", rng)
    print(f"[v040] en_v040_boost.npz: N={n_en:,} (skipped={sk_en}) size={(OUT_DIR / 'en_v040_boost.npz').stat().st_size / 1e6:.2f} MB", flush=True)

    zh_yue_rows = build_zh_yue_boost(blocked, rng)
    n_zy, sk_zy = pack_rows_to_npz(zh_yue_rows, codec, OUT_DIR / "zh_yue_v040_boost.npz", rng)
    print(f"[v040] zh_yue_v040_boost.npz: N={n_zy:,} (skipped={sk_zy}) size={(OUT_DIR / 'zh_yue_v040_boost.npz').stat().st_size / 1e6:.2f} MB", flush=True)

    ja_rows = build_ja_boost(blocked, rng)
    n_ja, sk_ja = pack_rows_to_npz(ja_rows, codec, OUT_DIR / "ja_v040_boost.npz", rng)
    print(f"[v040] ja_v040_boost.npz: N={n_ja:,} (skipped={sk_ja}) size={(OUT_DIR / 'ja_v040_boost.npz').stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
