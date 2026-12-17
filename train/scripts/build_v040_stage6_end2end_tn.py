"""Build zero-leak v0.4.0 Stage 6 End-to-End TN distillation dataset.

Generates raw unnormalized sentences (numbers, decimals, dates, times, currency,
percentages, temperatures, units, phone/postal codes, titles, URLs, emails) across
9 languages (ja, en, zh, es, fr, de, pt, ko, vi), normalizes them at *training-data
generation time* using unig2p_norm, labels the normalized form with the Stage 5
teacher model (plus curated JA/EN homograph pairs), and packs (RAW_TEXT -> PHONEMES)
into data/v040/s6_end2end_tn.npz so the inference runtime needs ZERO TN/dictionaries.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "train" / "scripts"))
sys.path.insert(0, str(ROOT / "runtime" / "python"))

from build_v040_boost import norm_key, pack_rows_to_npz
from build_v040_stage4_boost import is_valid_arpabet, load_strict_blocked
from tn_teacher import normalize_for_g2p
from unig2p_train.codec import UniG2PCodec

SPEC_PATH = ROOT / "spec" / "spec.json"
MODEL_PATH = ROOT / "out" / "unig2p-v0.4.0" / "unig2p.int8.onnx"
OUT_DIR = ROOT / "data" / "v040"
SEED = 20260419


def _worker_distill(args: tuple[str, list[tuple[str, str, str, str]]]) -> list[tuple[str, str, str, str]]:
    """Distill (raw, norm_text, lang, fmt) -> (raw, lang, fmt, pred) in a worker process."""
    model_path, items = args
    sys.path.insert(0, str(ROOT / "runtime" / "python"))
    from unig2p_ort import UniG2POnnx

    m = UniG2POnnx.from_file(model_path, intra_op_threads=1)
    out: list[tuple[str, str, str, str]] = []
    for raw, normed, lang, fmt in items:
        pred = m.predict(normed, lang=lang, fmt=fmt, normalize=False)
        if not pred or "\ufffd" in pred:
            continue
        if fmt == "arpabet" and not is_valid_arpabet(pred.replace(" / ", " ")):
            continue
        # Guard against kana leakage in non-JA languages
        if lang != "ja" and re.search(r"[\u3040-\u30ff]", pred):
            continue
        out.append((raw, lang, fmt, pred))
    return out


def generate_raw_candidates(blocked: set[str], rng: random.Random) -> list[tuple[str, str, str, str]]:
    """Return list of (raw, normalized, lang, fmt)."""
    cands: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    def add(raw: str, lang: str, fmt: str) -> None:
        nk = norm_key(raw)
        if nk in blocked or (nk, lang, fmt) in seen:
            return
        normed = normalize_for_g2p(raw, lang, fmt)
        if not normed or normed == raw:
            return
        seen.add((nk, lang, fmt))
        cands.append((raw, normed, lang, fmt))

    # --- 1. Japanese (ja: kana_pron, kana, kana_accent) ---
    ja_units = ["ml", "km", "cm", "mm", "kg", "mg", "GB", "MB", "KB", "TB", "Gbps", "Mbps", "Kbps", "Hz", "kHz", "MHz", "GHz", "ms"]
    ja_domains = ["sample.jp", "demo.org", "test.net", "mail.co.jp", "app.dev", "docs.io"]
    ja_users = ["info", "support", "contact", "admin", "sales", "dev"]
    for _ in range(5_000):
        kind = rng.choice(["date", "time", "temp", "pct", "unit", "phone", "postal", "ver", "email", "url"])
        if kind == "date":
            y, mo, d = rng.randint(1995, 2030), rng.randint(1, 12), rng.randint(1, 28)
            raw = rng.choice([
                f"{y}/{mo:02d}/{d:02d}に開催します。",
                f"締切は{y}/{mo}/{d}までです。",
                f"{y}/{mo:02d}/{d:02d}の予定です。",
            ])
        elif kind == "time":
            h1, m1 = rng.randint(0, 23), rng.choice([0, 5, 10, 15, 20, 30, 45])
            h2, m2 = (h1 + rng.randint(1, 3)) % 24, rng.choice([0, 15, 30, 45])
            raw = rng.choice([
                f"会議は{h1:02d}:{m1:02d}からです。",
                f"{h1:02d}:{m1:02d}〜{h2:02d}:{m2:02d}に実施します。",
                f"出発時刻は{h1}:{m1:02d}です。",
            ])
        elif kind == "temp":
            t1, t2 = rng.randint(1, 20), rng.randint(1, 35)
            raw = rng.choice([
                f"-{t1}度から+{t2}度まで変化します。",
                f"気温は-{t1}℃まで下がりました。",
                f"本日は+{t2}度です。",
            ])
        elif kind == "pct":
            p = rng.choice([5, 8, 10, 15, 20, 25, 30, 40, 50, 75, 12.5, 35.5])
            raw = rng.choice([
                f"割引率は{p}%引きです。",
                f"全品{p}%オフです。",
                f"成長率は{p}%でした。",
            ])
        elif kind == "unit":
            v = rng.choice([1, 2, 5, 10, 50, 100, 250, 500, 1.5, 2.5, 3.5, 12.8])
            u = rng.choice(ja_units)
            raw = rng.choice([
                f"容量は{v}{u}です。",
                f"速度は{v}{u}になります。",
                f"合計{v}{u}必要です。",
            ])
        elif kind == "phone":
            a = rng.choice(["03", "06", "090", "080", "070", "0120"])
            b = f"{rng.randint(100, 9999):04d}"[: rng.choice([3, 4])]
            c = f"{rng.randint(1000, 9999)}"
            raw = f"連絡先は{a}-{b}-{c}です。"
        elif kind == "postal":
            raw = f"郵便番号は{rng.randint(100, 999)}-{rng.randint(1000, 9999)}です。"
        elif kind == "ver":
            raw = f"バージョン{rng.randint(1, 9)}.{rng.randint(0, 15)}.{rng.randint(0, 9)}を公開しました。"
        elif kind == "email":
            raw = f"{rng.choice(ja_users)}@{rng.choice(ja_domains)}に送信してください。"
        else:
            raw = f"https://{rng.choice(ja_domains)}/guide を確認してください。"
        for fmt in ("kana_pron", "kana", "kana_accent"):
            if fmt == "kana_pron" or rng.random() < 0.45:
                add(raw, "ja", fmt)

    # --- 2. English (en: ipa, arpabet) ---
    en_names = ["Smith", "Jones", "Taylor", "Brown", "Miller", "Wilson", "Davis", "Clark", "Lewis", "Walker"]
    en_titles = ["Dr.", "Mr.", "Mrs.", "Ms.", "Prof."]
    en_units = ["TB", "GB", "MB", "Mbps", "km", "kg", "ml", "ms", "GHz"]
    for _ in range(7_000):
        kind = rng.choice(["title", "time", "cur", "pct", "int", "ord", "unit", "temp", "phone", "date", "email"])
        if kind == "title":
            raw = f"{rng.choice(en_titles)} {rng.choice(en_names)} arrived early today."
        elif kind == "time":
            h = rng.randint(1, 12)
            mn = rng.choice([0, 5, 10, 15, 20, 30, 45])
            ap = rng.choice(["a.m.", "p.m.", ""])
            t_str = f"{h}:{mn:02d}" + (f" {ap}" if ap else "")
            raw = rng.choice([f"The meeting starts at {t_str}.", f"Call me at {t_str}."])
        elif kind == "cur":
            sym = rng.choice(["$", "€", "£"])
            amt = rng.choice([str(rng.randint(1, 999)), f"{rng.randint(1, 200)}.{rng.choice(['25','50','75','99'])}"])
            raw = rng.choice([f"It costs {sym}{amt} today.", f"The ticket is {sym}{amt}.", f"Pay {sym}{amt} now."])
        elif kind == "pct":
            p = rng.choice([str(rng.randint(1, 99)), f"{rng.randint(1, 99)}.{rng.randint(1, 9)}"])
            raw = rng.choice([f"Growth reached {p}% this year.", f"The rate is {p}%."])
        elif kind == "int":
            n = rng.choice([rng.randint(1, 99), rng.randint(100, 999), rng.randint(1000, 2999)])
            raw = rng.choice([
                f"Go to room {n} now.",
                f"The server returned status {n}.",
                f"We have {n} items left.",
            ])
        elif kind == "ord":
            o = rng.choice(["1st", "2nd", "3rd", "4th", "10th", "21st", "22nd", "23rd", "31st"])
            raw = f"It happened in the {o} century."
        elif kind == "unit":
            v = rng.choice([1, 2, 4, 8, 16, 50, 100, 250, 500])
            u = rng.choice(en_units)
            raw = f"The drive has {v} {u} available."
        elif kind == "temp":
            t = rng.choice([-15, -5, -1, 0, 12, 25, 37])
            sc = rng.choice(["°C", "°F"])
            raw = f"Outside it is {t}{sc} right now."
        elif kind == "phone":
            raw = f"Dial {rng.randint(200,999)}-{rng.randint(100,999)}-{rng.randint(1000,9999)}."
        elif kind == "date":
            raw = f"Updated on {rng.randint(2015,2028)}-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}."
        else:
            raw = f"Email {rng.choice(ja_users)}@{rng.choice(ja_domains)} soon."
        add(raw, "en", "ipa")
        # Include arpabet when expansion fits comfortably inside 6x-CTC
        if kind in ("title", "time", "pct", "int", "ord", "unit", "temp", "cur", "email"):
            add(raw, "en", "arpabet")

    # --- 3. Chinese (zh: pinyin, pinyin_pron) ---
    for _ in range(5_000):
        kind = rng.choice(["date", "time", "cur", "pct", "dec", "mobile", "punct", "int"])
        if kind == "date":
            raw = f"今天是{rng.randint(1998,2030)}年{rng.randint(1,12)}月{rng.randint(1,28)}日。"
        elif kind == "time":
            raw = f"会议在{rng.randint(0,23):02d}:{rng.choice(['00','05','15','30','45'])}开始。"
        elif kind == "cur":
            sym = rng.choice(["$", "¥", "￥", "€", "£"])
            amt = rng.choice(["10", "50", "100", "250", "19.99", "1,500"])
            raw = f"价格是{sym}{amt}。"
        elif kind == "pct":
            raw = f"今年增长了{rng.choice(['5','10','25','35.5','50','88'])}%。"
        elif kind == "dec":
            raw = f"测量结果为{rng.randint(1,99)}.{rng.randint(1,99)}。"
        elif kind == "mobile":
            mob = f"1{rng.randint(3,9)}{rng.randint(100000000, 999999999)}"
            raw = f"我的手机号是{mob}。"
        elif kind == "punct":
            raw = rng.choice([
                "你好, 世界! 今天怎么样?",
                "请注意: 这里有测试; 谢谢.",
                "明天见, 祝你顺利!",
            ])
        else:
            raw = f"这里有{rng.choice([12, 50, 100, 365, 1500, 2026])}个样本。"
        add(raw, "zh", "pinyin")
        if rng.random() < 0.35:
            add(raw, "zh", "pinyin_pron")

    # --- 4. Other 6 languages (es, fr, de, pt, ko, vi) ---
    other_templates = {
        "es": [
            "La reunión es a las {h}:{mn}.",
            "El precio es de €{amt}.",
            "El descuento es del {pct}%.",
            "Mi teléfono es {ph}.",
            "Hay {num} personas en la sala.",
            "La medida es {dec} metros.",
        ],
        "fr": [
            "Le train part à {h}:{mn}.",
            "Le prix est de {amt} €.",
            "La hausse est de {pct}%.",
            "Il y a {num} étudiants ici.",
            "La valeur est {dec}.",
        ],
        "de": [
            "Der Zug fährt um {h}:{mn} Uhr ab.",
            "Das kostet {amt} €.",
            "Der Anteil liegt bei {pct}%.",
            "Wir haben {num} Teilnehmer.",
            "Der Wert beträgt {dec}.",
        ],
        "pt": [
            "A reunião começa às {h}:{mn}.",
            "O preço é R$ {amt},00.",
            "O desconto é de {pct}%.",
            "Tenho {num} livros novos.",
            "O total é {tho} reais.",
            "A média foi {dec}.",
        ],
        "ko": [
            "회의는 {h}:{mn}에 시작합니다.",
            "가격은 ${amt}입니다.",
            "할인율은 {pct}%입니다.",
            "전화번호는 010-{p1}-{p2}입니다.",
            "총 {num}명이 참석했습니다.",
        ],
        "vi": [
            "Cuộc họp bắt đầu lúc {h}:{mn}.",
            "Giá là ${amt}.",
            "Tỷ lệ đạt {pct}%.",
            "Có {num} người tham gia.",
        ],
    }
    for lang, tmpls in other_templates.items():
        for _ in range(2_400):
            tmpl = rng.choice(tmpls)
            raw = tmpl.format(
                h=rng.randint(0, 23),
                mn=f"{rng.randint(0, 59):02d}",
                amt=rng.randint(1, 999),
                pct=rng.randint(1, 99),
                ph=f"{rng.randint(100,999)}-{rng.randint(1000,9999)}",
                p1=f"{rng.randint(1000,9999)}",
                p2=f"{rng.randint(1000,9999)}",
                num=rng.choice([rng.randint(1, 99), rng.randint(100, 999), rng.randint(1000, 9999)]),
                tho=f"{rng.randint(1, 19)}.{rng.randint(100, 999)}",
                dec=f"{rng.randint(1, 300)},{rng.randint(1, 9)}",
            )
            add(raw, lang, "ipa")

    return cands


def build_targeted_homograph_fixes(blocked: set[str]) -> list[tuple[str, str, str, str]]:
    """Curated novel pairs for the last few JA 辛い and EN bow/read/wind edge cases."""
    rows: list[tuple[str, str, str, str]] = []
    ja_karai_tsurai = [
        # からい (spicy food)
        ("このラーメンはとても辛い。", "このらーめんはとてもからい.", "このらーめんわとてもからい.", "このら'ーめんわ / とても / から'い."),
        ("辛いキムチを食べた。", "からいきむちをたべた.", "からいきむちおたべた.", "から'い / き'むちお / た'べた."),
        ("タイ料理は辛いものが多い。", "たいりょうりはからいものがおおい.", "たいりょーりわからいものがどーい.", "たいりょ'ーりわ / から'い / もの'が / お'ーい."),
        ("麻婆豆腐が思ったより辛い。", "まーぼーどうふがおもったよりからい.", "まーぼーどーふがおもったよりからい.", "まーぼーど'ーふが / おも'ったより / から'い."),
        ("辛いスープが体を温める。", "からいすーぷがからだをあたためる.", "からいすーぷがからだおあたためる.", "から'い / す'ーぷが / からだお / あたため'る."),
        ("このソースはかなり辛い味だ。", "このそーすはかなりからいあじだ.", "このそーすわかなりからいあじだ.", "このそ'ーすわ / か'なり / から'い / あじだ."),
        # つらい (painful/hard emotion)
        ("彼との別れは本当に辛かった。", "かれとのわかれはほんとうにつらかった.", "かれとのわかれわほんとーにつらかった.", "か'れとの / わかれ'わ / ほんとーに / つら'かった."),
        ("辛い思い出は忘れたい。", "つらいおもいではわすれたい.", "つらいおもいでわわすれたい.", "つらい / おもいでわ / わすれた'い."),
        ("辛い日々を乗り越えた。", "つらいひびをのりこえた.", "つらいひびおのりこえた.", "つらい / ひ'びお / のりこ'えた."),
        ("大切な人を失うのは辛い。", "たいせつなひとをうしなうのはつらい.", "たいせつなひとおうしなうのわつらい.", "たいせつな / ひと'お / うしなう'のわ / つらい."),
        ("練習が辛くて諦めそうになった。", "れんしゅうがつらくてあきらめそうになった.", "れんしゅーがつらくてあきらめそーになった.", "れんしゅーが / つら'くて / あきらめそ'ーに / な'った."),
        ("一人暮らしの寂しさが辛い。", "ひとりぐらしのさびしさがつらい.", "ひとりぐらしのさびしさがつらい.", "ひとりぐ'らしの / さび'しさが / つらい."),
    ]
    for txt, kn, kp, ka in ja_karai_tsurai:
        if norm_key(txt) in blocked:
            continue
        # Fix typo in kp for タイ料理
        kp = kp.replace("どーい", "おーい")
        for _ in range(25):
            rows.append((txt, "ja", "kana", kn))
            rows.append((txt, "ja", "kana_pron", kp))
            rows.append((txt, "ja", "kana_accent", ka))

    en_extra = [
        ("She tied a red bow on the parcel.",
         "SH IY1 / T AY1 D / AH0 / R EH1 D / B OW1 / AA1 N / DH AH0 / P AA1 R S AH0 L .",
         "ˈʃi ˈtaɪd ˈə ˈɹɛd ˈboʊ ˈɑn ˈðə ˈpɑɹsəɫ ."),
        ("He shot an arrow with a wooden bow.",
         "HH IY1 / SH AA1 T / AE1 N / EH1 R OW0 / W IH1 DH / AH0 / W UH1 D AH0 N / B OW1 .",
         "ˈhi ˈʃɑt ˈæn ˈɛɹoʊ ˈwɪð ˈə ˈwʊdən ˈboʊ ."),
        ("I read three chapters yesterday.",
         "AY1 / R EH1 D / TH R IY1 / CH AE1 P T ER0 Z / Y EH1 S T ER0 D EY2 .",
         "ˈaɪ ˈɹɛd ˈθɹi ˈtʃæptɝz ˈjɛstɝˌdeɪ ."),
        ("The winter wind is freezing today.",
         "DH AH0 / W IH1 N T ER0 / W IH1 N D / IH1 Z / F R IY1 Z IH0 NG / T AH0 D EY1 .",
         "ˈðə ˈwɪntɝ ˈwɪnd ˈɪz ˈfɹizɪŋ təˈdeɪ ."),
        ("The chilly wind blew all afternoon.",
         "DH AH0 / CH IH1 L IY0 / W IH1 N D / B L UW1 / AO1 L / AE2 F T ER0 N UW1 N .",
         "ˈðə ˈtʃɪɫi ˈwɪnd ˈbɫu ˈɔɫ ˌæftɝˈnun ."),
    ]
    for txt, arpa, ipa in en_extra:
        if norm_key(txt) in blocked:
            continue
        for _ in range(30):
            rows.append((txt, "en", "arpabet", arpa))
            rows.append((txt, "en", "ipa", ipa))
    return rows


def main() -> None:
    rng = random.Random(SEED)
    codec = UniG2PCodec(json.loads(SPEC_PATH.read_text(encoding="utf-8")))
    blocked = load_strict_blocked()
    print(f"Loaded {len(blocked):,} strict blocked keys.", flush=True)

    cands = generate_raw_candidates(blocked, rng)
    print(f"Generated {len(cands):,} raw TN candidates. Distilling via 6 parallel workers...", flush=True)

    n_workers = 6
    chunks = [cands[i::n_workers] for i in range(n_workers)]
    distilled: list[tuple[str, str, str, str]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for part in ex.map(_worker_distill, [(str(MODEL_PATH), ch) for ch in chunks]):
            distilled.extend(part)

    homographs = build_targeted_homograph_fixes(blocked)
    all_rows = distilled + homographs
    print(
        f"Distilled {len(distilled):,} TN rows + {len(homographs):,} homograph rows = {len(all_rows):,} total.",
        flush=True,
    )

    out_path = OUT_DIR / "s6_end2end_tn.npz"
    n, skipped = pack_rows_to_npz(all_rows, codec, out_path, rng)
    print(
        f"Saved {out_path}: {n:,} rows (skipped={skipped:,}), {out_path.stat().st_size / 1e6:.2f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
