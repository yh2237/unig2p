# UniG2P

UTF-8 の文字列から読みや音素列を生成する、多言語 G2P モデルです。単一の INT8 ONNX ファイル（91.09 MB）だけで動き、トークナイザや外部辞書（MeCab、OpenJTalk、CMUdict、espeak-ng など）を必要としません。

- `ja`, `en`, `zh`, `ko`, `es`, `pt`, `fr`, `de`, `nl`, `vi`, `fi`, `ro`, `sv`, `sw`, `yue`, `is` の 16 言語に対応します。入力言語の指定は不要で、出力の `--lang` と `--fmt` だけを選びます。
- 非自己回帰 6x-CTC + 128 Sparse MoE + Layer-4 Self-Conditioned CTC（Loop ノード 0）により、CPU 1 スレッドで 20 文字自然文を 10.68 ms、50 文字自然文を 18.41 ms で処理します。
- 192 文字を超える長文の自動分割、数字・通貨・単位・URL・メールの軽量正規化、インライン読み指定（override）、日英中韓のコードスイッチングに対応します。
- 学習データと教師モデルは Apache-2.0 / MIT / Public Domain のみを使用し、コードと重みは Apache License 2.0 で公開しています。

## 評価結果（v0.3.0）

単一ファイル `unig2p.int8.onnx`（91.09 MB）の held-out 評価です。出典と採点条件は [docs/benchmarks.md](docs/benchmarks.md) を参照してください。

| スイート | 指標 | v0.3.0 |
| :--- | :--- | :---: |
| `es_ipa_dict` (1,000) | 1 - PER | 100.00% |
| `sw_ipa_dict` (1,000) | 1 - PER | 100.00% |
| `vi_ipa_dict` (1,000) | 1 - PER | 99.92% |
| `ro_ipa_dict` (1,000) | 1 - PER | 99.67% |
| `fi_ipa_dict` (1,000) | 1 - PER | 99.58% |
| `pt_ipa_dict` (1,000) | 1 - PER | 99.50% |
| `fr_ipa_dict` (1,000) | 1 - PER | 99.38% |
| `ja_ita` (420) | 1 - kana CER | 98.76% |
| `ko_ipa_dict` (1,000) | 1 - PER | 98.68% |
| `ja_jsut` (2,831) | 1 - kana CER | 98.18% |
| `ja_rohan` (4,146) | 1 - kana CER | 97.92% |
| `is_ipa_dict` (1,000) | 1 - PER | 97.54% |
| `nl_ipa_dict` (1,000) | 1 - PER | 97.03% |
| `de_ipa_dict` (1,000) | 1 - PER | 96.77% |
| `zh_cpp_polyphone` (1,000) | Target accuracy | 95.50% |
| `ja_jvs_nonpara` (1,000) | 1 - CER | 95.35% |
| `zh_aishell3` (23,941) | 1 - toned syllable ER | 94.79% |
| `ja_jkyb_parakeet` (2,000) | Hit accuracy | 94.25% |
| `sv_ipa_dict` (1,000) | 1 - PER | 94.14% |
| `ko_ugtphon` (272) | 1 - IPA CER | 93.31% |
| `ja_ipa_dict` (1,000) | 1 - PER | 92.44% |
| `en_ipa_dict` (1,000) | 1 - PER | 92.41% |
| `en_cmudict_oov` (2,000) | 1 - PER | 90.36% |
| `en_wiki_homograph` (500) | 2-choice acc | 85.40% |
| `en_sig21` (1,806) | 1 - PER | 84.94% |
| `yue_ipa_dict` (1,000) | 1 - PER | 82.53% |
| `zh_ipa_dict` (1,000) | 1 - PER | 71.14% |
| `ja_accent` (JSUT 200) | Phrase F1 / Mora nucleus | 92.60% / 91.22% |
| Override check (1,189 spans) | Span exact | 99.58% |

## モデル仕様と推論速度

| 項目 | 値 |
| :--- | :--- |
| モデル | UniG2P-NAR (8L Encoder / 128 Sparse MoE / Layer-4 Self-Conditioned CTC / 6x-CTC + 2L Refiner, 87.6M params) |
| サイズ | 91,092,871 bytes (91.09 MB) |
| SHA-256 | `b8ba47c726a00333dec11ee430fe7c96549e1eef4fe50d54e762d8ab05ab8678` |
| CPU 1-thread p50 | 20ch 固定: 11.13 ms / 20ch 自然文: 10.68 ms / 50ch 自然文: 18.41 ms |

## 使い方

Python 3.10 以上、`numpy`、`onnxruntime` で動きます。Hugging Face から自動取得する場合は `huggingface-hub` も入れてください。

```powershell
pip install -e ".[hub]"
```

### Python API

```python
from unig2p_ort import OverrideRule, UniG2POnnx

# Hugging Face (0yh/unig2p) から自動取得
g2p = UniG2POnnx.from_pretrained("0yh/unig2p")

# ローカルファイルから読み込み
# g2p = UniG2POnnx.from_file("out/unig2p-v0.3.0/unig2p.int8.onnx")

print(g2p.predict("今日は図書館に行く。", "ja", "kana_pron"))
print(g2p.predict("今日は図書館に行く。", "ja", "kana_pron", [OverrideRule("図書館", "ほんのいえ")]))
print(g2p.predict("hyvää päivää", "fi", "ipa"))
print(g2p.predict_batch(["bonjour", "merci"], "fr", "ipa"))
```

### CLI

```powershell
unig2p --model out/unig2p-v0.3.0/unig2p.int8.onnx --lang ja --fmt kana_pron "今日は図書館に行く。"
# => きょーわとしょかんにいく.

unig2p --model out/unig2p-v0.3.0/unig2p.int8.onnx --lang ja --fmt kana_accent "雨が降って、箸で橋の上の端を食べた。"
# => あ'めが / ふ'って, / は'しで / はしの / うえの / はしお / た'べた.

unig2p --model out/unig2p-v0.3.0/unig2p.int8.onnx --lang ja --fmt kana_pron "今日は你好と안녕하세요と言った。"
# => きょーわにーはおとあんにょんはせよといった.

unig2p --model out/unig2p-v0.3.0/unig2p.int8.onnx --lang ja --fmt kana_pron --override "図書館=ほんのいえ" "今日は図書館に行く。"
# => きょーわほんのいえにいく.

unig2p --model out/unig2p-v0.3.0/unig2p.int8.onnx --lang en --fmt ipa "He read the book yesterday."
# => hi ɹɛd ðə bʊk ˈjɛstɚdeɪ .

unig2p --model out/unig2p-v0.3.0/unig2p.int8.onnx --lang zh --fmt pinyin "中国银行行长出席会议。"
# => zhong1 guo2 yin2 hang2 hang2 zhang3 chu1 xi2 hui4 yi4 。

unig2p --model out/unig2p-v0.3.0/unig2p.int8.onnx --lang fi --fmt ipa "hyvää päivää"
# => ˈhyʋæː ˈpæiʋæː
```

- `--lang`: `ja`, `en`, `zh`, `ko`, `es`, `pt`, `fr`, `de`, `nl`, `vi`, `fi`, `ro`, `sv`, `sw`, `yue`, `is`
- `--fmt`: `kana_pron`, `kana`, `kana_accent`, `ipa`, `arpabet`, `pinyin`, `pinyin_pron`, `hangul_pron`, `romaji`
- `--override`: `表記=読み`（複数指定可）
- `--stdin`（または本文省略）: 標準入力を 1 行ずつ変換

## 関連資料

- [アーキテクチャ](docs/architecture.md)
- [評価ベンチマーク](docs/benchmarks.md)
- 純 Go 推論実装: [unig2p-go](https://github.com/yh2237/unig2p-go)

## ライセンス

Apache License 2.0（[LICENSE](LICENSE)）
