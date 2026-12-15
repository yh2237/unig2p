# UniG2P

UTF-8 の文字列から読みや音素列を生成する、多言語 G2P モデルです。単一の INT8 ONNX ファイル（51.08 MB）だけで動き、トークナイザや外部辞書（MeCab、OpenJTalk、CMUdict、espeak-ng など）を必要としません。

- `ja`, `en`, `zh`, `ko`, `es`, `pt`, `fr`, `de`, `nl`, `vi` の 10 言語に対応します。入力言語の指定は不要で、出力の `--lang` と `--fmt` だけを選びます。
- 非自己回帰 6x-CTC + 64 Sparse MoE（Loop ノード 0）により、CPU 1 スレッドで 20 文字文を 9.2 ms、50 文字文を 14.2 ms で処理します。
- 192 文字を超える長文の自動分割、数字・通貨・時刻・郵便番号の軽量正規化、インライン読み指定（override）、日英中韓のコードスイッチングに対応します。
- 学習データと教師モデルは Apache-2.0 / MIT / Public Domain のみを使用し、コードと重みは Apache License 2.0 で公開しています。

## 評価結果（v0.2.0）

単一ファイル `unig2p.int8.onnx`（51.08 MB）の held-out 評価です。出典と採点条件は [docs/benchmarks.md](docs/benchmarks.md) を参照してください。

| スイート | 指標 | v0.2.0 |
| :--- | :--- | :---: |
| `es_ipa_dict` (1,000) | 1 - PER | 100.00% |
| `vi_ipa_dict` (1,000) | 1 - PER | 99.92% |
| `pt_ipa_dict` (1,000) | 1 - PER | 99.52% |
| `fr_ipa_dict` (1,000) | 1 - PER | 99.32% |
| `ja_ita` (420) | 1 - kana CER | 98.78% |
| `ko_ipa_dict` (1,000) | 1 - PER | 98.60% |
| `ja_jsut` (2,831) | 1 - kana CER | 98.13% |
| `ja_rohan` (4,146) | 1 - kana CER | 97.88% |
| `nl_ipa_dict` (1,000) | 1 - PER | 96.75% |
| `de_ipa_dict` (1,000) | 1 - PER | 96.57% |
| `zh_cpp_polyphone` (1,000) | Target accuracy | 96.10% |
| `ja_jvs_nonpara` (1,000) | 1 - CER | 95.35% |
| `zh_aishell3` (23,941) | 1 - toned syllable ER | 94.78% |
| `ja_jkyb_parakeet` (2,000) | Hit accuracy | 93.60% |
| `ko_ugtphon` (272) | 1 - IPA CER | 93.27% |
| `ja_ipa_dict` (1,000) | 1 - PER | 92.67% |
| `en_ipa_dict` (1,000) | 1 - PER | 91.90% |
| `en_cmudict_oov` (2,000) | 1 - PER | 90.56% |
| `en_wiki_homograph` (500) | 2-choice acc | 88.80% |
| `en_sig21` (1,806) | 1 - PER | 84.87% |
| Override check (1,189 spans) | Span exact | 99.58% |

## モデル仕様と推論速度

| 項目 | 値 |
| :--- | :--- |
| モデル | UniG2P-NAR (8L Encoder / 64 Sparse MoE / 6x-CTC + 2L Refiner, 48.8M params) |
| サイズ | 51,081,871 bytes (51.08 MB) |
| SHA-256 | `24372deed1913ca00fd88b8718b0b5bbbd1196db022ad93b1a962326b5447021` |
| CPU 1-thread p50 | 20ch 固定: 7.43 ms / 20ch 自然文: 9.22 ms / 50ch 自然文: 14.20 ms |

## 使い方

Python 3.10 以上、`numpy`、`onnxruntime` で動きます。

```powershell
pip install -e .
```

### CLI

```powershell
unig2p --model out/unig2p-v0.2.0/unig2p.int8.onnx --lang ja --fmt kana_pron "今日は図書館に行く。"
# => きょーわとしょかんにいく.

unig2p --model out/unig2p-v0.2.0/unig2p.int8.onnx --lang ja --fmt kana_accent "雨が降って、箸で橋の上の端を食べた。"
# => あ'めが / ふ'って, / は'しで / はしの / うえの / はしお / た'べた.

unig2p --model out/unig2p-v0.2.0/unig2p.int8.onnx --lang ja --fmt kana_pron "今日は你好と안녕하세요と言った。"
# => きょーわにーはおとあんにょんはせよといった.

unig2p --model out/unig2p-v0.2.0/unig2p.int8.onnx --lang ja --fmt kana_pron --override "図書館=ほんのいえ" "今日は図書館に行く。"
# => きょーわほんのいえにいく.

unig2p --model out/unig2p-v0.2.0/unig2p.int8.onnx --lang en --fmt ipa "He read the book yesterday."
# => ˈhi ɹɛd ðə bʊk ˈjɛstɚdeɪ .

unig2p --model out/unig2p-v0.2.0/unig2p.int8.onnx --lang zh --fmt pinyin "中国银行行长出席会议。"
# => zhong1 guo2 yin2 hang2 hang2 zhang3 chu1 xi2 hui4 yi4 。

unig2p --model out/unig2p-v0.2.0/unig2p.int8.onnx --lang fr --fmt ipa "bonjour"
# => bɔ̃ʒuʁ
```

- `--lang`: `ja`, `en`, `zh`, `ko`, `es`, `pt`, `fr`, `de`, `nl`, `vi`
- `--fmt`: `kana_pron`, `kana`, `kana_accent`, `ipa`, `arpabet`, `pinyin`, `pinyin_pron`, `hangul_pron`, `romaji`
- `--override`: `表記=読み`（複数指定可）
- `--stdin`（または本文省略）: 標準入力を 1 行ずつ変換

### Python API

```python
from unig2p_ort import OverrideRule, UniG2POnnx

g2p = UniG2POnnx.from_file("out/unig2p-v0.2.0/unig2p.int8.onnx")
print(g2p.predict("今日は図書館に行く。", "ja", "kana_pron"))
print(g2p.predict("今日は図書館に行く。", "ja", "kana_pron", [OverrideRule("図書館", "ほんのいえ")]))
print(g2p.predict_batch(["bonjour", "merci"], "fr", "ipa"))
```

## 関連資料

- [アーキテクチャ](docs/architecture.md)
- [評価ベンチマーク](docs/benchmarks.md)

## ライセンス

Apache License 2.0（[LICENSE](LICENSE)）
