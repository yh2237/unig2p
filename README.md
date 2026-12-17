# UniG2P

UTF-8 の文字列から読みや音素列を生成する多言語 G2P モデルです。単一の INT8 ONNX ファイル（92.43 MB）だけで動き、トークナイザや外部辞書（MeCab、OpenJTalk、CMUdict、espeak-ng など）を必要としません。

対応言語は `ja`, `en`, `zh`, `ko`, `es`, `pt`, `fr`, `de`, `nl`, `vi`, `fi`, `ro`, `sv`, `sw`, `yue`, `is` の 16 言語です。入力言語の指定は不要で、出力の `--lang` と `--fmt` だけを選びます。

非自己回帰 6x-CTC、128 Sparse MoE、2-Stage Self-Conditioned CTC（Layer 4 / Layer 6）、3-Layer Refiner を組み合わせた Loop ノード 0 の設計により、CPU 1 スレッドで 20 文字自然文を 11.70 ms、50 文字自然文を 19.15 ms で処理します。推論ランタイムに言語別のルール正規化（TN）や辞書を持たず、192 文字超の長文自動分割、改行・絵文字サニタイズ、ユーザー辞書（`--dict` / `load_overrides`）・インライン読み指定、ストリーミング推論（`predict_stream`）だけを備えた純粋なニューラル G2P 構成です。

学習データと教師モデルは Apache-2.0 / MIT / Public Domain のみを使用し、コードと重みは Apache License 2.0 で公開しています。

## 評価結果（v0.4.0）

単一ファイル `unig2p.int8.onnx`（92.43 MB）の held-out 評価です。出典と採点条件は [docs/benchmarks.md](docs/benchmarks.md) にまとめています。

| スイート | 指標 | v0.3.0 | v0.4.0 |
| :--- | :--- | :---: | :---: |
| `es_ipa_dict` (1,000) | 1 - PER | 100.00% | **100.00%** |
| `sw_ipa_dict` (1,000) | 1 - PER | 100.00% | **100.00%** |
| `vi_ipa_dict` (1,000) | 1 - PER | 99.92% | **99.87%** |
| `ro_ipa_dict` (1,000) | 1 - PER | 99.67% | **99.68%** |
| `fi_ipa_dict` (1,000) | 1 - PER | 99.58% | **99.59%** |
| `pt_ipa_dict` (1,000) | 1 - PER | 99.50% | **99.47%** |
| `fr_ipa_dict` (1,000) | 1 - PER | 99.38% | **99.40%** |
| `ja_ita` (420) | 1 - kana CER | 98.76% | **98.71%** |
| `ko_ipa_dict` (1,000) | 1 - PER | 98.68% | **98.65%** |
| `ja_jsut` (2,831) | 1 - kana CER | 98.18% | **98.21%** |
| `ja_rohan` (4,146) | 1 - kana CER | 97.92% | **97.61%** |
| `is_ipa_dict` (1,000) | 1 - PER | 97.54% | **97.42%** |
| `nl_ipa_dict` (1,000) | 1 - PER | 97.03% | **96.93%** |
| `de_ipa_dict` (1,000) | 1 - PER | 96.77% | **96.67%** |
| `zh_cpp_polyphone` (1,000) | Target accuracy | 95.50% | **95.40%** |
| `ja_jvs_nonpara` (1,000) | 1 - CER | 95.35% | **95.29%** |
| `zh_aishell3` (23,941) | 1 - toned syllable ER | 94.79% | **94.73%** |
| `sv_ipa_dict` (1,000) | 1 - PER | 94.14% | **94.15%** |
| `ja_jkyb_parakeet` (2,000) | Hit accuracy | 94.25% | **94.00%** |
| `ko_ugtphon` (272) | 1 - IPA CER | 93.31% | **93.27%** |
| `en_ipa_dict` (1,000) | 1 - PER | 92.41% | **92.51%** |
| `ja_ipa_dict` (1,000) | 1 - PER | 92.44% | **92.41%** |
| `en_cmudict_oov` (2,000) | 1 - PER | 90.36% | **90.87%** |
| `yue_ipa_dict` (1,000) | 1 - PER | 82.53% | **87.45%** |
| `en_wiki_homograph` (500) | 2-choice acc | 85.40% | **86.40%** |
| `en_sig21` (1,806) | 1 - PER | 84.94% | **85.31%** |
| `ja_tts_g2p_bench` (160) | 2-choice acc | 64.38% | **81.88%** |
| `zh_ipa_dict` (1,000) | 1 - PER | 71.14% | **70.53%** |
| `ja_accent` (JSUT 200) | Phrase F1 / Mora nucleus | 92.60% / 91.22% | **92.82% / 91.69%** |
| Override check (1,189 spans) | Span exact | 99.58% | **99.58%** |

## モデル仕様と推論速度

| 項目 | 値 |
| :--- | :--- |
| モデル | UniG2P-NAR (8L Encoder / 128 Sparse MoE / 2-Stage Self-Conditioned CTC / 6x-CTC + 3L Refiner, 88.9M params) |
| サイズ | 92,429,481 bytes (92.43 MB) |
| SHA-256 | `cc2679f42ec8416863afe2b87ecb1e8636bab140f94da5740764ab6c422f7726` |
| CPU 1-thread p50 | 20ch 固定: 11.18 ms / 20ch 自然文: 11.70 ms / 50ch 自然文: 19.15 ms |

## 使い方

Python 3.10 以上、`numpy`、`onnxruntime` で動きます。Hugging Face から自動取得する場合は `huggingface-hub` も入れてください。

```powershell
pip install -e ".[hub]"
```

### Python API

```python
from unig2p_ort import OverrideRule, UniG2POnnx, load_overrides

# Hugging Face (0yh/unig2p) から自動取得
g2p = UniG2POnnx.from_pretrained("0yh/unig2p")

# ローカルファイルから読み込み
# g2p = UniG2POnnx.from_file("out/unig2p-v0.4.0/unig2p.int8.onnx")

print(g2p.predict("今日は図書館に行く。", "ja", "kana_pron"))
print(g2p.predict("今日は図書館に行く。", "ja", "kana_pron", [OverrideRule("図書館", "ほんのいえ")]))
print(g2p.predict("hyvää päivää", "fi", "ipa"))
print(g2p.predict_batch(["bonjour", "merci"], "fr", "ipa"))

# 文単位のストリーミング変換
for chunk in g2p.predict_stream("今日は晴れです。明日は雨でしょう。", "ja", "kana_pron"):
    print(chunk, end="")
```

### CLI

```powershell
unig2p --model out/unig2p-v0.4.0/unig2p.int8.onnx --lang ja --fmt kana_pron "今日は図書館に行く。"
# => きょーわとしょかんにいく.

unig2p --model out/unig2p-v0.4.0/unig2p.int8.onnx --lang ja --fmt kana_accent "雨が降って、箸で橋の上の端を食べた。"
# => あ'めが / ふ'って, / は'しで / はしのうえの / はしお / た'べた.

unig2p --model out/unig2p-v0.4.0/unig2p.int8.onnx --lang ja --fmt kana_pron --override "図書館=ほんのいえ" "今日は図書館に行く。"
# => きょーわほんのいえにいく.

# ユーザー辞書ファイル（JSON / TSV / 表記=読み）を利用
unig2p --model out/unig2p-v0.4.0/unig2p.int8.onnx --lang ja --fmt kana_pron --dict user_dict.tsv "今日は図書館に行く。"

unig2p --model out/unig2p-v0.4.0/unig2p.int8.onnx --lang en --fmt ipa "He read the book yesterday."
# => hiː ɹɛd ðə bʊk ˈjɛstɚˌdeɪ .

unig2p --model out/unig2p-v0.4.0/unig2p.int8.onnx --lang zh --fmt pinyin "中国银行行长出席会议。"
# => zhong1 guo2 yin2 hang2 hang2 zhang3 chu1 xi2 hui4 yi4 。

unig2p --model out/unig2p-v0.4.0/unig2p.int8.onnx --lang fi --fmt ipa "hyvää päivää"
# => ˈhyvææ ˈpæivææ
```

| オプション | 内容 |
| :--- | :--- |
| `--lang` | `ja`, `en`, `zh`, `ko`, `es`, `pt`, `fr`, `de`, `nl`, `vi`, `fi`, `ro`, `sv`, `sw`, `yue`, `is` |
| `--fmt` | `kana_pron`, `kana`, `kana_accent`, `ipa`, `arpabet`, `pinyin`, `pinyin_pron`, `hangul_pron` *(experimental)* |
| `--dict` | ユーザー辞書ファイル（JSON / TSV / `表記=読み`、複数指定可） |
| `--override` | `表記=読み`（複数指定可） |
| `--stdin` | 標準入力を 1 行ずつ変換（本文省略時も同様） |

## 既知の制限事項（Known Limitations）

`ko/hangul_pron` は experimental です。韓国語の実用用途には `ko/ipa`（98.65%）を推奨します。また、`yue/ipa` は単語変換で 87.45% ですが、長い自由文は 6x-CTC の出力枠と声調バーの UTF-8 表現の制約により experimental 扱いです（次期バージョンでデコーダ語彙を拡張予定）。

`predict_batch` は既定の `exact=True` で単文 `predict` と 100% 一致します。`exact=False` を指定すると動的バッチ ONNX 推論で高速化できますが、INT8 `DynamicQuantizeLinear` のバッチ内スケール共有により微小な差異が生じる場合があります。

推論ランタイムは純粋 0-Dict / 0-TN 構成（言語別のテキスト正規化ルールなし）です。一部の数値・単位・時刻はモデル本体に学習させていますが、通貨・記号（`℃`, `〒`, 全角符号など）・英語 ARPAbet の敬称や数値・欧州語の通貨や時刻を安定して読むには前段でのテキスト正規化（TN）パイプラインを推奨します（根本的な語彙刷新は v0.5.0 で対応予定）。高難度な同形異音語や固有名詞は `--dict` / `--override` で確実に補正できます。

## 関連資料

設計の詳細は [アーキテクチャ](docs/architecture.md)、全スイートの採点条件は [評価ベンチマーク](docs/benchmarks.md) にまとめています。

## ライセンス

Apache License 2.0（[LICENSE](LICENSE)）
