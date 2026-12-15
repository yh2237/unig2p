# UniG2P v0.1.0

UTF-8 の文字列から指定した形式の読みや音素列を生成する、スクラッチ構築の多言語 G2P モデルです。トークナイザや外部辞書を使わず、単一の非自己回帰（NAR）INT8 ONNX ファイルだけで高速に推論できます。

- 単一の INT8 ONNX ファイル（51.07 MB、外部テンソル 0、Loop ノード 0）で動作し、MeCab や OpenJTalk、espeak-ng、CMUdict などの外部辞書や形態素解析器を読み込みません。
- トークン単位 Top-1 Sparse MoE（64 エキスパート / 48.8M パラメータ）と 6x アップサンプル CTC の単一パス非自己回帰アーキテクチャにより、CPU 1-thread・batch 1 の条件で 50 文字の自然文を 15 ms 未満で処理できます（日本語 13.63 ms、英語 13.64 ms、中国語 12.30 ms）。
- 日本語 (`ja`)、英語 (`en`)、中国語 (`zh`)、韓国語 (`ko`)、スペイン語 (`es`)、ポルトガル語 (`pt`) の 6 言語に対応します。入力言語の指定は不要で、出力先の `--lang` と `--fmt` だけを指定します。
- 日英中韓の異言語混在（コードスイッチング）に対応し、`--lang ja --fmt kana_pron` で `OpenAIのChatGPTとPython` や `今日は你好と안녕하세요と言った。` のような入力を単一パスで自然に変換できます。
- 日本語の数字・日付・時刻・助数詞やピッチアクセント（`kana_accent`）にも対応します（Apache-2.0 で公開されている Google Mecari の蒸留データを使用）。
- 推論時のインライン読み指定（override）に対応し、固有名詞や造語の読みを複数指定できます。合成ストレステスト（held-out `check` 1,189 スパン）で 99.58%（`ja/kana`・`ja/kana_pron`・`zh/pinyin`・`ko/ipa`・`es/ipa` は 100.00%）の一致率を確認しています。
- 学習データと教師モデルは 100% Apache-2.0、MIT、Public Domain の公開資料を使用しています。コードとモデル重みは Apache License 2.0 で提供します。

## 評価結果

v0.1.0 の主要評価結果です。各データセットの出典と採点仕様は [docs/benchmarks.md](docs/benchmarks.md) にまとめています。

| スイート | 指標 | v0.1.0 (NAR) |
| :--- | :--- | :---: |
| `es_ipa_dict` (1,000) | 1 - PER | 100.00% |
| `pt_ipa_dict` (1,000) | 1 - PER | 99.45% |
| `ja_ita` (420) | 1 - kana CER | 98.77% |
| `ja_jsut` (2,831) | 1 - kana CER | 97.98% |
| `ja_rohan` (4,146) | 1 - kana CER | 97.82% |
| `zh_cpp_polyphone` (1,000) | Target accuracy | 95.70% |
| `ko_ipa_dict` (1,000) | 1 - PER | 95.20% |
| `ja_jvs_nonpara` (1,000) | 1 - CER | 95.02% |
| `ja_jkyb_parakeet` (2,000) | Hit accuracy | 93.85% |
| `zh_aishell3` (23,941) | 1 - toned syllable ER | 93.03% |
| `ja_ipa_dict` (1,000) | 1 - PER | 92.41% |
| `en_ipa_dict` (1,000) | 1 - PER | 91.73% |
| `ko_ugtphon` (272) | 1 - IPA CER | 91.65% |
| `en_cmudict_oov` (2,000) | 1 - PER | 89.35% |
| `en_wiki_homograph` (全 1,602 問) | 2-choice acc | 87.14% |
| `en_sig21` (1,806) | 1 - PER | 84.90% |
| Override ストレステスト (1,189 spans) | Span exact | 99.58% |

## モデル仕様と推論速度

| 項目 | 値 |
| :--- | :--- |
| アーキテクチャ | UniG2P-NAR (8L Encoder / 64 Sparse MoE Experts / 6x-CTC + 2L Refiner, 48.8M params) |
| ファイルサイズ | 51,072,877 bytes (51.07 MB) |
| SHA-256 | `88b91e77eafc5583b5e098d3cbefa691a32b6bdcb69cf0aec43709770990ccc0` |
| 日本語 20 文字自然文 (`JA20`) | 7.97 ms (CPU 1-thread 中央値) |
| 日本語 50 文字自然文 (`JA50`) | 13.63 ms (CPU 1-thread 中央値) |
| 英語 20 文字自然文 (`EN20`) | 8.69 ms (CPU 1-thread 中央値) |
| 英語 50 文字自然文 (`EN50`) | 13.64 ms (CPU 1-thread 中央値) |
| 中国語 24 文字 `pinyin` (`ZH24`) | 9.25 ms (CPU 1-thread 中央値) |
| 中国語 49 文字 `pinyin` (`ZH49`) | 12.30 ms (CPU 1-thread 中央値) |

## インストールと使い方

Python 3.10 以上と `numpy`、`onnxruntime` が必要です。リポジトリ直下で次のコマンドを実行してインストールします。

```powershell
pip install -e .
```

### CLI

インストール後は `unig2p` コマンドから推論を実行できます。

```powershell
unig2p --model out/unig2p-v0.1.0/unig2p.int8.onnx --lang ja --fmt kana_pron "今日は図書館に行く。"
unig2p --model out/unig2p-v0.1.0/unig2p.int8.onnx --lang ja --fmt kana_pron "2026年12月15日に3冊買った。"
unig2p --model out/unig2p-v0.1.0/unig2p.int8.onnx --lang ja --fmt kana_accent "雨が降って、箸で橋の上の端を食べた。"
unig2p --model out/unig2p-v0.1.0/unig2p.int8.onnx --lang ja --fmt kana_pron "今日は你好と안녕하세요と言った。"
unig2p --model out/unig2p-v0.1.0/unig2p.int8.onnx --lang ja --fmt kana_pron --override "図書館=ほんのいえ" "今日は図書館に行く。"
unig2p --model out/unig2p-v0.1.0/unig2p.int8.onnx --lang en --fmt ipa "He read the book yesterday."
unig2p --model out/unig2p-v0.1.0/unig2p.int8.onnx --lang zh --fmt pinyin "中国银行行长出席会议。"
```

パッケージをインストールせずに直接実行するときは、`runtime/python/unig2p_cli.py` を指定します。

```powershell
python -X utf8 runtime/python/unig2p_cli.py --model out/unig2p-v0.1.0/unig2p.int8.onnx --lang ja --fmt kana_pron "今日は図書館に行く。"
```

- `--lang`: 出力先の言語（`ja`, `en`, `zh`, `ko`, `es`, `pt`）
- `--fmt`: 出力形式（`kana_pron`, `kana`, `kana_accent`, `ipa`, `arpabet`, `pinyin`, `pinyin_pron` など）
- `--override`: `表記=読み` の組を 1 回の実行で複数指定可能
- 本文の省略時: 標準入力を 1 行ずつ処理

### Python API

```python
from unig2p_ort import OverrideRule, UniG2POnnx

g2p = UniG2POnnx.from_file("out/unig2p-v0.1.0/unig2p.int8.onnx")
print(g2p.predict("今日は図書館に行く。", "ja", "kana_pron"))
print(g2p.predict("今日は図書館に行く。", "ja", "kana_pron", [OverrideRule("図書館", "ほんのいえ")]))
```

## 関連資料

- [アーキテクチャ設計（UniG2P-NAR）](docs/architecture.md)
- [評価ベンチマークの仕様と出典](docs/benchmarks.md)

## ライセンス

Apache License 2.0（[LICENSE](LICENSE)）
