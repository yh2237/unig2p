# UniG2P v0.4.0 評価ベンチマーク

公開コーパスと辞書から学習データと重複しない held-out テストを作り、単一ファイル `out/unig2p-v0.4.0/unig2p.int8.onnx`（92.43 MB）のバッチ 1 推論で測定しました。

## テスト結果一覧（16 言語）

| スイート | 言語 | 出典 | 件数 | 指標 | v0.1.0 | v0.2.0 | v0.3.0 | v0.4.0 |
| :--- | :---: | :--- | ---: | :--- | :---: | :---: | :---: | :---: |
| `es_ipa_dict` | es | open-dict-data/ipa-dict | 1,000 | 1 - PER | 100.00% | 100.00% | 100.00% | **100.00%** |
| `sw_ipa_dict` | sw | open-dict-data/ipa-dict | 1,000 | 1 - PER | — | — | 100.00% | **100.00%** |
| `vi_ipa_dict` | vi | open-dict-data/ipa-dict (vi_N) | 1,000 | 1 - PER | — | 99.92% | 99.92% | **99.87%** |
| `ro_ipa_dict` | ro | open-dict-data/ipa-dict | 1,000 | 1 - PER | — | — | 99.67% | **99.68%** |
| `fi_ipa_dict` | fi | open-dict-data/ipa-dict | 1,000 | 1 - PER | — | — | 99.58% | **99.59%** |
| `pt_ipa_dict` | pt | open-dict-data/ipa-dict (pt_BR) | 1,000 | 1 - PER | 99.45% | 99.52% | 99.50% | **99.47%** |
| `fr_ipa_dict` | fr | open-dict-data/ipa-dict (fr_FR) | 1,000 | 1 - PER | — | 99.32% | 99.38% | **99.40%** |
| `ja_ita` | ja | [ITA コーパス](https://github.com/mmorise/ita-corpus) | 420 | 発音かな 1 - CER | 98.77% | 98.78% | 98.76% | **98.71%** |
| `ko_ipa_dict` | ko | open-dict-data/ipa-dict | 1,000 | 1 - PER | 95.20% | 98.60% | 98.68% | **98.65%** |
| `ja_jsut` | ja | [JSUT BASIC5000](https://github.com/sarulab-speech/jsut-label) | 2,831 | 発音かな 1 - CER | 97.98% | 98.13% | 98.18% | **98.21%** |
| `ja_rohan` | ja | [ROHAN4600](https://github.com/mmorise/rohan4600) | 4,146 | 発音かな 1 - CER | 97.82% | 97.88% | 97.92% | **97.61%** |
| `is_ipa_dict` | is | open-dict-data/ipa-dict | 1,000 | 1 - PER | — | — | 97.54% | **97.42%** |
| `nl_ipa_dict` | nl | open-dict-data/ipa-dict | 1,000 | 1 - PER | — | 96.75% | 97.03% | **96.93%** |
| `de_ipa_dict` | de | open-dict-data/ipa-dict | 1,000 | 1 - PER | — | 96.57% | 96.77% | **96.67%** |
| `zh_cpp_polyphone` | zh | [CPP (g2pM)](https://github.com/kakaobrain/g2pm) | 1,000 | 指定位置正解率 | 95.70% | 96.10% | 95.50% | **95.40%** |
| `ja_jvs_nonpara` | ja | JVS nonpara30 | 1,000 | 発音かな 1 - CER | 95.02% | 95.35% | 95.35% | **95.29%** |
| `zh_aishell3` | zh | [AISHELL-3](https://www.openslr.org/93/) | 23,941 | 声調付き音節 1 - ER | 93.03% | 94.78% | 94.79% | **94.73%** |
| `sv_ipa_dict` | sv | open-dict-data/ipa-dict | 1,000 | 1 - PER | — | — | 94.14% | **94.15%** |
| `ja_jkyb_parakeet` | ja | JKYB / Parakeet 同形異音語 | 2,000 | 対象語一致率 | 93.85% | 93.60% | 94.25% | **94.00%** |
| `ko_ugtphon` | ko | [UGTPHON](https://github.com/naver-ai/UGTPHON) | 272 | 空白除去 IPA 1 - CER | 91.65% | 93.27% | 93.31% | **93.27%** |
| `en_ipa_dict` | en | open-dict-data/ipa-dict (en_US) | 1,000 | 1 - PER | 91.73% | 91.90% | 92.41% | **92.51%** |
| `ja_ipa_dict` | ja | open-dict-data/ipa-dict | 1,000 | 1 - PER | 92.41% | 92.67% | 92.44% | **92.41%** |
| `en_cmudict_oov` | en | CMUdict OOV 分割 | 2,000 | 1 - PER | 89.35% | 90.56% | 90.36% | **90.87%** |
| `yue_ipa_dict` | yue | open-dict-data/ipa-dict | 1,000 | 1 - PER | — | — | 82.53% | **87.45%** |
| `en_wiki_homograph` | en | Google Wikipedia Homograph | 500 | 2 択正解率 | 89.40% | 88.80% | 85.40% | **86.40%** |
| `en_sig21` | en | [SIGMORPHON 2021](https://github.com/sigmorphon/2021-task1) (eng_us) | 1,806 | 1 - PER | 84.90% | 84.87% | 84.94% | **85.31%** |
| `ja_tts_g2p_bench` | ja | 同形異音語 2 択 | 160 | 2 択正解率 | 66.25% | 64.38% | 64.38% | **81.88%** |
| `zh_ipa_dict` | zh | open-dict-data/ipa-dict (zh_hans) | 1,000 | 1 - PER | 65.90% | 70.59% | 71.14% | **70.53%** |
| Override (`check`) | 6 言語 | 合成読み指定テスト | 1,189 spans | スパン完全一致率 | 99.58% | 99.58% | 99.58% | **99.58%** |

## 日本語ピッチアクセント定量評価（`eval_ja_accent.py`）

held-out `ja_jsut` 200 文について、Apache-2.0 の Google Mecari WASM 出力を参照ラベルとしてアクセント句境界とアクセント核を評価しました。

| 指標 | v0.3.0 | v0.4.0 |
| :--- | :---: | :---: |
| アクセント句境界 F1（P / R） | 92.60% (91.35% / 93.89%) | **92.82%** (92.31% / 93.33%) |
| モーラ単位アクセント核一致率 | 91.22% (4,853 / 5,320) | **91.69%** (4,878 / 5,320) |
| アクセント句単位核完全一致率 | 63.27% (696 / 1,100) | **65.00%** (715 / 1,100) |
| かな CER / 文完全一致率 | 0.71% / 87.00% | **0.66%** / **88.00%** |

## 実運用チェック（`eval_practical_v020.py`）

| 項目 | v0.1.0 | v0.2.0 | v0.3.0 | v0.4.0 (0-TN) |
| :--- | :---: | :---: | :---: | :---: |
| 英語 不正 ARPAbet 率（CMUdict OOV 2,000 語） | 4.75% | 0.00% | 0.00% | **0.00%** |
| 英語 文脈同綴異音語（IPA / ARPAbet 36 問） | 69.4% / 52.8% | 97.2% / 91.7% | 94.4% / 91.7% | **91.7% / 91.7%** |
| 英語 頭字語・IT 固有名詞（15 語） | 20.0% | 100.0% | 100.0% | **100.0%** |
| 日本語 記号・単位・URL 読み（20 問） | 30.0% | 80.0% | 85.0% | **85.0%** |
| 日本語 `kana_accent` 構造（10 文） | 80.0% | 100.0% | 100.0% | **100.0%** |
| スペイン語 逆疑問符・逆感嘆符保持（5 文） | 0/5 | 0/5 | 5/5 | **5/5** |
| ポルトガル語 置換文字 `\ufffd`（1,000 語） | 1/1000 | 0/1000 | 0/1000 | **0/1000** |
| 長文自動分割 & Override 境界保護（3 言語） | 切り捨て | 3/3 PASS | 3/3 PASS | **3/3 PASS** |

## リーク防止と採点ルール

全ベンチマーク入力（NFKC 正規化・小文字化、計 132,492 件）を除外リストに登録し、学習データ構築時に除外しています。候補選定は `dev` 分割だけで行い、`test` と `check` は最終評価に固定しています。

誤り率（CER / PER / ER）は、全行の Levenshtein 距離の総和を参照単位数の総和で割って算出します。日本語はひらがなに統一して句読点と空白を除き、「を／お」「ぢ／じ」「づ／ず」と長母音表記の揺れを吸収した上で長短・促音・有声無声を区別します。

## 推論速度の計測条件

Windows / ONNX Runtime（`CPUExecutionProvider`, `intra_op_num_threads=1`, `inter_op_num_threads=1`, batch 1, warmup 12 / repeat 80）。

| 条件 | p50 | p95 | p99 |
| :--- | :---: | :---: | :---: |
| 20 文字固定 (`fixed20x40`) | 11.18 ms | 13.98 ms | 18.89 ms |
| 20 文字自然文 (`natural20`) | 11.70 ms | 14.59 ms | 17.23 ms |
| 50 文字自然文 (`natural50`) | 19.15 ms | 22.61 ms | 33.51 ms |
