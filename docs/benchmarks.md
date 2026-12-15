# UniG2P v0.2.0 評価ベンチマーク

公開コーパスと辞書から学習データと重複しない held-out テストを作り、単一ファイル `out/unig2p-v0.2.0/unig2p.int8.onnx`（51.08 MB）のバッチ 1 推論で測定しました。

## テスト結果一覧

| スイート | 言語 | 出典 | 件数 | 指標 | v0.1.0 | v0.2.0 |
| :--- | :---: | :--- | ---: | :--- | :---: | :---: |
| `es_ipa_dict` | es | open-dict-data/ipa-dict | 1,000 | 1 - PER | 100.00% | **100.00%** |
| `vi_ipa_dict` | vi | open-dict-data/ipa-dict (vi_N) | 1,000 | 1 - PER | — | **99.92%** |
| `pt_ipa_dict` | pt | open-dict-data/ipa-dict (pt_BR) | 1,000 | 1 - PER | 99.45% | **99.52%** |
| `fr_ipa_dict` | fr | open-dict-data/ipa-dict (fr_FR) | 1,000 | 1 - PER | — | **99.32%** |
| `ja_ita` | ja | [ITA コーパス](https://github.com/mmorise/ita-corpus) | 420 | 発音かな 1 - CER | 98.77% | **98.78%** |
| `ko_ipa_dict` | ko | open-dict-data/ipa-dict | 1,000 | 1 - PER | 95.20% | **98.60%** |
| `ja_jsut` | ja | [JSUT BASIC5000](https://github.com/sarulab-speech/jsut-label) | 2,831 | 発音かな 1 - CER | 97.98% | **98.13%** |
| `ja_rohan` | ja | [ROHAN4600](https://github.com/mmorise/rohan4600) | 4,146 | 発音かな 1 - CER | 97.82% | **97.88%** |
| `nl_ipa_dict` | nl | open-dict-data/ipa-dict | 1,000 | 1 - PER | — | **96.75%** |
| `de_ipa_dict` | de | open-dict-data/ipa-dict | 1,000 | 1 - PER | — | **96.57%** |
| `zh_cpp_polyphone` | zh | [CPP (g2pM)](https://github.com/kakaobrain/g2pm) | 1,000 | 指定位置正解率 | 95.70% | **96.10%** |
| `ja_jvs_nonpara` | ja | JVS nonpara30 | 1,000 | 発音かな 1 - CER | 95.02% | **95.35%** |
| `zh_aishell3` | zh | [AISHELL-3](https://www.openslr.org/93/) | 23,941 | 声調付き音節 1 - ER | 93.03% | **94.78%** |
| `ja_jkyb_parakeet` | ja | JKYB / Parakeet 同形異音語 | 2,000 | 対象語一致率 | 93.85% | 93.60% |
| `ko_ugtphon` | ko | [UGTPHON](https://github.com/naver-ai/UGTPHON) | 272 | 空白除去 IPA 1 - CER | 91.65% | **93.27%** |
| `ja_ipa_dict` | ja | open-dict-data/ipa-dict | 1,000 | 1 - PER | 92.41% | **92.67%** |
| `en_ipa_dict` | en | open-dict-data/ipa-dict (en_US) | 1,000 | 1 - PER | 91.73% | **91.90%** |
| `en_cmudict_oov` | en | CMUdict OOV 分割 | 2,000 | 1 - PER | 89.35% | **90.56%** |
| `en_wiki_homograph` | en | Google Wikipedia Homograph | 500 | 2 択正解率 | 89.40% | 88.80% |
| `en_sig21` | en | [SIGMORPHON 2021](https://github.com/sigmorphon/2021-task1) (eng_us) | 1,806 | 1 - PER | 84.90% | 84.87% |
| `zh_ipa_dict` | zh | open-dict-data/ipa-dict (zh_hans) | 1,000 | 1 - PER | 65.90% | **70.59%** |
| `ja_tts_g2p_bench` | ja | 同形異音語 2 択 | 160 | 2 択正解率 | 66.25% | 64.38% |
| Override (`check`) | 6 言語 | 合成読み指定テスト | 1,189 spans | スパン完全一致率 | 99.58% | **99.58%** |

## 実運用チェック（`eval_practical_v020.py`）

| 項目 | v0.1.0 | v0.2.0 |
| :--- | :---: | :---: |
| 英語 不正 ARPAbet 率（CMUdict OOV 2,000 語） | 4.75% (95/2000) | **0.00%** (0/2000) |
| 英語 文脈同綴異音語（IPA / ARPAbet 36 問） | 69.4% / 52.8% | **97.2% / 91.7%** |
| 英語 頭字語・IT 固有名詞（15 語） | 20.0% (3/15) | **100.0%** (15/15) |
| 中国語 数字・通貨・時刻・句読点（16 問） | 6.3% | **100.0%** (16/16) |
| 日本語 `kana_accent` 構造（10 文） | 80.0% | **100.0%** (10/10) |
| ポルトガル語 置換文字 `\ufffd`（1,000 語） | 1/1000 | **0/1000** |
| 長文自動分割 & Override 境界保護（3 言語） | 切り捨て | **3/3 PASS** |

## リーク防止と採点ルール

全ベンチマーク入力（NFKC 正規化・小文字化）を除外リストに登録し、学習データ構築時に除外しています。新規 4 言語も `train` / `dev` (1,000) / `test` (1,000) を重複 0 で分割しました。候補選定は `dev` 分割だけで行い、`test` と `check` は最終評価に固定しています。

誤り率（CER / PER / ER）は、全行の Levenshtein 距離の総和を参照単位数の総和で割って算出します。日本語はひらがなに統一して句読点と空白を除き、「を／お」「ぢ／じ」「づ／ず」と長母音表記の揺れを吸収した上で長短・促音・有声無声を区別します。

## 推論速度の計測条件

Windows / ONNX Runtime（`CPUExecutionProvider`, `intra_op_num_threads=1`, `inter_op_num_threads=1`, batch 1, warmup 12 / repeat 80）。

| 条件 | p50 | p95 | p99 |
| :--- | :---: | :---: | :---: |
| 20 文字固定 (`fixed20x40`) | 7.43 ms | 9.32 ms | 11.82 ms |
| 20 文字自然文 (`natural20`) | 9.22 ms | 12.14 ms | 13.98 ms |
| 50 文字自然文 (`natural50`) | 14.20 ms | 17.12 ms | 19.25 ms |
