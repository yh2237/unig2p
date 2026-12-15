# UniG2P v0.1.0 評価ベンチマークの仕様と出典

UniG2P v0.1.0（UniG2P-NAR）の評価では学習データと重複しない公開コーパスおよび辞書データを使用しています。入力テキスト、参照読み、語境界は各配布元のものを用い、各スイートのスコアは単一ファイル `out/unig2p-v0.1.0/unig2p.int8.onnx` のバッチ 1 推論で測定しました。

## 評価スイート一覧

| 識別子 | 対象言語 | 出典 | テスト件数 | 指標 | v0.1.0 (NAR) |
| :--- | :---: | :--- | ---: | :--- | :---: |
| `es_ipa_dict` | es | open-dict-data/ipa-dict | 1,000 | 1 - PER | 100.00% |
| `pt_ipa_dict` | pt | open-dict-data/ipa-dict (pt_BR) | 1,000 | 1 - PER | 99.45% |
| `ja_ita` | ja | [ITA コーパス](https://github.com/mmorise/ita-corpus) (emotion / recitation) | 420 | 発音かな 1 - CER | 98.77% |
| `ja_jsut` | ja | [JSUT BASIC5000 人手ラベル](https://github.com/sarulab-speech/jsut-label) | 2,831 | 発音かな 1 - CER | 97.98% |
| `ja_rohan` | ja | [ROHAN4600](https://github.com/mmorise/rohan4600) | 4,146 | 発音かな 1 - CER | 97.82% |
| `zh_cpp_polyphone` | zh | [CPP (g2pM)](https://github.com/kakaobrain/g2pm) | 1,000 | 指定位置の正解率 | 95.70% |
| `ko_ipa_dict` | ko | open-dict-data/ipa-dict | 1,000 | 1 - PER | 95.20% |
| `ja_jvs_nonpara` | ja | JVS nonpara30 | 1,000 | 発音かな 1 - CER | 95.02% |
| `ja_jkyb_parakeet` | ja | JKYB / Parakeet 同形異音語 | 2,000 | 対象語一致率 | 93.85% |
| `zh_aishell3` | zh | [AISHELL-3](https://www.openslr.org/93/) | 23,941 | 声調付き音節 1 - ER | 93.03% |
| `ja_ipa_dict` | ja | open-dict-data/ipa-dict | 1,000 | 1 - PER | 92.41% |
| `en_ipa_dict` | en | open-dict-data/ipa-dict (en_US) | 1,000 | 1 - PER | 91.73% |
| `ko_ugtphon` | ko | [UGTPHON](https://github.com/naver-ai/UGTPHON) | 272 | 空白除去 IPA 1 - CER | 91.65% |
| `en_cmudict_oov` | en | CMUdict OOV 分割 | 2,000 | 1 - PER | 89.35% |
| `en_wiki_homograph` | en | Google Wikipedia Homograph (全 1,602 問) | 1,602 | 2 択正解率 | 87.14% |
| `en_sig21` | en | [SIGMORPHON 2021 Task 1](https://github.com/sigmorphon/2021-task1) (eng_us) | 1,806 | 1 - PER | 84.90% |
| Override ストレステスト (`check`) | 6 言語 | 合成読み指定ベンチマーク | 1,189 spans | スパン完全一致率 | 99.58% |

## リーク防止と採点ルール

- 学習データの構築時に、すべての評価入力に対して NFKC 正規化、小文字化、空白と句読点の除去を行い、除外リストと照合しています。日本語の追加データ（Google Mecari Apache-2.0 蒸留データ含む）も同一の除外リストで厳密に除外しています。
- 候補モデルの選定には開発分割（`dev`）だけを用い、テスト分割（`test` / `check`）は最終評価だけに固定しています。
- 誤り率（CER / PER / ER）は、各行の Levenshtein 距離の総和を参照単位数の総和で割って算出します。推論に失敗した行は除外せず誤りに含めます。
- 日本語はひらがな表記にそろえて句読点と空白を除き、主指標では「を／お」「ぢ／じ」「づ／ず」および長母音表記の揺れを吸収した上で長短・促音・有声無声を区別します。
- 中国語の多音字評価（`zh_cpp_polyphone`）では、入力に正解位置の印を与えずに推論し、指定漢字の位置の音節と声調が一致した場合だけ正解とします。

## 推論速度の計測条件

Windows 環境で ONNX Runtime（`CPUExecutionProvider`、`intra_op_num_threads=1`、`inter_op_num_threads=1`、batch 1、warmup 12 / repeat 80）を用いて計測しています。

| 条件 | p50 中央値 | p95 |
| :--- | :---: | :---: |
| 日本語 20 文字自然文 (`JA20`) | 7.97 ms | 10.34 ms |
| 日本語 50 文字自然文 (`JA50`) | 13.63 ms | 16.95 ms |
| 英語 20 文字自然文 (`EN20`) | 8.69 ms | — |
| 英語 50 文字自然文 (`EN50`) | 13.64 ms | — |
| 中国語 24 文字 `pinyin` (`ZH24`) | 9.25 ms | — |
| 中国語 49 文字 `pinyin` (`ZH49`) | 12.30 ms | — |
