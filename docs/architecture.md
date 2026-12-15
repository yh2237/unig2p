# UniG2P-NAR アーキテクチャ設計

UniG2P v0.1.0 は G2P（Grapheme-to-Phoneme）の性質に合わせてスクラッチ設計した、非自己回帰（Non-Autoregressive）・トークン単位 Sparse MoE・6x アップサンプル CTC モデル（`UniG2P-NAR`）です。

従来の自己回帰（AR）デコーダの `Loop` 計算と、言語・文字種ごとのハードコード分岐を撤廃し、単一パス・単一 INT8 ONNX ファイル（51.07 MB）・外部辞書ゼロで 6 言語・異言語混在・インライン読み指定（override）を CPU 1-thread で 15 ms 未満で処理します。

---

## 全体構成

```mermaid
flowchart TD
    IN["入力テキスト + target lang / fmt + inline override"] --> ENC_IN["UTF-8 4-byte Char Encoding [1, L, 4]"]
    ENC_IN --> EMB["ByteCharEmbedding<br/>byte_emb(288->192) x 4 -> Linear(768->384)<br/>+ lang/fmt Broadcast + Sinusoidal PE<br/>+ Multi-scale DWConv(k=3, k=5)"]
    EMB --> L0["Encoder Layer 0, 2, 4, 6 (Dense)<br/>Bidirectional Self-Attn (6 heads) + DWConv(k=5) + Dense FFN (d=768)"]
    L0 --> L1["Encoder Layer 1, 3, 5, 7 (Token-Level Top-1 Sparse MoE)<br/>Bidirectional Self-Attn (6 heads) + DWConv(k=5)<br/>+ Shared FFN (d=256) + Top-1 Routed Expert (16 experts, d=768)"]
    L1 --> DROP["ヘッダ 3 スロット除去 (BOS, lang, fmt)<br/>[1, L-3, 384]"]
    DROP --> UP["6x Linear Upsampling<br/>Linear(384 -> 6 x 256) -> Reshape [1, 6*(L-3), 256]"]
    UP --> REF["2-Layer Conv/FFN Refiner (d=256)<br/>DWConv(k=5) + FFN (d=512) x 2 (Attention なし O(T))"]
    REF --> HEAD["CTC Output Head<br/>Linear(256 -> 512) -> Argmax"]
    HEAD --> DEC["CTC Greedy Collapse (blank=0)<br/>-> UTF-8 / 音素デコード"]
```

---

## 主要ハイパーパラメータ（v0.1.0 本番構成）

実装: [`nar_model.py`](../train/unig2p_train/nar_model.py) / [`train_nar.py`](../train/unig2p_train/train_nar.py)

| 項目 | 値 | 役割・設計意図 |
| :--- | :---: | :--- |
| 総パラメータ数 | 48,839,808 (48.8M) | INT8 量子化後 51.07 MB（単一 ONNX・外部テンソル 0） |
| 入力表現 | `[B, L, 4]` (`enc_vocab=288`) | UTF-8 最大 4 バイト/文字。トークナイザ不要・全 Unicode 損失なし |
| 最大入力長 (`max_len`) | 192 文字スロット | 制御トークン（`<bos>`, `<lang>`, `<fmt>`, `<eos>`, `<ovr_*>`）含む |
| 出力語彙 (`dec_vocab`) | 512 (`blank=0`) | 音素・かな・ASCII・記号（4..255）＋ UTF-8 バイトフォールバック（256..511） |
| Encoder 層数 / 次元 | 8 層 / `d_model=384` / `n_heads=6` | 全層に Bidirectional Self-Attention + `DepthwiseConv1d(k=5)` を配置 |
| Sparse MoE 配置 | 奇数層 4 層（Layer 1, 3, 5, 7） | `4 層 × 16 エキスパート = 64 エキスパート` |
| Expert / Shared 次元 | `d_expert=768` / `d_shared=256` | DeepSeek 型の常時活性 Shared FFN + Top-1 選択 Expert FFN |
| アップサンプル倍率 (`upsample`) | 6x | 1 漢字あたり 4〜6 文字の `zh/pinyin` や長い音素列を 1 パス CTC で収容 |
| Refiner | 2 層 / `d_refiner=256` | 6x 系列上で `DWConv(k=5) + FFN` のみ実行（Attention なし `O(T)`） |
| ONNX `Loop` ノード数 | 0 | 逐次デコードを完全に排除し CPU 1-thread で 2.2〜2.3x 高速化 |

---

## 設計上の 5 つの工夫

### 1. トークナイザレス UTF-8 4 バイト文字埋め込み ＋ 言語/形式ブロードキャスト

入力テキストは NFC 正規化後、1 文字を UTF-8 の 4 バイトスロット（`byte + 32`、余りは `0` パディング）へ変換します。未知語・絵文字・異言語文字でも語彙外（OOV）になりません。

先頭 3 スロットは `[<bos>, <lang>, <fmt>]` の制御ヘッダです。`ByteCharEmbedding` で `<lang>`（pos 1）と `<fmt>`（pos 2）の埋め込みを全トークン位置に加算（ブロードキャスト）することで、浅い層から各文字がどの言語・どの表記体系で出力すべきかを直接参照できます。そのあと、`DepthwiseConv1d(k=3)` と `DepthwiseConv1d(k=5)` のマルチスケール局所畳み込みを通して熟語・形態素・綴りパターンを抽出します。

### 2. トークン単位 Top-1 Sparse MoE（ONNX opset 17 でのスパース実行）

G2P は「漢字・英語綴り・ハングル・数字/助数詞・オーバーライドコピー」のように文字ごとに必要な知識が大きく異なります。従来の「文単位の言語分岐（`If` ノード）」では、1 文に日・英・中・韓が混ざるコードスイッチングを自然に扱えませんでした。

`UniG2P-NAR` は奇数層（4 層）にトークン単位 Top-1 Sparse MoE（各層 16 エキスパート、計 64 エキスパート）を配置し、各文字トークンが文脈に応じて最適なエキスパートを自律選択します。ONNX エクスポート時は `nonzero(top_idx == e)` → `index_select` → エキスパート `Linear` → `index_add` の標準演算子だけで表現しており、割り当てトークンが 0 個のエキスパートは `[0, D]` テンソルに対する行列積（0 FLOPs）となるため、総パラメータ 48.8M でありながら推論時の計算量はコンパクトなモデルと同等に抑えられます。学習時は Switch Transformer 型の補助負荷分散損失（`aux_weight=0.05`）を併用し、最終的な `aux_loss = 4.0091`（4 層完全均等の理論下限 `4.0000`）でエキスパート崩壊を防いでいます。

### 3. 6x アップサンプル CTC ＋ O(T) Conv/FFN Refiner

自己回帰（AR）デコーダは 50 文字の入力に対して 60〜100 ステップの逐次 `Loop` を回す必要があり、CPU 1-thread レイテンシの約 80% を占めていました。G2P は入力文字列と出力音素列の対応がほぼ単調（monotonic）であるため、非自己回帰の CTC と極めて相性が良いです。

Encoder 出力から先頭 3 つの制御スロットを除いた `[B, L-3, 384]` を `Linear(384 -> 6 * 256)` で 6 倍長 `[B, 6*(L-3), 256]` に展開し、2 層の軽量 `RefinerBlock`（`DWConv(k=5) + FFN`、Attention なし）で隣接フレーム間の音素結合や長音・促音・声調を整えてから CTC ヘッドへ渡します。6x 倍率により、1 文字から最大 6 記号（例: 漢字 1 文字 → `z h u a n g 1` + 空白）を展開でき、6 言語すべての出力フォーマットを単一の CTC ヘッドで統一的に生成できます。

### 4. インライン読み指定（Override）のネイティブ 1 パス統合

読み指定は入力文字列内に `<ovr_start>表記<ovr_sep>読み<ovr_end>` としてインライン埋め込みします（複数箇所の同時指定・最長一致・重複置換防止に対応）。外部の後処理や強制置換ルールを使わず、モデル自身が Attention + Sparse MoE + CTC の単一パスで `<ovr_sep>...<ovr_end>` の内容をそのまま出力へコピーしつつ、前後の文脈（助詞やアクセント接続など）も自然に整合させます。

学習時に全言語・全フォーマットの文脈内ランダム読み置換データ（`override_aug`・`en_ctx_ovr`・`zh_ctx_ovr`）を動的生成することで、未知の造語や任意音素列に対しても held-out テストで 99.58%（`ja`/`zh`/`ko`/`es` は 100.00%）の追従率を実現しています。

### 5. 単一ファイル INT8 ONNX 自己完結パッケージ

`export_nar_onnx` により、モデル本体を動的 INT8 量子化（`QUInt8`, per-channel）したうえで、ONNX の `metadata_props` に `unig2p.spec`（入出力ボキャブラリ・言語/形式 ID）と `unig2p.meta`（`arch: "nar_ctc"` 等）を直接埋め込みます。ランタイム（[`unig2p_ort.py`](../runtime/python/unig2p_ort.py)）は `unig2p.int8.onnx` の 1 ファイルを読み込むだけで自動的に NAR モードを判別し、外部設定ファイルや辞書なしで動作します。

---

## 学習パイプラインとクリーンデータ構成

学習設定は BF16 混合精度、Fused AdamW（`betas=(0.9, 0.98)`, `wd=0.01`）、EMA（`0.998`）、Cosine LR スケジュール、総計 215,000 steps（バッチ 64〜96）です。学習データ・教師モデルはすべて Apache-2.0 / MIT / Public Domain に限定し、全ベンチマーク入力を除外フィルタで厳密に分離しています。

- 6 言語基礎パック（`v4` / `v41` クリーンパック群）
- 日本語強化: Apache-2.0 公開の [Google Mecari](https://github.com/google/mecari)（`mecari_prons_pitch` / `mecari_readings_pitch`）による 300,000 行蒸留データ（`kana`, `kana_pron`, `kana_accent`、数字・日時・助数詞・外来語かな変換を含む）
- 英語強化: 現代ニュース＋Gutenberg 同形異音語（55K 文）＋英語単単語ブースト（385K 語）＋文脈内オーバーライド合成（108K 文）
- 中国語強化: Apache-2.0 `g2pW ∩ pypinyin` 合意データ（107K 全文）＋文脈内オーバーライド合成
- ポルトガル語強化: MIT ライセンス ブラジルポルトガル語データ（84K 語）
- クロスリンガル: 日・英・中・韓混在データ（67K 行）

---

## 速度比較（AR ベースライン vs UniG2P-NAR）

CPU 1-thread・batch 1・ONNX Runtime での実測比較です。パラメータ数を増やしつつも、AR ループの撤廃により 50 文字自然文で 2.0〜2.3 倍の高速化を達成しています。

| 計測条件 | 旧 AR + Experts ベースライン (33.7 MB) | v0.1.0 UniG2P-NAR (51.07 MB) | 高速化 |
| :--- | :---: | :---: | :---: |
| 日本語 20 文字自然文 (`JA20`) | 15.16 ms | 7.97 ms | 1.90x |
| 日本語 50 文字自然文 (`JA50`) | 27.94 ms | 13.63 ms | 2.05x |
| 英語 20 文字自然文 (`EN20`) | 16.97 ms | 8.69 ms | 1.95x |
| 英語 50 文字自然文 (`EN50`) | 28.07 ms | 13.64 ms | 2.06x |
| 中国語 49 文字 `pinyin` (`ZH49`) | 13.67 ms | 12.30 ms | 1.11x |
