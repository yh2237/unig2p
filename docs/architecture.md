# UniG2P-NAR アーキテクチャ

UniG2P はトークン単位 Top-1 Sparse MoE と 6x アップサンプル CTC を組み合わせた非自己回帰（NAR）G2P モデルです。自己回帰デコーダの `Loop` 計算を省き、単一の INT8 ONNX ファイル（51.08 MB）で 10 言語を推論します。

## 構成

```mermaid
flowchart TD
    IN["入力文字列 + lang / fmt + inline override"] --> ENC_IN["UTF-8 4-byte Encoding [1, L, 4]"]
    ENC_IN --> EMB["ByteCharEmbedding<br/>byte_emb(288->192)x4 -> Linear(768->384)<br/>+ lang/fmt Broadcast + Sinusoidal PE + DWConv(k=3,5)"]
    EMB --> L0["Encoder Layer 0, 2, 4, 6 (Dense)<br/>Bidirectional Self-Attn (6h) + DWConv(k=5) + FFN (d=768)"]
    L0 --> L1["Encoder Layer 1, 3, 5, 7 (Token-Level Top-1 Sparse MoE)<br/>Bidirectional Self-Attn (6h) + DWConv(k=5)<br/>+ Shared FFN (d=256) + Top-1 Expert (16 experts, d=768)"]
    L1 --> DROP["ヘッダ 3 スロット除去 [1, L-3, 384]"]
    DROP --> UP["6x Linear Upsampling -> [1, 6*(L-3), 256]"]
    UP --> REF["2-Layer Conv/FFN Refiner (d=256, Attention なし)"]
    REF --> HEAD["CTC Head (256 -> 512) -> Argmax -> CTC Collapse"]
```

## パラメータ構成

実装: [`nar_model.py`](../train/unig2p_train/nar_model.py) / [`train_nar.py`](../train/unig2p_train/train_nar.py)

| 項目 | 値 |
| :--- | :--- |
| パラメータ数 / サイズ | 48,839,808 (48.8M) / INT8 ONNX 51.08 MB（外部テンソル 0、Loop 0） |
| 入力 | `[B, L, 4]` (`enc_vocab=288`, `max_len=192`, UTF-8 最大 4 バイト/文字) |
| 出力語彙 | `dec_vocab=512` (`blank=0`, 音素・かな・記号 4..255, UTF-8 バイト 256..511) |
| Encoder | 8 層、`d_model=384`、`n_heads=6`、全層に `DWConv1d(k=5)` |
| Sparse MoE | 奇数層 4 層 × 16 エキスパート = 64 エキスパート（`d_expert=768`, `d_shared=256`） |
| Upsample / Refiner | 6x 線形展開 + 2 層 `DWConv1d(k=5) + FFN`（`d_refiner=256`） |

## 設計の要点

### UTF-8 4 バイト入力と条件ブロードキャスト
1 文字を UTF-8 4 バイト（`byte + 32`）で埋め込むため語彙外が起きません。先頭ヘッダ `[<bos>, <lang>, <fmt>]` のうち `<lang>` と `<fmt>` の埋め込みを全トークンへ加算し、浅い層から出力形式を参照します。

### トークン単位 Top-1 Sparse MoE
漢字・英語綴り・ハングル・数字・読み指定コピーを文字単位で振り分けます。ONNX では `nonzero` → `index_select` → `Linear` → `index_add` で表現し、割り当て 0 のエキスパートは計算を省きます。学習時は補助負荷分散損失（`aux_weight=0.05`）でエキスパート間の偏りを抑えています。

### 6x-CTC と Refiner
G2P の入出力はほぼ単調対応のため、ヘッダ除去後の列を 6 倍展開して 2 層 Conv/FFN で音素境界を整え、CTC で一括出力します。1 漢字あたり最大 6 記号（例: `zhuang1`）まで 1 パスで収まります。

### インライン Override とランタイム前処理
`<ovr_start>表記<ovr_sep>読み<ovr_end>` を入力へ埋め込み、単一パスで読みをコピーしつつ前後の文脈を保ちます。また [`unig2p_ort.py`](../runtime/python/unig2p_ort.py) と [`unig2p_norm.py`](../runtime/python/unig2p_norm.py) で、192 スロット超の長文を句読点・空白境界で自動分割（Override スパンは保護）し、数字・通貨・時刻・郵便番号を正規化します。

## 学習データ（v0.2.0）

データと教師モデルは Apache-2.0 / MIT / Public Domain に限定し、全評価ベンチマークの入力を除外しています。

- 基礎多言語パック（`v4` / `v41`）
- 日本語: [Google Mecari](https://github.com/google/mecari)（Apache-2.0）による 480K 行蒸留データ（`kana`, `kana_pron`, `kana_accent`、同形異音語・数字・記号含む）
- 英語: 現代ニュース + Gutenberg 同形異音語（55K）、語彙・形態素ブースト（319K）、頭字語・固有名詞・同綴異音語パック（81K）
- 中国語: `g2pW ∩ pypinyin`（107K）、声調・IPA ブースト（173K）、数字・句読点・英字混在パック（56K）
- 韓国語・ポルトガル語・スペイン語: `ipa-dict`（MIT）、`ko_ugt` / `ko_synth`（156K）、ブラジルポルトガル語（84K）、スペイン語強勢フレーズ（40K）
- 新規 4 言語（`fr`, `de`, `nl`, `vi`）: `open-dict-data/ipa-dict`（MIT）から単語・合成文・Override 計 541K 行
- クロスリンガル: 日英中韓混在データ（67K 行）

## 推論速度（CPU 1-thread, batch 1）

ONNX Runtime（`CPUExecutionProvider`、`intra_op_num_threads=1`）での実測中央値です。

| 条件 | 旧 AR ベースライン (33.7 MB) | v0.2.0 UniG2P-NAR (51.08 MB) |
| :--- | :---: | :---: |
| 20 文字固定 (`fixed20x40`) | — | 7.43 ms |
| 20 文字自然文 (`natural20`) | 15.16 ms | 9.22 ms |
| 50 文字自然文 (`natural50`) | 27.94 ms | 14.20 ms |
