# UniG2P-NAR アーキテクチャ

UniG2P はトークン単位 Top-1 Sparse MoE、Layer-4 Self-Conditioned CTC、6x アップサンプル CTC を組み合わせた非自己回帰（NAR）G2P モデルです。自己回帰デコーダの `Loop` 計算を省き、単一の INT8 ONNX ファイル（91.09 MB）で 16 言語を推論します。

## 構成

```mermaid
flowchart TD
    IN["入力文字列 + lang / fmt + inline override"] --> ENC_IN["UTF-8 4-byte Encoding [1, L, 4]"]
    ENC_IN --> EMB["ByteCharEmbedding<br/>byte_emb(288->192)x4 -> Linear(768->384)<br/>+ lang/fmt Broadcast + Sinusoidal PE + DWConv(k=3,5)"]
    EMB --> L03["Encoder Layer 0..3<br/>Dense (0, 2) + Top-1 Sparse MoE (1, 3: 32 experts)"]
    L03 --> SC["Layer-4 Self-Conditioned CTC<br/>Inter-CTC Softmax -> Linear(512->384) 残差フィードバック"]
    SC --> L47["Encoder Layer 4..7<br/>Dense (4, 6) + Top-1 Sparse MoE (5, 7: 32 experts)"]
    L47 --> DROP["ヘッダ 3 スロット除去 [1, L-3, 384]"]
    DROP --> UP["6x Linear Upsampling -> [1, 6*(L-3), 256]"]
    UP --> REF["2-Layer Conv/FFN Refiner (d=256, Attention なし)"]
    REF --> HEAD["CTC Head (256 -> 512) -> Argmax -> CTC Collapse"]
```

## パラメータ構成

実装: [`nar_model.py`](../train/unig2p_train/nar_model.py) / [`train_nar.py`](../train/unig2p_train/train_nar.py)

| 項目 | 値 |
| :--- | :--- |
| パラメータ数 / サイズ | 87,561,984 (87.6M) / INT8 ONNX 91.09 MB（外部テンソル 0、Loop 0） |
| 入力 | `[B, L, 4]` (`enc_vocab=288`, `max_len=192`, UTF-8 最大 4 バイト/文字) |
| 出力語彙 | `dec_vocab=512` (`blank=0`, 音素・かな・記号 4..255, UTF-8 バイト 256..511) |
| Encoder | 8 層、`d_model=384`、`n_heads=6`、全層に `DWConv1d(k=5)` |
| Sparse MoE | 奇数層 4 層 × 32 エキスパート = 128 エキスパート（`d_expert=768`, `d_shared=256`） |
| Self-Conditioned CTC | Layer 4 出力の中間 CTC 確率分布を `cond_proj`（ゼロ初期化）で後半層へ残差加算 |
| Upsample / Refiner | 6x 線形展開 + 2 層 `DWConv1d(k=5) + FFN`（`d_refiner=256`） |

## 設計の要点

### UTF-8 4 バイト入力と条件ブロードキャスト
1 文字を UTF-8 4 バイト（`byte + 32`）で埋め込むため語彙外が起きません。先頭ヘッダ `[<bos>, <lang>, <fmt>]` のうち `<lang>` と `<fmt>` の埋め込みを全トークンへ加算し、浅い層から出力形式を参照します。

### 128 Sparse MoE と Sparse Upcycling
漢字・英語綴り・ハングル・数字・読み指定コピーを文字単位で 32 エキスパート/層へ振り分けます。ONNX では `nonzero` → `index_select` → `Linear` → `index_add` で表現し、割り当て 0 のエキスパートは計算を省きます。v0.3.0 は v0.2.0（64 エキスパート）の重みを複製・スケーリングして初期化する Sparse Upcycling により、既存 10 言語の精度を保ったまま 16 言語へ拡張しました。

### Layer-4 Self-Conditioned CTC と 6x Refiner
CTC の条件付き独立の制約を緩めるため、Encoder 第 4 層で一度中間音素確率を予測し、その確率分布を後半 4 層へ残差フィードバックします。その後、ヘッダ除去後の列を 6 倍展開して 2 層 Conv/FFN で音素境界を整え、CTC で一括出力します。

### インライン Override とランタイム前処理
`<ovr_start>表記<ovr_sep>読み<ovr_end>` を入力へ埋め込み、単一パスで読みをコピーしつつ前後の文脈を保ちます。また [`unig2p_ort.py`](../runtime/python/unig2p_ort.py) と [`unig2p_norm.py`](../runtime/python/unig2p_norm.py) で、192 スロット超の長文自動分割（Override スパン保護）、数字・通貨・単位・URL・メールの軽量正規化、辞書不要の ARPAbet 修復を行います。

## 学習データ（v0.3.0）

データと教師モデルは Apache-2.0 / MIT / Public Domain に限定し、全評価ベンチマークの入力を除外しています。

- 基礎多言語パック（`v4` / `v41`）
- 日本語: [Google Mecari](https://github.com/google/mecari)（Apache-2.0）による 480K 行蒸留データ（`kana`, `kana_pron`, `kana_accent`、同形異音語・数字・記号含む）
- 英語: 現代ニュース + Gutenberg 同形異音語（55K）、語彙・形態素ブースト（319K）、頭字語・固有名詞・同綴異音語パック（81K）
- 中国語: `g2pW ∩ pypinyin`（107K）、声調・IPA ブースト（173K）、数字・句読点・英字混在パック（56K）
- 韓国語・ポルトガル語・スペイン語: `ipa-dict`（MIT）、`ko_ugt` / `ko_synth`（156K）、ブラジルポルトガル語（84K）、スペイン語強勢フレーズ（40K）
- 欧州・東南アジア 4 言語（`fr`, `de`, `nl`, `vi`）: `open-dict-data/ipa-dict`（MIT）541K 行
- v0.3.0 追加 6 言語（`fi`, `ro`, `sv`, `sw`, `yue`, `is`）: `open-dict-data/ipa-dict`（MIT）から単語・合成文・Override 計 436K 行
- クロスリンガル: 日英中韓混在データ（67K 行）

## 推論速度（CPU 1-thread, batch 1）

ONNX Runtime（`CPUExecutionProvider`、`intra_op_num_threads=1`）での実測中央値です。

| 条件 | v0.2.0 (51.08 MB / 64E) | v0.3.0 (91.09 MB / 128E + Self-Cond) |
| :--- | :---: | :---: |
| 20 文字固定 (`fixed20x40`) | 7.43 ms | 11.13 ms |
| 20 文字自然文 (`natural20`) | 9.22 ms | 10.68 ms |
| 50 文字自然文 (`natural50`) | 14.20 ms | 18.41 ms |
