# UniG2P-NAR アーキテクチャ

UniG2P はトークン単位 Top-1 Sparse MoE、2-Stage Self-Conditioned CTC（Layer 4 / Layer 6）、6x アップサンプル CTC + 3 層 Refiner を組み合わせた非自己回帰（NAR）G2P モデルです。自己回帰デコーダの `Loop` 計算を省き、単一の INT8 ONNX ファイル（92.43 MB）で 16 言語を推論します。

## 構成

```mermaid
flowchart TD
    IN["入力文字列 + lang / fmt + inline override"] --> ENC_IN["UTF-8 4-byte Encoding [B, L, 4]"]
    ENC_IN --> EMB["ByteCharEmbedding<br/>byte_emb(288->192)x4 -> Linear(768->384)<br/>+ lang/fmt Broadcast + Sinusoidal PE + DWConv(k=3,5)"]
    EMB --> L03["Encoder Layer 0..3<br/>Dense (0, 2) + Top-1 Sparse MoE (1, 3: 32 experts)"]
    L03 --> SC1["Stage-1 Self-Conditioned CTC (Layer 4)<br/>Inter-CTC Softmax -> Linear(512->384) 残差フィードバック"]
    SC1 --> L45["Encoder Layer 4..5<br/>Dense (4) + Top-1 Sparse MoE (5: 32 experts)"]
    L45 --> SC2["Stage-2 Self-Conditioned CTC (Layer 6)<br/>Inter-CTC Softmax -> Linear(512->384) 残差フィードバック"]
    SC2 --> L67["Encoder Layer 6..7<br/>Dense (6) + Top-1 Sparse MoE (7: 32 experts)"]
    L67 --> DROP["ヘッダ 3 スロット除去 [B, L-3, 384]"]
    DROP --> UP["6x Linear Upsampling -> [B, 6*(L-3), 256]"]
    UP --> REF["3-Layer Conv/FFN Refiner (d=256, パディングマスク対応)"]
    REF --> HEAD["CTC Head (256 -> 512) -> Argmax -> CTC Collapse"]
```

## パラメータ構成

実装: [`nar_model.py`](../train/unig2p_train/nar_model.py) / [`train_nar.py`](../train/unig2p_train/train_nar.py)

| 項目 | 値 |
| :--- | :--- |
| パラメータ数 / サイズ | 88,859,520 (88.9M) / INT8 ONNX 92.43 MB（外部テンソル 0、Loop 0） |
| 入力 | `[B, L, 4]` (`enc_vocab=288`, `max_len=192`, UTF-8 最大 4 バイト/文字) |
| 出力語彙 | `dec_vocab=512` (`blank=0`, 音素・かな・記号 4..255, UTF-8 バイト 256..511) |
| Encoder | 8 層、`d_model=384`、`n_heads=6`、全層に `DWConv1d(k=5)` |
| Sparse MoE | 奇数層 4 層 × 32 エキスパート = 128 エキスパート（`d_expert=768`, `d_shared=256`） |
| Self-Conditioned CTC | Layer 4 および Layer 6 出力の中間 CTC 確率分布を `cond_proj`（ゼロ初期化）で残差加算 |
| Upsample / Refiner | 6x 線形展開 + 3 層 `DWConv1d(k=5) + FFN`（`d_refiner=256`、パディングマスク対応） |

## 設計の要点

### UTF-8 4 バイト入力と条件ブロードキャスト
1 文字を UTF-8 4 バイト（`byte + 32`）で埋め込むため語彙外が起きません。先頭ヘッダ `[<bos>, <lang>, <fmt>]` のうち `<lang>` と `<fmt>` の埋め込みを全トークンへ加算し、浅い層から出力形式を参照します。

### 128 Sparse MoE と Sparse Upcycling
漢字・英語綴り・ハングル・数字・読み指定コピーを文字単位で 32 エキスパート/層へ振り分けます。ONNX では `nonzero` → `index_select` → `Linear` → `index_add` で表現し、割り当て 0 のエキスパートは計算を省きます。

### 2-Stage Self-Conditioned CTC と 3-Layer Refiner
CTC の条件付き独立の制約をさらに緩和するため、v0.4.0 では Layer 4 に加えて Layer 6 にも中間 CTC 残差フィードバックを追加し、Refiner を 2 層から 3 層へ拡張しました（新規残差投影をゼロ初期化することで既存チェックポイントから滑らかにアップサイクル）。

### インライン Override と純粋 0-Dict ランタイム
`<ovr_start>表記<ovr_sep>読み<ovr_end>` を入力へ埋め込み、単一パスで読みをコピーしつつ前後の文脈を保ちます。[`unig2p_ort.py`](../runtime/python/unig2p_ort.py) は言語別のルール辞書やテキスト正規化（TN）を一切持たず、行単位分割・絵文字/全角サニタイズ・192 スロット超の長文自動分割・辞書ファイル読み込み（`load_overrides`）・ストリーミング推論（`predict_stream`）のみを提供する構成です。数値・単位・時刻・敬称などの展開知識は学習時の蒸留データを通じてモデル本体へ直接組み込んでいます。

## 学習データ（v0.4.0）

データと教師モデルは Apache-2.0 / MIT / Public Domain に限定し、全評価ベンチマーク入力（132,492 件）を厳密に除外しています。

- 基礎多言語パック（`v4` / `v41`）および v0.3.0 までの 16 言語データ一式
- v0.4.0 英語強化: NLTK CMUdict 由来 OOV・屈折・複合語・形態類推（Public Domain Moby Pronunciator 含む）、文脈同綴異音語（`arpabet`/`ipa` 形式間一致ペア含む）
- v0.4.0 日本語強化: Apache-2.0 Google Mecari WASM による新規 `kana_accent`/`kana_pron` 蒸留、検証済み文脈同形異音語・IT/単位表現（`kana`/`kana_pron`/`kana_accent` 形式間一致ペア含む）
- v0.4.0 中国語・広東語・韓国語強化: `zh/pinyin_pron` 声調変調（3+3・一・不）、`zh` 多音字・長文安定化、`yue/ipa` 複数語フレーズ、`ko/hangul_pron` 規則ベース発音データ

## 推論速度（CPU 1-thread, batch 1）

ONNX Runtime（`CPUExecutionProvider`、`intra_op_num_threads=1`）での実測中央値です。

| 条件 | v0.2.0 (51.08 MB) | v0.3.0 (91.09 MB) | v0.4.0 (92.43 MB) |
| :--- | :---: | :---: | :---: |
| 20 文字固定 (`fixed20x40`) | 7.43 ms | 11.13 ms | 11.18 ms |
| 20 文字自然文 (`natural20`) | 9.22 ms | 10.68 ms | 11.70 ms |
| 50 文字自然文 (`natural50`) | 14.20 ms | 18.41 ms | 19.15 ms |
