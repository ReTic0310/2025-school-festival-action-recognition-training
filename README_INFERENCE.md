# VideoMAE v2 推論ガイド

このガイドでは、学習済みモデルを使用した推論の詳細を説明します。

## 📋 推論モード

VideoMAE v2 システムは 3 つの推論モードをサポートしています：

1. **単一動画推論**: 1 つの動画ファイルを分類
2. **バッチ推論**: ディレクトリ内の複数動画を一括処理
3. **リアルタイム推論**: Web カメラからのリアルタイム分類

## 🎯 ステップ 1: 単一動画推論

### 基本的な使用方法

```bash
# 単一動画の推論
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video data/input_videos/test.mp4
```

### オプション

```bash
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video data/input_videos/test.mp4 \
  --output results/predictions.txt \
  --top_k 3 \
  --threshold 0.5 \
  --device cuda
```

**パラメータ説明**:

- `--model`: 学習済みモデルのパス（必須）
- `--video`: 推論する動画ファイルのパス（必須）
- `--output`: 結果を保存するファイルパス（オプション）
- `--top_k`: 表示する上位 K 個の予測（デフォルト: 1）
- `--threshold`: 信頼度の閾値（デフォルト: 0.0）
- `--device`: 使用デバイス（cuda/cpu、デフォルト: cuda）

### 出力例

```
動画: data/input_videos/test.mp4
予測: advance (98.5%)

確率分布:
  1. advance: 98.5%
  2. hold: 1.2%
  3. release: 0.2%
  4. reverse: 0.1%

メタデータ:
  - 動画長さ: 3.2秒
  - フレーム数: 96
  - 解像度: 1920x1080
  - 処理時間: 0.03秒
  - タイムスタンプ: 2025-10-21 10:30:45
```

### 結果ファイル（--output 指定時）

```txt
動画パス,予測クラス,信頼度,top1,top2,top3,top4,処理時間
data/input_videos/test.mp4,advance,0.985,0.985,0.012,0.002,0.001,0.03
```

## 📦 ステップ 2: バッチ推論

### 基本的な使用方法

```bash
# ディレクトリ内のすべての動画を推論
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video_dir data/input_videos \
  --output_dir results
```

### オプション

```bash
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video_dir data/input_videos \
  --output_dir results \
  --batch_size 16 \
  --num_workers 4 \
  --save_predictions \
  --save_visualizations
```

**パラメータ説明**:

- `--video_dir`: 動画が含まれるディレクトリ（必須）
- `--output_dir`: 結果を保存するディレクトリ（必須）
- `--batch_size`: バッチサイズ（デフォルト: 16）
- `--num_workers`: データローダーのワーカー数（デフォルト: 4）
- `--save_predictions`: 予測結果を CSV で保存
- `--save_visualizations`: 結果の可視化を保存

### 出力構造

```
results/
├── predictions.csv          # 全結果のサマリー
├── detailed_results.json    # 詳細な結果（JSON形式）
├── summary_report.txt       # 統計サマリー
└── visualizations/          # 可視化（--save_visualizations時）
    ├── test_001.png
    ├── test_002.png
    └── ...
```

### predictions.csv の形式

```csv
video_name,predicted_class,confidence,advance,hold,release,reverse,processing_time
test_001.mp4,advance,0.985,0.985,0.012,0.002,0.001,0.03
test_002.mp4,hold,0.923,0.045,0.923,0.021,0.011,0.03
test_003.mp4,release,0.967,0.015,0.013,0.967,0.005,0.03
```

### バッチ推論の統計サマリー

```
バッチ推論サマリー:
- 総動画数: 100
- 成功: 98
- 失敗: 2
- 総処理時間: 3.2秒
- 平均処理時間: 0.032秒/動画

クラス分布:
- advance: 25 (25.5%)
- hold: 24 (24.5%)
- release: 26 (26.5%)
- reverse: 23 (23.5%)

平均信頼度:
- advance: 95.2%
- hold: 93.8%
- release: 96.1%
- reverse: 94.5%
```

## 🎥 ステップ 3: リアルタイム推論（Web カメラ）

### 基本的な使用方法

```bash
# Webカメラからのリアルタイム推論
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --realtime
```

### オプション

```bash
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --realtime \
  --camera_id 0 \
  --window_size 16 \
  --fps 30 \
  --display_size 1280 720
```

**パラメータ説明**:

- `--realtime`: リアルタイムモードを有効化（必須）
- `--camera_id`: カメラデバイス ID（デフォルト: 0）
- `--window_size`: 推論に使用するフレーム数（デフォルト: 16）
- `--fps`: フレームレート（デフォルト: 30）
- `--display_size`: 表示ウィンドウサイズ（デフォルト: 1280x720）

### 操作方法

リアルタイム推論中のキーボード操作：

- **`q`**: 終了
- **`s`**: スクリーンショット保存
- **`r`**: 録画開始/停止
- **`p`**: 一時停止/再開
- **`+`/`-`**: 信頼度閾値の調整

### 画面表示

```
┌─────────────────────────────────────┐
│                                     │
│         [カメラ映像]                │
│                                     │
│  予測: advance (98.5%)              │
│  FPS: 30.2                          │
│  処理時間: 28ms                     │
│                                     │
│  確率バー:                          │
│  advance:  ████████████ 98.5%       │
│  hold:     █ 1.2%                   │
│  release:  ▌ 0.2%                   │
│  reverse:  ▌ 0.1%                   │
│                                     │
│  [q]終了 [s]保存 [r]録画           │
└─────────────────────────────────────┘
```

### リアルタイム推論の最適化

**パフォーマンス向上のヒント**:

1. **フレームスキップ**:

   ```python
   --skip_frames 2  # 2フレームごとに推論
   ```

2. **解像度を下げる**:

   ```python
   --input_size 640 480  # カメラ入力解像度
   ```

3. **FP16 推論**:

   ```python
   --fp16  # 半精度推論を有効化
   ```

4. **バッチ推論**:
   ```python
   --batch_inference  # フレームをバッチで処理
   ```

## 📊 ステップ 4: 結果の解釈

### 信頼度スコアの理解

信頼度は 0.0-1.0（0%-100%）の範囲です：

- **95%以上**: 非常に高い信頼度、ほぼ確実
- **80-95%**: 高い信頼度、信頼できる
- **60-80%**: 中程度の信頼度、要確認
- **60%未満**: 低い信頼度、不確実

### 推奨される信頼度閾値

アプリケーションに応じて閾値を設定：

```python
# 高精度が必要な場合（偽陽性を避ける）
threshold = 0.95

# バランス型（デフォルト）
threshold = 0.80

# 高再現率が必要な場合（偽陰性を避ける）
threshold = 0.60
```

### 誤分類の分析

誤分類が多い場合、以下を確認：

1. **混同行列を確認**:

   ```bash
   uv run python scripts/evaluate_model.py \
     --model models/videomae_gesture/checkpoint-best \
     --test_csv data/training_dataset/test.csv \
     --output_dir results/evaluation
   ```

2. **特定のクラスペアで誤分類が多い**:

   - 類似したジェスチャーの可能性
   - より明確な区別を持つようデータ収集
   - より多くのサンプルで再学習

3. **全体的に精度が低い**:
   - モデルの再学習
   - より多様なデータ収集
   - データ拡張の強化

## 🔧 ステップ 5: 高度な推論設定

### スライディングウィンドウ推論

長い動画を複数のウィンドウで推論：

```bash
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video long_video.mp4 \
  --sliding_window \
  --window_size 16 \
  --stride 8 \
  --output results/sliding_predictions.csv
```

**出力**:

```csv
start_time,end_time,predicted_class,confidence
0.0,1.0,advance,0.985
0.5,1.5,advance,0.978
1.0,2.0,hold,0.923
1.5,2.5,hold,0.945
```

### アンサンブル推論

複数モデルで推論して多数決：

```bash
uv run python scripts/inference_videomae.py \
  --models models/model1 models/model2 models/model3 \
  --video test.mp4 \
  --ensemble_method voting \
  --output results/ensemble_predictions.txt
```

**アンサンブル方法**:

- `voting`: 多数決
- `average`: 確率の平均
- `weighted`: 重み付き平均

### Test Time Augmentation (TTA)

推論時にデータ拡張を適用して精度向上：

```bash
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video test.mp4 \
  --tta \
  --tta_transforms horizontal_flip center_crop \
  --tta_num_augments 5
```

## 📈 ステップ 6: パフォーマンス最適化

### GPU メモリ最適化

```python
# バッチサイズを調整
--batch_size 8  # 16から8に減らす

# FP16推論を有効化
--fp16

# Gradient Checkpointing（学習時のみ）
--gradient_checkpointing
```

### 推論速度の最適化

```python
# より多くのCPUワーカー
--num_workers 8

# 動的バッチング
--dynamic_batching

# モデル量子化
--quantize int8  # INT8量子化
```

### メモリ使用量の監視

```bash
# GPUメモリをリアルタイムで監視
watch -n 1 nvidia-smi

# 推論中の詳細なプロファイリング
uv run python -m torch.utils.bottleneck scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video test.mp4
```

## 🐛 トラブルシューティング

### 問題 1: 推論が遅い

**症状**: 1 動画の処理に 1 秒以上かかる

**解決策**:

```bash
# バッチサイズを増やす
--batch_size 32

# FP16推論を有効化
--fp16

# より少ないフレームを使用
--num_frames 8  # 16から8に減らす
```

### 問題 2: メモリ不足

**症状**: `CUDA out of memory`エラー

**解決策**:

```bash
# バッチサイズを減らす
--batch_size 4

# FP16推論を有効化
--fp16

# CPUで推論
--device cpu
```

### 問題 3: 信頼度が常に低い

**症状**: すべての予測で信頼度が 60%未満

**原因**:

- モデルが十分に学習されていない
- 入力動画が学習データと異なる
- 前処理が正しくない

**解決策**:

1. モデルを再学習
2. より多様なデータで学習
3. 入力動画の品質を確認
4. 前処理パイプラインを確認

### 問題 4: リアルタイム推論で FPS が低い

**症状**: FPS が 15 以下

**解決策**:

```bash
# フレームをスキップ
--skip_frames 2

# 解像度を下げる
--input_size 640 480

# FP16推論
--fp16

# より小さいモデル
--model models/videomae_small
```

### 問題 5: Web カメラが認識されない

**症状**: `Cannot open camera`エラー

**解決策**:

```bash
# 異なるカメラIDを試す
--camera_id 1  # または2, 3, ...

# 利用可能なカメラをリスト
uv run python -c "import cv2; print([i for i in range(10) if cv2.VideoCapture(i).isOpened()])"

# カメラの権限を確認
ls -l /dev/video*
```

## 📊 推論結果の可視化

### 混同行列の生成

```bash
uv run python scripts/evaluate_model.py \
  --model models/videomae_gesture/checkpoint-best \
  --test_csv data/training_dataset/test.csv \
  --output_dir results/evaluation \
  --plot_confusion_matrix
```

### 信頼度分布のプロット

```bash
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video_dir data/input_videos \
  --output_dir results \
  --plot_confidence_distribution
```

### 予測結果のビデオ化

```bash
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video test.mp4 \
  --output_video results/annotated_test.mp4 \
  --draw_predictions
```

## ✅ 推論完了チェックリスト

- [ ] モデルが正しくロードされる
- [ ] 推論が実行できる
- [ ] 信頼度が適切な範囲（80%以上）
- [ ] 処理速度が許容範囲（<50ms/動画）
- [ ] バッチ推論が動作する
- [ ] リアルタイム推論が動作する（必要な場合）
- [ ] 結果が適切に保存される
- [ ] 誤分類パターンが分析されている

## 🚀 次のステップ

推論が正常に動作したら：

1. **本番環境へのデプロイ**:

   - REST API の構築
   - Docker コンテナ化
   - クラウドデプロイ

2. **パフォーマンス最適化**:

   - TensorRT 変換
   - ONNX 変換
   - モデル蒸留

3. **継続的な改善**:
   - 新しいデータで再学習
   - ハードな例の追加
   - モデルのアンサンブル

---

**作成日**: 2025-10-21  
**更新日**: 2025-10-21  
**推奨 GPU**: NVIDIA RTX 6000 Ada (48GB) / RTX A5500 (24GB)
