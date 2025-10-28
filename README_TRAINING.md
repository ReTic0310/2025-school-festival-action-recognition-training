# VideoMAE v2 学習ガイド

このガイドでは、データ収集からモデル学習までの詳細な手順を説明します。

## 📋 学習ワークフロー

```
1. 動画撮影
   ↓
2. Label Studioでアノテーション
   ↓
3. データセット作成（process_labelstudio.py）
   ↓
4. データセット分割（split_dataset.py）
   ↓
5. モデル学習（train_videomae.py）
   ↓
6. TensorBoardで監視
   ↓
7. モデル評価（evaluate_model.py）
```

## 🎥 ステップ 1: 動画撮影

### 撮影ガイドライン

**推奨設定**:

- **解像度**: 1920×1080 (Full HD) 以上
- **フレームレート**: 30fps 以上
- **長さ**: 1 動画あたり 5-30 分
- **フォーマット**: MP4, MOV, AVI

**撮影のベストプラクティス**:

1. **照明**: 明るく均一な照明を使用
2. **背景**: シンプルで一貫した背景
3. **フレーミング**: ジェスチャー全体が常にフレーム内に収まるように
4. **速度**: ジェスチャーをゆっくり、はっきりと実行
5. **バリエーション**:
   - 異なる人物で撮影
   - 異なる角度から撮影
   - 異なる速度で実行
   - 異なる照明条件で撮影

**クラスごとのサンプル数**:

- 最小: 各クラス 50 サンプル
- 推奨: 各クラス 100-200 サンプル
- 理想: 各クラス 300 サンプル以上

**撮影例（4 クラスの場合）**:

```
- advance (前進): 150サンプル
- hold (保持): 150サンプル
- release (解放): 150サンプル
- reverse (後退): 150サンプル
合計: 600サンプル
```

### 撮影時の注意事項

❌ **避けるべきこと**:

- 手ブレが激しい動画
- 被写体が頻繁にフレームアウト
- 照明が暗すぎる、または明るすぎる
- 背景がごちゃごちゃしている
- ジェスチャーが速すぎて判別困難

✅ **推奨すること**:

- 三脚を使用して安定した撮影
- ジェスチャー間に 1-2 秒の間隔を空ける
- 各ジェスチャーを 2-5 秒程度実行
- クラス間のバランスを保つ
- 多様なバリエーションを収録

## 🏷️ ステップ 2: Label Studio でアノテーション

### Label Studio のセットアップ

```bash
# Label Studioのインストール（初回のみ）
uv add label-studio

# Label Studioを起動
uv run label-studio start

# ブラウザで http://localhost:8080 を開く
```

### プロジェクト作成

1. **新規プロジェクト作成**:

   - プロジェクト名: "VideoMAE Gesture Recognition"
   - データ型: "Video"

2. **ラベリング設定**:

   ```xml
   <View>
     <Video name="video" value="$video"/>
     <VideoRectangle name="box" toName="video"/>
     <Labels name="label" toName="video">
       <Label value="advance" background="red"/>
       <Label value="hold" background="blue"/>
       <Label value="release" background="green"/>
       <Label value="reverse" background="yellow"/>
     </Labels>
   </View>
   ```

3. **動画のインポート**:
   - "Import" をクリック
   - 撮影した動画ファイルを選択
   - "Upload" で動画をアップロード

### アノテーション方法

1. **動画を再生**して、ジェスチャーの開始と終了を確認
2. **タイムラインでジェスチャーの開始点**をクリック
3. **終了点**をクリックして範囲を選択
4. **ラベルを選択**（advance, hold, release, reverse）
5. **次のジェスチャー**に移動して繰り返し
6. すべてのジェスチャーをラベリングしたら**Submit**

**アノテーションのコツ**:

- ジェスチャーの開始は「動きが始まる瞬間」
- 終了は「動きが完全に停止した瞬間」
- 曖昧な部分は含めない（品質重視）
- 同じ基準で一貫してラベリング

### データのエクスポート

1. プロジェクトページで**Export**をクリック
2. フォーマットで**CSV**を選択
3. ファイルをダウンロード: `annotations.csv`
4. `data/training_videos/`に保存

## 📊 ステップ 3: データセット作成

### Label Studio データの変換

```bash
# Label Studio CSVを動画クリップに変換
uv run python scripts/process_labelstudio.py \
  --video data/training_videos/recording.mp4 \
  --csv data/training_videos/annotations.csv \
  --output data/training_dataset
```

**オプション**:

- `--video`: 元動画ファイルのパス
- `--csv`: Label Studio のエクスポートファイル
- `--output`: 出力先ディレクトリ
- `--fps`: フレームレート（デフォルト: 30）

**出力**:

```
data/training_dataset/
├── clips/
│   ├── clip_0000.mp4
│   ├── clip_0001.mp4
│   └── ...
├── train.csv (全サンプル)
└── class_names.txt (クラスリスト)
```

**train.csv の形式**:

```csv
video_path,label,label_id
clips/clip_0000.mp4,advance,0
clips/clip_0001.mp4,hold,1
clips/clip_0002.mp4,release,2
```

### データセットの統計確認

スクリプトが自動的に以下を表示します：

```
データセット統計:
- 総サンプル数: 600
- クラス数: 4
- クラス分布:
  - advance: 150 (25.0%)
  - hold: 150 (25.0%)
  - release: 150 (25.0%)
  - reverse: 150 (25.0%)
```

## 🔀 ステップ 4: データセット分割

### Train / Val / Test 分割

```bash
# データセットを70% train / 15% val / 15% testに分割
uv run python scripts/split_dataset.py \
  --input data/training_dataset/train.csv \
  --output data/training_dataset \
  --train_ratio 0.7 \
  --val_ratio 0.15 \
  --test_ratio 0.15 \
  --seed 42
```

**オプション**:

- `--input`: 元の CSV ファイル
- `--output`: 出力先ディレクトリ
- `--train_ratio`: 学習データの割合（デフォルト: 0.7）
- `--val_ratio`: 検証データの割合（デフォルト: 0.15）
- `--test_ratio`: テストデータの割合（デフォルト: 0.15）
- `--seed`: 乱数シード（再現性のため）

**出力**:

```
data/training_dataset/
├── train.csv (420サンプル)
├── val.csv (90サンプル)
└── test.csv (90サンプル)
```

**分割統計の表示**:

```
分割結果:
- Train: 420サンプル (70.0%)
  - advance: 105, hold: 105, release: 105, reverse: 105
- Val: 90サンプル (15.0%)
  - advance: 22, hold: 23, release: 22, reverse: 23
- Test: 90サンプル (15.0%)
  - advance: 23, hold: 22, release: 23, reverse: 22
```

## 🎓 ステップ 5: モデル学習

### 設定ファイルの確認

`configs/videomae_config.yaml`を確認・編集：

```yaml
model:
  name: "MCG-NJU/videomae-base-finetuned-kinetics"
  num_labels: 4 # クラス数に合わせて変更
  num_frames: 16
  image_size: 224

data:
  dataset_path: "data/training_dataset"
  train_csv: "train.csv"
  val_csv: "val.csv"
  test_csv: "test.csv"
  class_names: "class_names.txt"

training:
  batch_size: 8 # GPUメモリに応じて調整
  num_epochs: 50
  learning_rate: 5e-5
  warmup_ratio: 0.1
  gradient_accumulation_steps: 2
  fp16: true # 混合精度学習
  save_steps: 500
  eval_steps: 500
  logging_steps: 100
  early_stopping_patience: 5
  early_stopping_threshold: 0.01

inference:
  batch_size: 16
  num_workers: 4
```

### 学習の実行

```bash
# 学習を開始
uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_gesture
```

**オプション**:

- `--config`: 設定ファイルのパス
- `--output_dir`: モデル保存先
- `--resume_from_checkpoint`: チェックポイントから再開

### TensorBoard で監視

別のターミナルで TensorBoard を起動：

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
uv run tensorboard --logdir models/videomae_gesture/runs
```

ブラウザで `http://localhost:6006` を開いて以下を監視：

- **Loss**: 学習損失と検証損失
- **Accuracy**: 学習精度と検証精度
- **Learning Rate**: 学習率の変化
- **GPU Memory**: メモリ使用量

### 学習中の出力例

```
Epoch 1/50
Train Loss: 1.386, Train Acc: 0.450
Val Loss: 1.210, Val Acc: 0.556
Saving checkpoint to models/videomae_gesture/checkpoint-500

Epoch 2/50
Train Loss: 0.890, Train Acc: 0.667
Val Loss: 0.756, Val Acc: 0.722
...

Epoch 25/50
Train Loss: 0.102, Train Acc: 0.976
Val Loss: 0.156, Val Acc: 0.944
New best model! Saving to checkpoint-best

Early stopping triggered at epoch 30
Best validation accuracy: 0.956 at epoch 28
```

### 学習済みモデルの保存場所

```
models/videomae_gesture/
├── checkpoint-500/
├── checkpoint-1000/
├── checkpoint-best/  # ベストモデル（推論用）
│   ├── config.json
│   ├── preprocessor_config.json
│   ├── pytorch_model.bin
│   └── training_args.bin
└── runs/  # TensorBoardログ
```

## 🎯 ステップ 6: ハイパーパラメータチューニング

### 学習率の調整

精度が向上しない場合：

```yaml
training:
  learning_rate: 1e-5 # 5e-5から下げる
  warmup_ratio: 0.2 # 0.1から上げる
```

過学習が発生する場合：

```yaml
training:
  learning_rate: 5e-5
  weight_decay: 0.05 # 重み減衰を追加
```

### バッチサイズの調整

メモリ不足の場合：

```yaml
training:
  batch_size: 4 # 8から4に減らす
  gradient_accumulation_steps: 4 # 2から4に増やす
```

より高速に学習したい場合（48GB GPU）：

```yaml
training:
  batch_size: 16
  gradient_accumulation_steps: 1
```

### データ拡張の調整

過学習が発生する場合、より強いデータ拡張を適用（コード内で設定）：

```python
# train_videomae.py内で調整
data_augmentation = {
    "horizontal_flip": 0.5,
    "color_jitter": 0.4,
    "random_crop_scale": (0.8, 1.0),
    "random_rotation": 10,
}
```

### Early Stopping の調整

学習が早期終了しすぎる場合：

```yaml
training:
  early_stopping_patience: 10 # 5から10に増やす
  early_stopping_threshold: 0.001 # 0.01から0.001に下げる
```

## 📈 学習のベストプラクティス

### 1. データ品質が最重要

- **高品質なアノテーション** > 大量のノイズデータ
- 曖昧なサンプルは除外する
- クラス間のバランスを保つ

### 2. 小規模データセットの場合

- より強いデータ拡張を使用
- 学習率を下げる
- Dropout を増やす
- Early Stopping を慎重に設定

### 3. 大規模データセットの場合

- バッチサイズを大きくする
- 学習率を上げる
- エポック数を増やす

### 4. 転移学習の活用

- 事前学習済みモデルから開始（デフォルト）
- 最初は最終層のみを学習
- 後で全体を fine-tuning

### 5. 定期的な評価

- 検証データで定期的に評価
- 混同行列で誤分類パターンを確認
- 誤分類サンプルを再検討

## 🚨 トラブルシューティング

### 問題 1: 学習が進まない（精度が上がらない）

**原因**:

- 学習率が高すぎる/低すぎる
- データが少なすぎる
- クラスが不均衡

**解決策**:

```yaml
training:
  learning_rate: 1e-5 # 下げる
  warmup_ratio: 0.2 # 増やす
  num_epochs: 100 # 増やす
```

### 問題 2: 過学習（Train は良いが Val が悪い）

**原因**:

- データが少ない
- モデルが複雑すぎる
- データ拡張が不足

**解決策**:

- データを増やす
- より強いデータ拡張
- Early Stopping を有効化
- Dropout を追加

### 問題 3: メモリ不足

**症状**: `CUDA out of memory`

**解決策**:

```yaml
training:
  batch_size: 2 # さらに減らす
  gradient_accumulation_steps: 8 # 増やす
  fp16: true # 必ず有効化
```

### 問題 4: 学習が遅い

**解決策**:

- `num_workers`を増やす（CPU 並列処理）
- `fp16`を有効化
- より小さいモデルを検討
- バッチサイズを増やす

## ✅ 学習完了チェックリスト

- [ ] 十分なデータ量（各クラス 100+サンプル）
- [ ] バランスの取れたクラス分布
- [ ] 高品質なアノテーション
- [ ] 適切な train/val/test 分割
- [ ] 学習が収束（損失が減少）
- [ ] 検証精度が目標を達成（90%以上）
- [ ] 過学習が発生していない
- [ ] ベストモデルが保存されている
- [ ] TensorBoard ログが記録されている

チェックが完了したら、次は[README_INFERENCE.md](README_INFERENCE.md)に進んでください。

---

**作成日**: 2025-10-21  
**更新日**: 2025-10-21  
**推奨 GPU**: NVIDIA RTX 6000 Ada (48GB) / RTX A5500 (24GB)
