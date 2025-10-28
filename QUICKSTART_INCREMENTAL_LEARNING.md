# 🔄 増分学習（追加データでの学習）- クイックスタート

新しい動画を追加して、既存モデルを更新する方法を説明します。

## ⚡ 1 分でわかる手順

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0

# 1. 新しい動画とアノテーションを配置
cp 新しい動画*.mp4 data/training_videos/
cp 更新されたannotations.csv data/training_videos/

# 2. クリップ生成
uv run python scripts/process_labelstudio_multi.py \
  --video_dir data/training_videos \
  --csv data/training_videos/annotations.csv \
  --output data/training_dataset

# 3. データ再分割
uv run python scripts/split_dataset.py \
  --input data/training_dataset/clips \
  --output data/training_dataset

# 4. 継続学習
uv run python scripts/train_videomae.py \
  --config configs/videomae_config_incremental.yaml \
  --output_dir models/videomae_gesture_v2 \
  --resume_from_checkpoint models/videomae_gesture/checkpoint-50
```

## 📋 詳細な手順

### ステップ 1: 新しい動画の準備

#### 1-1. 動画撮影

新しいジェスチャー動画を撮影（13 本追加の例）

#### 1-2. Label Studio でアノテーション

1. Label Studio で新しい動画をインポート
2. 既存の動画も含めて全てアノテーション
3. CSV でエクスポート（全動画のアノテーションが含まれる）

#### 1-3. ファイル配置

```bash
# 新しい動画を配置
cp 新しい動画1.mp4 data/training_videos/
cp 新しい動画2.mp4 data/training_videos/
# ... (13本すべて)

# 更新されたannotations.csvを配置
cp 更新されたannotations.csv data/training_videos/annotations.csv
```

### ステップ 2: クリップ生成

#### オプション A: 全動画を再処理（推奨）

```bash
# 全動画を再処理
uv run python scripts/process_labelstudio_multi.py \
  --video_dir data/training_videos \
  --csv data/training_videos/annotations.csv \
  --output data/training_dataset
```

#### オプション B: 新規動画のみ処理

```bash
# 新しいディレクトリに新規動画のみ処理
mkdir data/training_videos_new
cp 新しい動画*.mp4 data/training_videos_new/

# 新規動画のアノテーションのみ抽出してCSV作成
# （手動でannotations.csvから新規動画の行のみ抽出）

uv run python scripts/process_labelstudio_multi.py \
  --video_dir data/training_videos_new \
  --csv data/training_videos_new/annotations_new.csv \
  --output data/training_dataset_new

# 新しいクリップを既存に追加
cp -r data/training_dataset_new/clips/* data/training_dataset/clips/
```

### ステップ 3: データセット再分割

```bash
# 全データ（既存+新規）を再分割
uv run python scripts/split_dataset.py \
  --input data/training_dataset/clips \
  --output data/training_dataset \
  --train_ratio 0.7 \
  --val_ratio 0.15 \
  --test_ratio 0.15 \
  --seed 42
```

### ステップ 4: 学習実行

#### 方法 A: 継続学習（既存モデルから続ける）

```bash
# 既存モデルから継続学習（推奨）
uv run python scripts/train_videomae.py \
  --config configs/videomae_config_incremental.yaml \
  --output_dir models/videomae_gesture_v2 \
  --resume_from_checkpoint models/videomae_gesture/checkpoint-50
```

**利点**:

- 学習時間が短い（30 分程度）
- 既存の知識を保持
- 新規データで微調整

#### 方法 B: ゼロから再学習

```bash
# 全データでゼロから再学習
uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_gesture_retrained
```

**利点**:

- クリーンなスタート
- 全データに均等に学習
- データリークのリスクが低い

### ステップ 5: 評価

```bash
# 新しいモデルを評価
uv run python scripts/evaluate_model.py \
  --model models/videomae_gesture_v2 \
  --test_csv data/training_dataset/test.csv \
  --output_dir results/evaluation_v2

# 既存モデルと比較
uv run python scripts/evaluate_model.py \
  --model models/videomae_gesture/checkpoint-50 \
  --test_csv data/training_dataset/test.csv \
  --output_dir results/evaluation_v1
```

## 🎯 データ分割戦略

### 戦略 1: 全データをランダム分割（簡単）

```bash
# 既存+新規を全てランダム分割
uv run python scripts/split_dataset.py \
  --input data/training_dataset/clips \
  --output data/training_dataset
```

**注意**: データリークのリスクあり

### 戦略 2: 動画単位で分割（推奨）

```bash
# 動画IDで分割（データリーク防止）
uv run python scripts/split_dataset_by_video.py \
  --input_csv data/training_dataset/all_clips.csv \
  --output_dir data/training_dataset \
  --train_videos 0 1 2 3 4 5 6 7 8 9 10 \
  --val_videos 11 12 \
  --test_videos 13 14 15 16 17 18 19 20
```

### 戦略 3: 新規動画のみテスト（最も推奨）

```bash
# 既存動画: Train + Val
# 新規動画: Test（真の汎化性能を測定）

uv run python scripts/split_dataset_by_video.py \
  --train_videos 0 1 2 3 4 5 6 7 8 9 \
  --val_videos 10 11 \
  --test_videos 12 13 14 15 16 17 18 19 20 21 22 23 24
```

## 📊 継続学習の設定

`configs/videomae_config_incremental.yaml`:

```yaml
training:
  num_epochs: 5 # 少なめ（通常: 8）
  learning_rate: 1.0e-5 # 低め（通常: 5e-5）
  warmup_ratio: 0.05 # 短め（通常: 0.1）
```

**なぜ学習率を低くするのか？**

- 既存の知識を保持しつつ微調整するため
- 新規データに過度に適応しないため

## 🔍 性能比較

### 比較すべき指標

```bash
# v1（既存モデル）vs v2（更新モデル）

# 全体精度の比較
cat results/evaluation_v1/evaluation_report.txt
cat results/evaluation_v2/evaluation_report.txt

# クラス別精度の比較
# - 既存クラス: v1とv2の精度比較
# - 新規データ: v2の精度を確認
```

### 期待される結果

```
既存モデル（v1）:
  既存データ: 100%（過学習）
  新規データ: 30-50%（汎化不足）

継続学習（v2）:
  既存データ: 95-100%（保持）
  新規データ: 70-90%（改善）

再学習（v2）:
  既存データ: 95-100%
  新規データ: 80-95%（最良）
```

## ⚠️ トラブルシューティング

### Q1: 継続学習で精度が下がった

```bash
# 学習率をさらに下げる
# configs/videomae_config_incremental.yaml を編集
learning_rate: 5.0e-6  # 1e-5 → 5e-6

# またはエポック数を減らす
num_epochs: 3  # 5 → 3
```

### Q2: 新規データで精度が上がらない

```bash
# ゼロから再学習を試す
uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_gesture_retrained
```

### Q3: データリークが心配

```bash
# 動画単位で厳密に分割
uv run python scripts/split_dataset_by_video.py \
  --train_videos 0 1 2 3 4 5 6 7 8 9 \
  --val_videos 10 11 \
  --test_videos 12 13 14 15 16 17 18 19 20 21 22 23 24
```

## 📈 ベストプラクティス

### 1. まず継続学習で試す

```bash
# 1. 継続学習（速い）
uv run python scripts/train_videomae.py \
  --config configs/videomae_config_incremental.yaml \
  --resume_from_checkpoint models/videomae_gesture/checkpoint-50

# 2. 評価

# 3. 必要なら再学習
```

### 2. バージョン管理

```bash
# モデルのバージョンを管理
models/
├── videomae_gesture/     # v1
└── videomae_gesture_v2/  # v2

# データセットもバージョン管理
data/
├── training_dataset_v1/  # 初期
└── training_dataset_v2/  # 追加後
```

### 3. 性能をログに記録

```bash
# 評価結果をテキストファイルに記録
echo "v1: $(date)" >> performance_log.txt
cat results/evaluation_v1/evaluation_report.txt >> performance_log.txt

echo "v2: $(date)" >> performance_log.txt
cat results/evaluation_v2/evaluation_report.txt >> performance_log.txt
```

## 🎓 まとめ

### 新規データが少量の場合（<20%）

→ **継続学習を推奨**

### 新規データが大量の場合（>50%）

→ **再学習を推奨**

### 今回のケース（13 本追加、既存の 65%）

→ **両方試して比較を推奨**

---

**作成日**: 2025-10-27  
**対象**: 新規動画データの追加と増分学習  
**所要時間**: 継続学習 30 分 / 再学習 2-3 時間
