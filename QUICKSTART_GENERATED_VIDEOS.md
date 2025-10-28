# 🚀 生成動画統合 - クイックスタート

生成動画を学習に統合するための最速ガイドです。

## ⚡ 1 分でわかる実行手順

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0

# ステップ1: 既存動画を移行（初回のみ）
uv run python scripts/migrate_copy_to_generated.py \
  --source data/copy \
  --target data/generated_videos

# ステップ2: 統合データセットを作成
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --output_dir data/training_dataset_unified

# ステップ3: 学習実行
uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_unified
```

## 📋 詳細な手順

### ステップ 1: データの準備

#### 1-1. 生成動画の配置

生成動画を以下の構造で配置：

```
data/generated_videos/
├── advance/
│   ├── advance_0000_background_office_edited.mp4
│   ├── advance_0000_background_office_metadata.json
│   └── ...
├── hold/
├── release/
└── reverse/
```

#### 1-2. 既存動画の移行（data/copy/ がある場合）

```bash
# ドライランで確認
uv run python scripts/migrate_copy_to_generated.py \
  --source data/copy \
  --target data/generated_videos \
  --dry-run

# 実際に移行
uv run python scripts/migrate_copy_to_generated.py \
  --source data/copy \
  --target data/generated_videos
```

### ステップ 2: データセットの作成

#### オプション 1: 実撮影のみ

```bash
uv run python scripts/create_unified_dataset.py \
  --sources real \
  --output_dir data/training_dataset_real
```

#### オプション 2: 生成動画のみ

```bash
uv run python scripts/create_unified_dataset.py \
  --sources generated \
  --output_dir data/training_dataset_generated
```

#### オプション 3: 両方を統合（推奨）

```bash
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --output_dir data/training_dataset_unified
```

### ステップ 3: 学習の実行

#### configs/videomae_config.yaml を編集

```yaml
data:
  # データセットパスを更新
  dataset_path: "data/training_dataset_unified"
  # ...
```

#### 学習実行

```bash
# 標準設定で学習
uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_unified

# 2エポック設定で学習
uv run python scripts/train_videomae.py \
  --config configs/videomae_config_zero_epoch.yaml \
  --output_dir models/videomae_unified_2epoch
```

## 🎯 ユースケース別コマンド

### ケース 1: とりあえず試す

```bash
# 生成動画のみで学習（最も簡単）
uv run python scripts/create_unified_dataset.py \
  --sources generated \
  --output_dir data/training_dataset_test

uv run python scripts/train_videomae.py \
  --config configs/videomae_config_zero_epoch.yaml \
  --output_dir models/test
```

### ケース 2: データを増やしたい

```bash
# 実撮影+生成の両方を使用
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --output_dir data/training_dataset_augmented

uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_augmented
```

### ケース 3: 特定のクラスのみ

```bash
# advanceとholdのみ学習
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --classes advance hold \
  --output_dir data/training_dataset_2class

uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_2class
```

### ケース 4: 分割比率を変更

```bash
# Train 80%, Val 10%, Test 10%
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --output_dir data/training_dataset_80_10_10 \
  --train_ratio 0.8 \
  --val_ratio 0.1 \
  --test_ratio 0.1
```

## 📊 結果の確認

### データセット統計

```bash
# 統合データセット作成時に自動表示
# または、もう一度実行して確認
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --output_dir data/training_dataset_unified
```

### 学習結果

```bash
# TensorBoardで確認
uv run tensorboard --logdir models/videomae_unified/logs

# 評価実行
uv run python scripts/evaluate_model.py \
  --model models/videomae_unified \
  --test_csv data/training_dataset_unified/test.csv \
  --output_dir results/evaluation_unified
```

## 🔄 ワークフロー全体

```mermaid
graph TD
    A[生成動画] -->|配置| B[data/generated_videos/]
    C[実撮影動画] -->|既存| D[data/training_dataset/clips/]
    B -->|create_unified_dataset.py| E[統合データセット]
    D -->|create_unified_dataset.py| E
    E -->|train_videomae.py| F[学習済みモデル]
    F -->|evaluate_model.py| G[評価結果]
```

## ⚡ トラブルシューティング（クイック）

### エラー: "クラスが見つかりません"

```bash
# クラス名を明示的に指定
uv run python scripts/create_unified_dataset.py \
  --sources generated \
  --classes advance hold release reverse \
  --output_dir data/training_dataset_test
```

### エラー: "メタデータが見つかりません"

```bash
# メタデータなしで実行（警告は出るが続行）
uv run python scripts/create_unified_dataset.py \
  --sources generated \
  --output_dir data/training_dataset_test

# または実撮影のみ使用
uv run python scripts/create_unified_dataset.py \
  --sources real \
  --output_dir data/training_dataset_real
```

### データリークの確認

```bash
# 同じ元動画IDが train と test に含まれていないか確認
grep "advance_0000" data/training_dataset_unified/train.csv
grep "advance_0000" data/training_dataset_unified/test.csv

# 両方に含まれている場合は再作成
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --output_dir data/training_dataset_unified \
  --seed 123  # 異なるシード値で試す
```

## 🎓 次のステップ

1. **データセット作成**: 統合データセットを作成
2. **学習実行**: 2 エポックから試す
3. **評価**: データソース別の精度を確認
4. **調整**: 必要に応じてデータソースや分割比率を調整
5. **本番学習**: 最適な設定で本番学習を実行

## 📚 詳細ドキュメント

- [README_GENERATED_VIDEOS.md](README_GENERATED_VIDEOS.md) - 詳細ガイド
- [README_TRAINING.md](README_TRAINING.md) - 学習ガイド
- [README_OVERFITTING_SOLUTIONS.md](README_OVERFITTING_SOLUTIONS.md) - 過学習対策

---

**最終更新**: 2025-10-27  
**所要時間**: 約 10-15 分（データセット作成 + 学習）
