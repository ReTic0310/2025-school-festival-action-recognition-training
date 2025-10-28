# 生成動画統合ガイド

このガイドでは、AI 生成動画を学習データとして統合する方法を説明します。

## 🎯 概要

実撮影動画と生成動画（Lucy Edit / SeedVR2 で生成）を統合管理し、学習時にデータソースを柔軟に選択できるシステムです。

## 📁 ディレクトリ構造

```
data/
├── training_videos/              # 実撮影動画
│   ├── 2025-10-23 16-30-47.mp4
│   └── annotations.csv
│
├── generated_videos/             # 生成動画（クラス別フォルダ）
│   ├── advance/
│   │   ├── advance_0000_background_change_to_office_edited.mp4
│   │   ├── advance_0000_background_change_to_office_metadata.json
│   │   └── ...
│   ├── hold/
│   ├── release/
│   └── reverse/
│
├── training_dataset/             # 現在の学習用データセット
│   ├── clips/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
│
└── training_dataset_unified/     # 統合データセット（新規作成）
    ├── train.csv
    ├── val.csv
    ├── test.csv
    └── class_names.txt
```

## 🚀 使用方法

### ステップ 1: 既存の生成動画を移行（初回のみ）

`data/copy/` に既に生成動画がある場合、新しい構造に移行します。

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate

# ドライランで確認
uv run python scripts/migrate_copy_to_generated.py \
  --source data/copy \
  --target data/generated_videos \
  --dry-run

# 実際に移行（コピー）
uv run python scripts/migrate_copy_to_generated.py \
  --source data/copy \
  --target data/generated_videos

# 移動する場合
uv run python scripts/migrate_copy_to_generated.py \
  --source data/copy \
  --target data/generated_videos \
  --move
```

**クラス名マッピング**:

- `backward` → `reverse`
- `forward` → `advance`
- その他はそのまま

### ステップ 2: 生成動画を処理

生成動画のメタデータを解析し、データセット CSV を作成します。

```bash
# 生成動画を処理
uv run python scripts/process_generated_videos.py \
  --input_dir data/generated_videos \
  --output_dir data/generated_dataset

# 特定のクラスのみ処理
uv run python scripts/process_generated_videos.py \
  --input_dir data/generated_videos \
  --output_dir data/generated_dataset \
  --classes advance hold release reverse
```

**出力**:

- `generated_videos_dataset.csv`: 全生成動画のリスト
- `class_names.txt`: クラス名リスト
- `metadata_report.txt`: メタデータ統計レポート

### ステップ 3: 統合データセットを作成

実撮影動画と生成動画を統合して、train/val/test に分割します。

#### 実撮影動画のみ

```bash
uv run python scripts/create_unified_dataset.py \
  --sources real \
  --output_dir data/training_dataset_real_only
```

#### 生成動画のみ

```bash
uv run python scripts/create_unified_dataset.py \
  --sources generated \
  --output_dir data/training_dataset_generated_only
```

#### 両方を統合（推奨）

```bash
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --output_dir data/training_dataset_unified \
  --train_ratio 0.7 \
  --val_ratio 0.15 \
  --test_ratio 0.15
```

#### 特定のクラスのみ

```bash
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --classes advance hold \
  --output_dir data/training_dataset_unified
```

### ステップ 4: 統合データセットで学習

```bash
# 統合データセットを使用して学習
uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_unified

# 設定ファイルでデータセットパスを指定する場合
# configs/videomae_config.yaml の data.dataset_path を
# "data/training_dataset_unified" に変更
```

## 📊 データリーク防止

このシステムは、**同じ元動画から生成された動画を同じセット（train/val/test）に配置**することで、データリークを防ぎます。

### 例

```
元動画: advance_0000.mp4 (実撮影)
└─ 生成動画:
   ├─ advance_0000_background_office_edited.mp4
   ├─ advance_0000_costume_labcoat_edited.mp4
   └─ advance_0000_lighting_bright_edited.mp4

→ 全て同じセット（例：Train）に配置
```

### 分割ロジック

1. クリップを元動画 ID でグループ化
2. グループ単位で train/val/test に分割
3. 各グループ内の全クリップ（実撮影+生成）を同じセットに配置

## 🎨 生成動画の命名規則

### 動画ファイル

```
{元の動画名}_{プロンプトID}_{処理段階}.mp4
```

例: `hold_0000_costume_change_to_labcoat_edited.mp4`

### メタデータファイル

```
{元の動画名}_{プロンプトID}_metadata.json
```

例: `hold_0000_costume_change_to_labcoat_metadata.json`

### メタデータの構造

```json
{
  "original_width": 1920,
  "original_height": 1080,
  "edited_width": 832,
  "edited_height": 480,
  "source_video": "inputs/hold/hold_0000.mp4",
  "prompt_id": "costume_change_to_labcoat",
  "edited_video": "lucy_outputs/hold/hold_0000_costume_change_to_labcoat_edited.mp4",
  "timestamp": "2025-10-23T16:45:30.987654",
  "class_name": "hold",
  "prompt": "Change ONLY the costume to a white lab coat.",
  "negative_prompt": "no pose change, no background change",
  "num_frames": 120
}
```

## 📈 期待される効果

### データ多様性の向上

```
実撮影のみ:
- サンプル数: 200
- 環境: 1種類（同じ背景・照明）
- 精度: 100% (過学習)

実撮影 + 生成:
- サンプル数: 200 + 500 = 700
- 環境: 複数（背景・照明・服装のバリエーション）
- 精度: 85-95% (健全な学習)
```

### 汎化性能の向上

- 異なる背景での認識
- 異なる照明での認識
- 異なる服装での認識

## 🔍 統計情報の確認

### データセット統計

```bash
# 統合データセットの統計を表示
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --output_dir data/training_dataset_unified

# 出力例:
# データソースの統計:
#   real        :  200 サンプル
#   generated   :  500 サンプル
#
# クラス別サンプル数:
#   advance     :  175 サンプル (real:50, generated:125)
#   hold        :  175 サンプル (real:50, generated:125)
#   release     :  175 サンプル (real:50, generated:125)
#   reverse     :  175 サンプル (real:50, generated:125)
```

### メタデータレポート

```bash
# 生成動画のメタデータレポートを確認
cat data/generated_dataset/metadata_report.txt
```

## 🛠️ トラブルシューティング

### メタデータが見つからない

```bash
# メタデータの命名規則を確認
# {動画名}_metadata.json が必要

# 例:
# advance_0000_background_office_edited.mp4
# → advance_0000_background_office_metadata.json
```

### クラス名が一致しない

```bash
# クラス名マッピングファイルを作成
cat > class_mapping.json << EOF
{
  "backward": "reverse",
  "forward": "advance"
}
EOF

# マッピングを指定して移行
uv run python scripts/migrate_copy_to_generated.py \
  --source data/copy \
  --target data/generated_videos \
  --class-mapping class_mapping.json
```

### データリークの確認

```bash
# 同じ元動画から生成された動画が
# 異なるセット（train/val/test）に分割されていないか確認

# train.csv と test.csv を比較
grep "advance_0000" data/training_dataset_unified/train.csv
grep "advance_0000" data/training_dataset_unified/test.csv

# 同じ元動画IDが両方に含まれている場合はデータリーク！
```

## 📝 ベストプラクティス

### 1. 段階的な統合

```bash
# ステップ1: 実撮影のみで学習
uv run python scripts/create_unified_dataset.py \
  --sources real \
  --output_dir data/training_dataset_real

# ステップ2: 生成動画のみで学習
uv run python scripts/create_unified_dataset.py \
  --sources generated \
  --output_dir data/training_dataset_generated

# ステップ3: 両方を統合して学習
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --output_dir data/training_dataset_unified
```

### 2. データソース別の評価

学習後、データソース別の精度を分析：

```python
# 評価スクリプトで各データソースの精度を確認
# - 実撮影データでの精度
# - 生成データでの精度
# - 新規実撮影データでの精度
```

### 3. バージョン管理

```bash
# データセットのバージョンを管理
data/
├── training_dataset_v1/  # 実撮影のみ
├── training_dataset_v2/  # 生成動画追加
└── training_dataset_v3/  # さらに追加
```

## 🎯 次のステップ

1. **生成動画の配置**: `data/generated_videos/` に生成動画を配置
2. **メタデータの確認**: 各動画に対応する `_metadata.json` が存在することを確認
3. **統合データセット作成**: `create_unified_dataset.py` を実行
4. **学習実行**: 統合データセットで学習
5. **評価**: データソース別の性能を分析

## 📚 関連ドキュメント

- [README.md](README.md) - メインガイド
- [README_TRAINING.md](README_TRAINING.md) - 学習ガイド
- [README_OVERFITTING_SOLUTIONS.md](README_OVERFITTING_SOLUTIONS.md) - 過学習対策

---

**作成日**: 2025-10-27  
**対象**: VideoMAE v2 ジェスチャー認識システム  
**機能**: 生成動画統合機能
