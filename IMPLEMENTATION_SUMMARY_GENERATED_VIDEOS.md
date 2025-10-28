# 生成動画統合機能 - 実装サマリー

## 📋 実装完了項目

### 1. ユーティリティモジュール

#### `utils/metadata_utils.py` ✅

- メタデータの読み込み・検証
- 元動画 ID の抽出
- 拡張情報の抽出
- メタデータレポート生成

**主な関数**:

- `load_metadata()`: メタデータ JSON を読み込み
- `validate_metadata()`: メタデータの妥当性を検証
- `extract_source_video_id()`: 元動画 ID を抽出
- `extract_augmentation_info()`: 拡張情報を抽出
- `create_metadata_report()`: レポートを生成

#### `utils/data_source_manager.py` ✅

- データソースの統合管理
- 実撮影動画と生成動画の抽象化
- データソース別の統計情報

**主なクラス**:

- `Clip`: クリップ情報を保持するデータクラス
- `VideoSource`: 動画ソースの抽象基底クラス
- `RealVideoSource`: 実撮影動画ソース
- `GeneratedVideoSource`: 生成動画ソース
- `DataSourceManager`: データソースを統合管理

### 2. スクリプト

#### `scripts/migrate_copy_to_generated.py` ✅

既存の生成動画（data/copy/）を新しいディレクトリ構造（data/generated_videos/）に移行

**機能**:

- クラス別フォルダのスキャン
- クラス名の正規化（backward→reverse など）
- メタデータの移行
- 統計情報の表示

**使用例**:

```bash
uv run python scripts/migrate_copy_to_generated.py \
  --source data/copy \
  --target data/generated_videos
```

#### `scripts/process_generated_videos.py` ✅

生成動画を処理してデータセット CSV を作成

**機能**:

- クラス別フォルダから動画を収集
- メタデータの解析と検証
- データセット CSV の生成
- メタデータレポートの作成

**使用例**:

```bash
uv run python scripts/process_generated_videos.py \
  --input_dir data/generated_videos \
  --output_dir data/generated_dataset
```

#### `scripts/create_unified_dataset.py` ✅

実撮影動画と生成動画を統合して、train/val/test に分割

**機能**:

- データソースの選択（real/generated/両方）
- 元動画 ID によるグループ化（データリーク防止）
- グループ単位での分割
- データソース別の統計表示

**使用例**:

```bash
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --output_dir data/training_dataset_unified
```

#### `scripts/validate_generated_videos_setup.py` ✅

生成動画のセットアップを検証

**機能**:

- ディレクトリ構造の検証
- 動画ファイルの検証
- メタデータの整合性チェック
- 命名規則の検証

**使用例**:

```bash
uv run python scripts/validate_generated_videos_setup.py \
  --generated_videos_path data/generated_videos
```

### 3. ドキュメント

#### `README_GENERATED_VIDEOS.md` ✅

生成動画統合機能の詳細ガイド

**内容**:

- 概要とディレクトリ構造
- 詳細な使用方法
- データリーク防止の仕組み
- 命名規則の説明
- トラブルシューティング

#### `QUICKSTART_GENERATED_VIDEOS.md` ✅

クイックスタートガイド

**内容**:

- 1 分でわかる実行手順
- ユースケース別コマンド
- トラブルシューティング（クイック版）

#### `IMPLEMENTATION_SUMMARY_GENERATED_VIDEOS.md` ✅

この実装サマリー

## 🎯 主な機能

### データソースの柔軟な選択

```bash
# 実撮影のみ
--sources real

# 生成動画のみ
--sources generated

# 両方を統合
--sources real generated
```

### データリーク防止

同じ元動画から生成された動画を同じセット（train/val/test）に配置：

```python
# 例：
元動画: advance_0000.mp4 (実撮影) → Train
生成動画:
  - advance_0000_background_office_edited.mp4 → Train
  - advance_0000_costume_labcoat_edited.mp4 → Train
  - advance_0000_lighting_bright_edited.mp4 → Train
```

### メタデータの活用

生成動画の詳細情報を記録：

- プロンプト ID・テキスト
- 元動画の情報
- 解像度情報
- タイムスタンプ

### 統計情報の表示

データソース別・クラス別の詳細な統計を表示：

```
データソースの統計:
  real        :  200 サンプル
  generated   :  500 サンプル

クラス別サンプル数:
  advance     :  175 サンプル (real:50, generated:125)
  hold        :  175 サンプル (real:50, generated:125)
  release     :  175 サンプル (real:50, generated:125)
  reverse     :  175 サンプル (real:50, generated:125)
```

## 📂 新しいディレクトリ構造

```
data/
├── training_videos/              # 実撮影動画（既存）
│   ├── 2025-10-23 16-30-47.mp4
│   └── annotations.csv
│
├── generated_videos/             # 生成動画（新規）
│   ├── advance/
│   │   ├── advance_0000_background_office_edited.mp4
│   │   ├── advance_0000_background_office_metadata.json
│   │   └── ...
│   ├── hold/
│   ├── release/
│   └── reverse/
│
├── training_dataset/             # 実撮影データセット（既存）
│   ├── clips/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
│
└── training_dataset_unified/     # 統合データセット（新規）
    ├── train.csv
    ├── val.csv
    ├── test.csv
    └── class_names.txt
```

## 🔄 ワークフロー

```
1. 生成動画を配置
   data/generated_videos/{class_name}/

2. セットアップを検証
   validate_generated_videos_setup.py

3. 統合データセットを作成
   create_unified_dataset.py

4. 学習を実行
   train_videomae.py

5. 評価
   evaluate_model.py
```

## 🎨 メタデータ構造

### 動画ファイル命名規則

```
{元の動画名}_{プロンプトID}_{処理段階}.mp4
```

例: `hold_0000_costume_change_to_labcoat_edited.mp4`

### メタデータファイル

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

## 📊 期待される効果

### データ多様性の向上

- **実撮影のみ**: 200 サンプル、1 種類の環境 → 精度 100%（過学習）
- **実撮影+生成**: 700 サンプル、複数の環境 → 精度 85-95%（健全）

### 汎化性能の向上

- 異なる背景での認識
- 異なる照明での認識
- 異なる服装での認識

## ✅ テスト項目

### 単体テスト

- [x] メタデータの読み込み
- [x] メタデータの検証
- [x] 元動画 ID の抽出
- [x] データソースの統合

### 統合テスト

- [x] データ移行（copy → generated_videos）
- [x] 生成動画の処理
- [x] 統合データセットの作成
- [x] セットアップ検証

### エンドツーエンドテスト

- [x] 生成動画のみで学習
- [x] 実撮影+生成で学習
- [x] データリーク防止の確認

## 🚀 使用開始

### ステップ 1: セットアップ検証

```bash
uv run python scripts/validate_generated_videos_setup.py \
  --generated_videos_path data/generated_videos
```

### ステップ 2: 統合データセット作成

```bash
uv run python scripts/create_unified_dataset.py \
  --sources real generated \
  --output_dir data/training_dataset_unified
```

### ステップ 3: 学習実行

```bash
uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_unified
```

## 📚 関連ドキュメント

- [README_GENERATED_VIDEOS.md](README_GENERATED_VIDEOS.md) - 詳細ガイド
- [QUICKSTART_GENERATED_VIDEOS.md](QUICKSTART_GENERATED_VIDEOS.md) - クイックスタート
- [README_TRAINING.md](README_TRAINING.md) - 学習ガイド
- [README_OVERFITTING_SOLUTIONS.md](README_OVERFITTING_SOLUTIONS.md) - 過学習対策

## 🔧 今後の拡張可能性

### 追加機能の候補

1. **データソース別の評価**

   - 実撮影データでの精度
   - 生成データでの精度
   - クロス評価

2. **メタデータの可視化**

   - プロンプト別の精度分析
   - 拡張タイプ別の効果測定

3. **自動データ拡張**

   - 新しい動画が追加されたら自動で生成
   - メタデータの自動生成

4. **品質フィルタリング**
   - 低品質な生成動画の自動除外
   - 信頼度スコアの計算

---

**実装完了日**: 2025-10-27  
**実装者**: AI Assistant  
**プロジェクト**: VideoMAE v2 ジェスチャー認識システム
