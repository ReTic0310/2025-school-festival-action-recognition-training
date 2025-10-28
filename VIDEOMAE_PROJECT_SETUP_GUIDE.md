# VideoMAE v2 ジェスチャー認識プロジェクト - 完全セットアップガイド

## 📋 概要

VideoMAE v2 を使用した新規ジェスチャー認識プロジェクトを 0 から構築します。このガイドに従えば、Label Studio でのアノテーションから学習、推論まで完全な環境が構築できます。

**前提条件:**

- ✅ uv が既にインストールされている
- ✅ NVIDIA GPU とドライバがインストールされている
- ✅ CUDA Toolkit がインストールされている

**重要なルール:**

- ✅ パッケージインストールは `uv add` コマンドのみ使用
- ❌ `pip install` コマンドは使用禁止
- ✅ すべてのコマンドは `uv run` を通じて実行

## 🎯 プロジェクト仕様

### 技術スタック

- **モデル**: VideoMAE v2 Base (Kinetics-400 事前学習)
- **フレームワーク**: Hugging Face Transformers
- **アノテーション**: Label Studio
- **パッケージ管理**: uv
- **GPU**: RTX 6000 Ada (48GB) / RTX A5500 (24GB)

### プロジェクト構造

```
videoMaeV2/
├── README.md                           # メインガイド
├── README_SETUP.md                     # セットアップ詳細ガイド
├── README_TRAINING.md                  # 学習ガイド
├── README_INFERENCE.md                 # 推論ガイド
├── pyproject.toml                      # 依存関係
├── configs/
│   └── videomae_config.yaml           # 設定ファイル
├── data/
│   ├── training_videos/               # 元動画
│   ├── training_dataset/              # 学習用データ
│   │   ├── clips/                     # 分割されたクリップ
│   │   ├── train.csv                  # 学習データリスト
│   │   ├── val.csv                    # 検証データリスト
│   │   ├── test.csv                   # テストデータリスト
│   │   └── class_names.txt            # クラス名リスト
│   └── input_videos/                  # 推論用動画
├── models/                             # 学習済みモデル保存先
├── results/                            # 推論結果保存先
├── scripts/
│   ├── process_labelstudio.py         # Label Studio変換
│   ├── split_dataset.py               # データセット分割
│   ├── train_videomae.py              # 学習スクリプト
│   ├── inference_videomae.py          # 推論スクリプト
│   └── evaluate_model.py              # モデル評価
└── utils/
    ├── video_utils.py                 # 動画処理ユーティリティ
    ├── dataset_utils.py               # データセットユーティリティ
    └── metrics.py                     # 評価指標
```

---

## 📝 作成するファイル一覧

### 1. README.md (メインガイド)

プロジェクト全体の概要と使い方を説明する包括的なドキュメント。

**内容:**

- プロジェクト概要
- クイックスタート
- ワークフロー図
- 主要機能
- トラブルシューティング

### 2. README_SETUP.md (詳細セットアップガイド)

環境構築の詳細な手順。

**内容:**

- Python 環境セットアップ（uv は既にインストール済みを前提）
- プロジェクト作成（`uv init`）
- 依存関係インストール（`uv add` のみ使用、`pip` 禁止）
- GPU セットアップ確認
- ディレクトリ構造作成
- すべてのコマンドは `uv run` を通じて実行

### 3. README_TRAINING.md (学習ガイド)

データ収集から学習まで。

**内容:**

- Label Studio セットアップ
- 動画撮影ガイドライン
- アノテーション方法
- データセット作成
- 学習実行
- ハイパーパラメータチューニング
- TensorBoard 監視

### 4. README_INFERENCE.md (推論ガイド)

学習済みモデルでの推論。

**内容:**

- 単一動画推論
- バッチ推論
- リアルタイム推論（Web カメラ）
- 結果の解釈
- モデル評価

### 5. pyproject.toml

Python 依存関係の定義。

**重要**: パッケージのインストールは必ず `uv add` コマンドを使用してください。`pip install` は禁止です。

**必須パッケージ:**

```toml
[project]
name = "videoMaeV2"
version = "0.1.0"
description = "VideoMAE v2によるジェスチャー認識システム"
requires-python = ">=3.10"
dependencies = [
    "transformers>=4.40.0",
    "datasets>=2.18.0",
    "accelerate>=0.28.0",
    "evaluate>=0.4.1",
    "torch>=2.0.0",
    "torchvision>=0.15.0",
    "av>=12.0.0",
    "opencv-python>=4.8.0",
    "pandas>=2.0.0",
    "numpy>=1.24.0",
    "pillow>=10.0.0",
    "pyyaml>=6.0",
    "tqdm>=4.65.0",
    "scikit-learn>=1.3.0",
    "matplotlib>=3.7.0",
    "tensorboard>=2.14.0",
]
```

**インストール方法:**

```bash
# 各パッケージをuv addでインストール
uv add transformers datasets accelerate evaluate
uv add torch torchvision
uv add av opencv-python pandas numpy pillow pyyaml tqdm scikit-learn matplotlib tensorboard
```

### 6. configs/videomae_config.yaml

モデル・学習・推論の設定。

**設定内容:**

```yaml
model:
  name: "MCG-NJU/videomae-base-finetuned-kinetics"
  num_labels: 4 # クラス数に応じて変更
  num_frames: 16
  image_size: 224

data:
  dataset_path: "data/training_dataset"
  train_csv: "train.csv"
  val_csv: "val.csv"
  test_csv: "test.csv"
  class_names: "class_names.txt"

training:
  batch_size: 8
  num_epochs: 50
  learning_rate: 5e-5
  warmup_ratio: 0.1
  gradient_accumulation_steps: 2
  fp16: true
  save_steps: 500
  eval_steps: 500
  logging_steps: 100

inference:
  batch_size: 16
  num_workers: 4
```

### 7. scripts/process_labelstudio.py

Label Studio CSV → 動画クリップ変換。

**機能:**

- Label Studio CSV パース
- JSON 形式のアノテーション解析
- 動画クリップ分割（ffmpeg 使用）
- train.csv 生成
- class_names.txt 生成
- 統計情報表示

**入力:** 動画ファイル + Label Studio CSV  
**出力:** clips/\*.mp4 + train.csv + class_names.txt

**使用例:**

```bash
uv run python scripts/process_labelstudio.py \
  --video data/training_videos/recording.mp4 \
  --csv annotations.csv \
  --output data/training_dataset
```

### 8. scripts/split_dataset.py

データセットを train/val/test に分割。

**機能:**

- 層化分割（クラスバランス維持）
- 70% train / 15% val / 15% test
- ランダムシード固定
- 分割統計表示

**入力:** train.csv  
**出力:** train.csv, val.csv, test.csv（上書き）

**使用例:**

```bash
uv run python scripts/split_dataset.py \
  --input data/training_dataset/train.csv \
  --output data/training_dataset
```

### 9. scripts/train_videomae.py

VideoMAE v2 の学習スクリプト。

**主要機能:**

- VideoMAEImageProcessor 初期化
- カスタムデータセット読み込み
- VideoMAEForVideoClassification 構築
- Trainer API 使用
- 自動チェックポイント保存
- TensorBoard 統合
- 混合精度学習（fp16）
- Gradient accumulation
- Early stopping

**学習フロー:**

1. 設定ファイル読み込み
2. データセット読み込み
3. モデル初期化（事前学習済み）
4. 最終層を num_classes に調整
5. 学習開始
6. 評価・チェックポイント保存
7. ベストモデル選択

**使用例:**

```bash
uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_gesture
```

### 10. scripts/inference_videomae.py

学習済みモデルでの推論。

**機能:**

- 単一動画分類
- バッチ推論（ディレクトリ）
- スライディングウィンドウ（長い動画）
- Web カメラリアルタイム推論
- 確率スコア表示
- 結果ファイル保存

**出力形式:**

```
動画: data/input_videos/test.mp4
予測: advance (98.5%)
確率分布:
  - advance: 98.5%
  - hold: 1.2%
  - release: 0.2%
  - reverse: 0.1%
時刻: 2025-10-21 10:30:45
```

**使用例:**

```bash
# 単一動画
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video data/input_videos/test.mp4

# バッチ推論
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video_dir data/input_videos \
  --output_dir results

# リアルタイム推論
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --realtime
```

### 11. scripts/evaluate_model.py

モデルの詳細評価。

**機能:**

- テストデータで評価
- 混同行列生成・可視化
- クラスごとの精度・再現率・F1
- 全体精度
- ROC 曲線（マルチクラス）
- 評価レポート保存

**使用例:**

```bash
uv run python scripts/evaluate_model.py \
  --model models/videomae_gesture/checkpoint-best \
  --test_csv data/training_dataset/test.csv \
  --output_dir results/evaluation
```

### 12. utils/video_utils.py

動画処理ユーティリティ。

**関数:**

- `read_video_av()`: PyAV で動画読み込み
- `read_video_opencv()`: OpenCV で動画読み込み
- `sample_frames_uniform()`: 均等フレームサンプリング
- `sample_frames_random()`: ランダムサンプリング
- `preprocess_video()`: 前処理パイプライン
- `get_video_info()`: メタデータ取得

### 13. utils/dataset_utils.py

データセット処理ユーティリティ。

**関数:**

- `load_csv_dataset()`: CSV 読み込み
- `parse_labelstudio_json()`: Label Studio JSON 解析
- `create_video_dataset()`: Hugging Face Dataset 作成
- `compute_class_weights()`: クラス重み計算（不均衡対策）
- `get_dataset_statistics()`: 統計情報

### 14. utils/metrics.py

評価指標計算。

**関数:**

- `compute_accuracy()`: 精度
- `compute_f1_scores()`: F1 スコア（マクロ・マイクロ）
- `compute_confusion_matrix()`: 混同行列
- `plot_confusion_matrix()`: 混同行列可視化
- `compute_classification_report()`: 詳細レポート

---

## 🚀 使用手順

### ステップ 1: プロジェクト作成

```bash
# 新規プロジェクトディレクトリを作成
mkdir videoMaeV2
cd videoMaeV2

# uvプロジェクトを初期化
uv init
```

### ステップ 2: 環境セットアップ

**重要**: すべてのパッケージインストールは `uv add` コマンドのみを使用してください。`pip` コマンドは使用禁止です。

```bash
# 必須パッケージをインストール
uv add transformers datasets accelerate evaluate
uv add torch torchvision
uv add av opencv-python pandas numpy pillow pyyaml tqdm scikit-learn matplotlib tensorboard

# インストール確認
uv pip list
```

**注意**: uv は自動的に仮想環境を管理します。すべてのコマンドは `uv run` を通じて実行してください。

### ステップ 3: ディレクトリ作成

```bash
mkdir -p data/{training_videos,training_dataset/clips,input_videos}
mkdir -p models results configs scripts utils
```

### ステップ 4: Label Studio でアノテーション

**注意**: Label Studio を使用する場合は、別途インストールが必要です。

```bash
# Label Studioをインストール（初回のみ）
uv add label-studio

# uv仮想環境でLabel Studioを起動
uv run label-studio

# ブラウザで以下の操作:
# 1. 動画をインポート
# 2. タイムラインラベルでアノテーション
# 3. CSV形式でエクスポート
```

### ステップ 5: データセット作成

```bash
# Label Studioデータを変換
uv run python scripts/process_labelstudio.py \
  --video data/training_videos/recording.mp4 \
  --csv annotations.csv \
  --output data/training_dataset

# データセット分割（train/val/test）
uv run python scripts/split_dataset.py \
  --input data/training_dataset/train.csv \
  --output data/training_dataset
```

### ステップ 6: 学習開始

```bash
# 学習実行（uv仮想環境で実行）
uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_gesture

# 別ターミナルでTensorBoard起動（uv仮想環境で実行）
cd videoMaeV2  # プロジェクトディレクトリに移動
uv run tensorboard --logdir models/videomae_gesture/runs
```

ブラウザで `http://localhost:6006` を開いて学習の進捗を監視。

**重要**: すべてのコマンドは必ず `uv run` を通じて実行してください。

### ステップ 7: 推論実行

```bash
# 単一動画推論
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video data/input_videos/test.mp4

# バッチ推論
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --video_dir data/input_videos \
  --output_dir results

# リアルタイム推論（Webカメラ）
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture/checkpoint-best \
  --realtime
```

### ステップ 8: モデル評価

```bash
uv run python scripts/evaluate_model.py \
  --model models/videomae_gesture/checkpoint-best \
  --test_csv data/training_dataset/test.csv \
  --output_dir results/evaluation
```

---

## 📊 期待されるパフォーマンス

RTX 6000 Ada (48GB)での目安:

| 項目                                  | 値       |
| ------------------------------------- | -------- |
| 学習時間（50 エポック、200 サンプル） | 2-3 時間 |
| 推論速度（1 クリップ）                | ~30ms    |
| バッチサイズ（学習）                  | 8-16     |
| バッチサイズ（推論）                  | 16-32    |
| メモリ使用量（学習）                  | ~16GB    |
| メモリ使用量（推論）                  | ~4GB     |
| 期待精度（4 クラス）                  | 90-95%   |

---

## 💡 重要な設計ポイント

### 1. モデル選定理由

**VideoMAE v2 Base**を選定：

- パラメータ数 87M（適度なサイズ）
- Kinetics-400 事前学習（ジェスチャー認識に最適）
- 精度と速度のバランス
- 24GB VRAM で余裕を持って学習可能

### 2. フレーム数の選択

**16 フレーム/クリップ**:

- VideoMAE 標準設定
- 2-5 秒の動画に適している
- 計算効率が良い
- 十分な時間的情報

### 3. データ拡張

学習時の拡張:

- ランダムクロップ
- 水平反転
- 色の変化（ColorJitter）
- ランダムスケール

### 4. 最適化戦略

- **Mixed precision (fp16)**: 高速化
- **Gradient accumulation**: 実質的なバッチサイズ増加
- **AdamW optimizer**: Transformer 向け
- **Cosine learning rate scheduler**: 安定した収束
- **Warmup**: 初期学習の安定化

---

## 📝 各 README ファイルの詳細内容

### README.md

- プロジェクト概要
- 主要機能
- クイックスタートガイド
- ワークフロー図
- ドキュメントへのリンク
- ライセンス情報

### README_SETUP.md

- 詳細な環境構築手順（uv は既にインストール済みを前提）
- `uv init` でのプロジェクト作成
- `uv add` による依存関係のインストール（`pip` 使用禁止）
- すべてのコマンドは `uv run` を通じて実行
- GPU セットアップ確認
- トラブルシューティング

### README_TRAINING.md

- データ収集のベストプラクティス
- Label Studio セットアップ
- アノテーション詳細
- データセット作成手順
- 学習パラメータ説明
- ハイパーパラメータチューニング
- TensorBoard 使用方法

### README_INFERENCE.md

- 推論の各種モード
- コマンドライン引数説明
- 結果の解釈方法
- パフォーマンス最適化
- バッチ処理のベストプラクティス

---

## ✅ 完成時の状態

このガイドを読んで実行すれば：

1. ✅ 完全な開発環境が構築される（uv ベース）
2. ✅ すべての必要なスクリプトが揃う
3. ✅ Label Studio からの完全なパイプライン
4. ✅ 学習・推論・評価がすべて可能（すべて `uv run` 経由）
5. ✅ 既存の SlowFast プロジェクトと独立
6. ✅ より高速・高精度なシステム
7. ✅ 包括的なドキュメント

**重要な原則:**

- ✅ パッケージインストールは `uv add` のみ使用
- ❌ `pip install` は使用禁止
- ✅ すべてのコマンドは `uv run` を通じて実行
- ✅ uv が自動的に仮想環境を管理

---

## 🔄 既存プロジェクトとの比較

| 項目           | SlowFast (既存) | VideoMAE v2 (新規) |
| -------------- | --------------- | ------------------ |
| フレームワーク | PySlowFast      | Hugging Face       |
| モデル         | SlowFast R50    | VideoMAE v2 Base   |
| フレーム数     | 32              | 16                 |
| 学習時間       | 3-4 時間        | 2-3 時間           |
| 推論速度       | ~50ms           | ~30ms              |
| メモリ使用     | ~20GB           | ~16GB              |
| 使いやすさ     | 中              | 高                 |
| エコシステム   | 限定的          | 豊富               |

---

## 🛠️ トラブルシューティング

### GPU 認識されない

```bash
# CUDA確認（uv仮想環境で実行）
uv run python -c "import torch; print(torch.cuda.is_available())"

# GPU情報確認
nvidia-smi
```

### メモリ不足エラー

`configs/videomae_config.yaml`でバッチサイズを調整:

```yaml
training:
  batch_size: 4 # 8から4に減らす
  gradient_accumulation_steps: 4 # 2から4に増やす
```

### 学習が進まない

- 学習率を調整: `5e-5` → `1e-5`
- ウォームアップを増やす: `warmup_ratio: 0.1` → `0.2`
- データ拡張を減らす

### 推論が遅い

- バッチサイズを増やす
- fp16 推論を有効化
- より小さいモデル（Small）を検討

---

## 📚 参考資料

- [VideoMAE v2 論文](https://arxiv.org/abs/2303.16727)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [VideoMAE Hugging Face](https://huggingface.co/docs/transformers/model_doc/videomae)
- [Label Studio 公式](https://labelstud.io/)

---

## 📄 ライセンス

このプロジェクトは MIT ライセンスの下で公開されています。

---

**作成日**: 2025-10-21  
**バージョン**: 1.0.0  
**対応 GPU**: NVIDIA RTX 6000 Ada, RTX A5500
