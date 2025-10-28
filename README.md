# VideoMAE v2 ジェスチャー認識システム

VideoMAE v2 を使用した高精度ジェスチャー認識システムです。Label Studio でのアノテーションから学習、推論まで完全なパイプラインを提供します。

## 🚀 主要機能

- **最新技術**: VideoMAE v2 Base（Kinetics-400 事前学習）
- **簡単なアノテーション**: Label Studio との完全統合
- **高速学習**: 混合精度学習、Gradient Accumulation
- **柔軟な推論**: 単一動画、バッチ、リアルタイム（Web カメラ）対応
- **詳細な評価**: 混同行列、クラス別精度、ROC 曲線
- **生成動画統合**: AI 生成動画を学習データとして活用（NEW!）
- **モダンな開発環境**: uv によるパッケージ管理

## 📋 クイックスタート

### 1. 依存関係のインストール

```bash
# 必須パッケージをインストール
uv add transformers datasets accelerate evaluate
uv add torch torchvision
uv add av opencv-python pandas numpy pillow pyyaml tqdm scikit-learn matplotlib tensorboard

# Label Studio（オプション）
uv add label-studio
```

### 2. データ準備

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

### 3. 学習

```bash
# 学習実行
uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_gesture

# 別ターミナルでTensorBoard起動
uv run tensorboard --logdir models/videomae_gesture/runs
```

### 4. 推論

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

### 5. 評価

```bash
uv run python scripts/evaluate_model.py \
  --model models/videomae_gesture/checkpoint-best \
  --test_csv data/training_dataset/test.csv \
  --output_dir results/evaluation
```

## 📂 プロジェクト構造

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

## 🎯 ワークフロー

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
6. モデル評価（evaluate_model.py）
   ↓
7. 推論実行（inference_videomae.py）
```

## 📖 詳細ドキュメント

### 基本ガイド

- **[README_SETUP.md](README_SETUP.md)**: 環境構築の詳細手順
- **[README_TRAINING.md](README_TRAINING.md)**: データ収集と学習の詳細
- **[README_INFERENCE.md](README_INFERENCE.md)**: 推論と評価の詳細

### 高度な機能

- **[README_GENERATED_VIDEOS.md](README_GENERATED_VIDEOS.md)**: AI 生成動画の統合ガイド 🆕
- **[QUICKSTART_GENERATED_VIDEOS.md](QUICKSTART_GENERATED_VIDEOS.md)**: 生成動画クイックスタート 🆕
- **[README_OVERFITTING_SOLUTIONS.md](README_OVERFITTING_SOLUTIONS.md)**: 過学習対策

## 💡 技術スタック

- **モデル**: VideoMAE v2 Base (87M parameters)
- **事前学習**: Kinetics-400
- **フレームワーク**: Hugging Face Transformers
- **GPU**: NVIDIA RTX 6000 Ada (48GB) / RTX A5500 (24GB)
- **パッケージ管理**: uv
- **アノテーション**: Label Studio

## 📊 期待されるパフォーマンス

| 項目                                  | 値       |
| ------------------------------------- | -------- |
| 学習時間（50 エポック、200 サンプル） | 2-3 時間 |
| 推論速度（1 クリップ）                | ~30ms    |
| バッチサイズ（学習）                  | 8-16     |
| メモリ使用量（学習）                  | ~16GB    |
| 期待精度（4 クラス）                  | 90-95%   |

## 🛠️ トラブルシューティング

### GPU 認識されない

```bash
# CUDA確認
uv run python -c "import torch; print(torch.cuda.is_available())"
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

### 推論が遅い

- バッチサイズを増やす
- fp16 推論を有効化

## 📚 参考資料

- [VideoMAE v2 論文](https://arxiv.org/abs/2303.16727)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [VideoMAE Hugging Face](https://huggingface.co/docs/transformers/model_doc/videomae)
- [Label Studio 公式](https://labelstud.io/)

## 📄 ライセンス

このプロジェクトは MIT ライセンスの下で公開されています。

---

**作成日**: 2025-10-21  
**バージョン**: 1.0.0  
**対応 GPU**: NVIDIA RTX 6000 Ada, RTX A5500
