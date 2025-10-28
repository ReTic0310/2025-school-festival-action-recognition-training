# VideoMAE v2 セットアップガイド

このガイドでは、VideoMAE v2 ジェスチャー認識プロジェクトの詳細なセットアップ手順を説明します。

## 📋 前提条件

以下がインストール済みであることを確認してください：

- ✅ uv（Python パッケージマネージャー）
- ✅ NVIDIA GPU（RTX 6000 Ada / RTX A5500 推奨）
- ✅ NVIDIA ドライバ
- ✅ CUDA Toolkit（11.8 以降推奨）

## 🔍 環境確認

### GPU と CUDA の確認

```bash
# GPUが認識されているか確認
nvidia-smi

# CUDAバージョン確認
nvcc --version
```

### uv の確認

```bash
# uvがインストールされているか確認
uv --version
```

## 🚀 プロジェクトセットアップ

### ステップ 1: プロジェクト初期化

現在のディレクトリがプロジェクトルート（videoMaeV2）であることを確認してください。

```bash
# プロジェクトディレクトリに移動
cd /home/ifl-admin/Desktop/repository/videoMaeV2

# uvプロジェクトを初期化（既に実行済みの場合はスキップ）
uv init
```

### ステップ 2: ディレクトリ構造作成

```bash
# 必要なディレクトリを作成
mkdir -p data/training_videos
mkdir -p data/training_dataset/clips
mkdir -p data/input_videos
mkdir -p models
mkdir -p results
mkdir -p configs
mkdir -p scripts
mkdir -p utils
```

### ステップ 3: 依存関係のインストール

**重要**: すべてのパッケージインストールは`uv add`コマンドのみを使用してください。`pip install`は使用禁止です。

```bash
# コアライブラリのインストール
uv add transformers datasets accelerate evaluate

# PyTorchとtorchvision
uv add torch torchvision

# 動画処理とユーティリティ
uv add av opencv-python pandas numpy pillow pyyaml tqdm scikit-learn matplotlib tensorboard

# Label Studio（アノテーション用、オプション）
uv add label-studio
```

### ステップ 4: インストール確認

```bash
# インストールされたパッケージの確認
uv pip list

# PyTorchとCUDAの確認
uv run python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}')"

# GPU情報の確認
uv run python -c "import torch; print(f'GPU count: {torch.cuda.device_count()}'); [print(f'GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"
```

期待される出力例：

```
PyTorch: 2.x.x
CUDA available: True
CUDA version: 11.8
GPU count: 1
GPU 0: NVIDIA RTX 6000 Ada Generation
```

## 📝 設定ファイルの作成

### pyproject.toml

uv が自動的に`pyproject.toml`を管理しますが、必要に応じて手動で編集できます：

```toml
[project]
name = "videomae-v2"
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

### configs/videomae_config.yaml

設定ファイルは既に作成されているはずですが、内容を確認してください。

## 🎯 次のステップ

環境構築が完了したら、以下の手順に進んでください：

1. **データ準備**: [README_TRAINING.md](README_TRAINING.md)を参照
2. **学習実行**: 学習スクリプトの実行方法を確認
3. **推論実行**: [README_INFERENCE.md](README_INFERENCE.md)を参照

## 🛠️ トラブルシューティング

### 問題 1: CUDA が利用できない

**症状**: `torch.cuda.is_available()`が`False`を返す

**解決策**:

```bash
# CUDAツールキットのインストール確認
nvcc --version

# NVIDIAドライバの確認
nvidia-smi

# PyTorchを再インストール（CUDA対応版）
uv remove torch torchvision
uv add torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 問題 2: パッケージのインストールに失敗

**症状**: `uv add`コマンドでエラーが発生

**解決策**:

```bash
# uvを最新版に更新
curl -LsSf https://astral.sh/uv/install.sh | sh

# キャッシュをクリア
uv cache clean

# 再度インストール
uv add <package-name>
```

### 問題 3: メモリ不足エラー

**症状**: 学習時に`CUDA out of memory`エラー

**解決策**:

- `configs/videomae_config.yaml`でバッチサイズを減らす
- `gradient_accumulation_steps`を増やす
- より小さいモデルを使用

### 問題 4: Label Studio が起動しない

**症状**: `uv run label-studio`でエラー

**解決策**:

```bash
# Label Studioを再インストール
uv remove label-studio
uv add label-studio

# 別のポートで起動
uv run label-studio start --port 8081
```

## 💡 ベストプラクティス

### uv の使用方法

1. **パッケージのインストール**: 必ず`uv add`を使用

   ```bash
   uv add package-name
   ```

2. **スクリプトの実行**: 必ず`uv run`を使用

   ```bash
   uv run python scripts/train_videomae.py
   ```

3. **パッケージの削除**: `uv remove`を使用

   ```bash
   uv remove package-name
   ```

4. **仮想環境**: uv が自動管理するため、手動で`venv`を作成する必要なし

### GPU 使用の最適化

1. **混合精度学習**: `fp16: true`を設定（速度向上）
2. **バッチサイズ**: GPU メモリに応じて調整
3. **Gradient Accumulation**: 実質的なバッチサイズを増やす
4. **DataLoader**: `num_workers`を調整して CPU 並列処理を最適化

## 📚 参考コマンド集

```bash
# プロジェクト情報の確認
uv pip list

# 特定のパッケージのバージョン確認
uv pip show transformers

# 依存関係ツリーの表示
uv pip tree

# すべての依存関係を更新
uv sync

# GPUメモリ使用状況の監視（別ターミナルで）
watch -n 1 nvidia-smi
```

## ✅ セットアップ完了チェックリスト

- [ ] uv がインストールされている
- [ ] GPU が認識されている
- [ ] CUDA が利用可能
- [ ] プロジェクトディレクトリが作成されている
- [ ] すべての依存関係がインストールされている
- [ ] PyTorch で CUDA が利用可能
- [ ] 設定ファイルが作成されている

すべてチェックが完了したら、次は[README_TRAINING.md](README_TRAINING.md)に進んでください。

---

**作成日**: 2025-10-21  
**更新日**: 2025-10-21  
**対応環境**: Ubuntu 20.04+, CUDA 11.8+, uv 0.1.0+
