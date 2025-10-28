# Git セットアップガイド

このドキュメントは、VideoMAE v2 プロジェクトを Git で管理する際のガイドです。

## 📊 プロジェクトサイズ

- **総データサイズ**: 約 41GB+
  - `data/`: 7.3GB（動画 3,902 本）
  - `models/`: 34GB（学習済みモデル）
- **動画ファイル除外後**: 数 MB 程度（コードと設定のみ）

## 🚫 除外されるファイル

`.gitignore`により、以下は**自動的に除外**されます：

### 1. 重いデータ（必須除外）

- ✅ 全ての動画ファイル（`*.mp4`, `*.avi`, `*.mov`など）
- ✅ 学習済みモデル（`models/`ディレクトリ）
- ✅ 生成動画（`data/generated_videos/`）
- ✅ 実撮影動画（`data/training_videos/*.mp4`）
- ✅ クリップ動画（`data/*/clips/`）

### 2. キャッシュとログ

- ✅ Python キャッシュ（`__pycache__/`）
- ✅ ログファイル（`logs/`, `*.log`）
- ✅ TensorBoard（`runs/`）
- ✅ Hugging Face キャッシュ（`.cache/`）

### 3. 環境依存

- ✅ 仮想環境（`.venv/`）
- ✅ IDE 設定（`.vscode/`, `.idea/`）
- ✅ OS ファイル（`.DS_Store`など）

### 4. 結果ファイル

- ✅ 評価結果（`results/`）
- ✅ CSV ファイル（データセット構成）
  - **例外**: `data/training_videos/annotations.csv`は含める

## ✅ 含まれるファイル

以下のファイルは**Git に含まれます**：

### 1. コード

- ✅ Python スクリプト（`scripts/`, `utils/`）
- ✅ メインファイル（`main.py`）

### 2. 設定ファイル

- ✅ YAML 設定（`configs/*.yaml`）
- ✅ プロジェクト設定（`pyproject.toml`）

### 3. ドキュメント

- ✅ README ファイル（`README*.md`）
- ✅ クイックスタート（`QUICKSTART_*.md`）
- ✅ ガイド（`docs/`）

### 4. アノテーション

- ✅ `data/training_videos/annotations.csv`

## 🔧 初回セットアップ

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2

# 1. Git初期化（既に完了している場合はスキップ）
# git init

# 2. ユーザー情報設定（必要に応じて）
git config user.name "Your Name"
git config user.email "your.email@example.com"

# 3. ファイルをステージング
git add .

# 4. 初回コミット
git commit -m "Initial commit: VideoMAE v2 gesture recognition project"
```

## 📤 リモートリポジトリへのプッシュ

### GitHub/GitLab の場合

```bash
# 1. リモートリポジトリを追加
git remote add origin https://github.com/yourusername/videoMaeV2.git

# 2. プッシュ
git branch -M main
git push -u origin main
```

## 🔍 コミット前の確認

```bash
# ステージングされるファイルを確認
git status

# 除外されているファイルを確認
git status --ignored

# 差分を確認
git diff --cached
```

## ⚠️ 重要な注意事項

### 1. annotations.csv の取り扱い

`data/training_videos/annotations.csv`は**含まれます**。
このファイルには動画のラベル情報が含まれますが、動画自体は含まれません。

### 2. 大きいファイルの誤コミット防止

もし誤って大きいファイルをコミットした場合：

```bash
# 最新コミットから削除（まだpushしていない場合）
git rm --cached models/large_model.pth
git commit --amend

# 履歴から完全削除（既にpushした場合）
# git filter-branch または BFG Repo-Cleaner を使用
```

### 3. Git LFS（将来的に）

将来、サンプルモデルを共有したい場合は Git LFS を使用：

```bash
git lfs install
git lfs track "*.pth"
git lfs track "*.safetensors"
git add .gitattributes
git commit -m "Add Git LFS tracking"
```

## 📁 推奨リポジトリ構成

```
videoMaeV2/
├── .gitignore           ✅ 重いファイルを除外
├── .gitattributes       ✅ 改行コード統一
├── configs/             ✅ 設定ファイル
├── scripts/             ✅ 学習・推論スクリプト
├── utils/               ✅ ユーティリティ
├── docs/                ✅ ドキュメント
├── README.md            ✅ プロジェクト説明
├── pyproject.toml       ✅ パッケージ設定
├── data/
│   └── training_videos/
│       └── annotations.csv  ✅ アノテーションのみ
├── models/              ❌ 除外（学習済みモデル）
├── results/             ❌ 除外（評価結果）
└── logs/                ❌ 除外（ログ）
```

## 🎯 チーム開発での推奨事項

1. **ブランチ戦略**: Git Flow またはシンプルな feature/main ブランチ
2. **コミットメッセージ**: 明確な説明（日本語 OK）
3. **プルリクエスト**: 機能追加時はレビュー
4. **データ共有**: 動画データは別途共有（Google Drive、S3 など）

## 🔄 継続的な運用

```bash
# 変更をコミット
git add .
git commit -m "機能追加: 9クラス対応"

# リモートと同期
git pull origin main
git push origin main
```

## 📞 トラブルシューティング

### 問題: 大きいファイルがステージングされる

```bash
# 確認
git status | grep -E "(\.mp4|\.pth|models/)"

# 除外
git rm --cached path/to/large/file
```

### 問題: .gitignore が効かない

```bash
# キャッシュをクリア
git rm -r --cached .
git add .
git commit -m "Update .gitignore"
```

## 📚 参考リンク

- [Git 公式ドキュメント](https://git-scm.com/doc)
- [GitHub Docs](https://docs.github.com/)
- [Git LFS](https://git-lfs.github.com/)
