# Git コミット前チェックリスト

## ✅ 確認項目

### 1. ファイルサイズ

- [x] 総サイズ: **448KB**（41GB→ 削減完了）
- [x] ファイル数: **57 個**

### 2. 除外されているもの

- [x] 動画ファイル（3,902 本）: `*.mp4`, `*.avi`, `*.mov`
- [x] モデルファイル（34GB）: `models/`
- [x] 生成動画（7.3GB）: `data/generated_videos/`, `data/copy/`
- [x] クリップ動画: `data/*/clips/`
- [x] 評価結果: `results/`
- [x] ログファイル: `logs/`, `*.log`
- [x] キャッシュ: `__pycache__/`, `.cache/`

### 3. 含まれているもの

- [x] コード: `scripts/`, `utils/`, `main.py`
- [x] 設定ファイル: `configs/*.yaml`
- [x] ドキュメント: `README*.md`, `QUICKSTART_*.md`
- [x] プロジェクト設定: `pyproject.toml`, `uv.lock`
- [x] アノテーション: `data/training_videos/annotations.csv`
- [x] Git 設定: `.gitignore`, `.gitattributes`

## 🚀 コミット手順

```bash
# 1. 現在のディレクトリ確認
cd /home/ifl-admin/Desktop/repository/videoMaeV2

# 2. ファイルをステージング
git add .

# 3. ステージングされたファイルを確認
git status

# 4. 初回コミット
git commit -m "Initial commit: VideoMAE v2 ジェスチャー認識プロジェクト

- 9クラス対応（backward, forward, down, up, left, right, grab, release, none）
- 実撮影動画 + AI生成動画の統合学習
- Fine-Tuning最適化設定
- 過学習防止機能（label smoothing, dropout, weight decay）
- 時間的データ拡張（temporal shift）
- 包括的なドキュメント"

# 5. コミット履歴確認
git log --oneline

# 6. ブランチ確認
git branch
```

## 📤 次のステップ（オプション）

### GitHub/GitLab へプッシュする場合

```bash
# 1. リモートリポジトリを追加
git remote add origin https://github.com/yourusername/videoMaeV2.git

# 2. ブランチ名を確認・変更
git branch -M main

# 3. プッシュ
git push -u origin main
```

### タグを付ける場合

```bash
# バージョンタグ
git tag -a v1.0.0 -m "Version 1.0.0: 9クラス対応初版"
git push origin v1.0.0
```

## 📊 コミット後の確認

```bash
# リポジトリサイズ確認
du -sh .git

# 含まれるファイル一覧
git ls-files

# 除外されているファイル確認
git status --ignored | head -20
```

## ⚠️ 注意事項

1. **annotations.csv の保護**

   - このファイルは含まれますが、個人情報が含まれる場合は注意

2. **シークレット情報**

   - `.env`ファイルや認証情報は絶対に含めない
   - 既にコミットした場合は`git filter-branch`で削除

3. **大きいファイルの誤コミット**

   - コミット前に必ず`git status`で確認
   - 誤コミット時は`git rm --cached`で削除

4. **チーム開発時**
   - プルリクエストを活用
   - コミットメッセージは明確に
   - ブランチ戦略を決める

## 🎯 推奨されるコミットメッセージ形式

```
<type>: <subject>

<body>

<footer>
```

### Type（種類）

- `feat`: 新機能
- `fix`: バグ修正
- `docs`: ドキュメント変更
- `style`: コードスタイル変更
- `refactor`: リファクタリング
- `test`: テスト追加
- `chore`: 雑務（ビルド、設定など）

### 例

```
feat: 9クラス対応の実装

- クラス数を8→9に拡張（noneクラス追加）
- データセット再構築
- label_id不一致の修正

Closes #123
```

## 📚 参考

- [GIT_SETUP.md](./GIT_SETUP.md) - 詳細な Git セットアップガイド
- [README.md](./README.md) - プロジェクト概要
