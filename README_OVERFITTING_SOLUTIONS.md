# 過学習問題の原因と改善策

## 📋 目次

1. [問題の原因](#問題の原因)
2. [すぐに試せる改善策](#すぐに試せる改善策)
3. [中長期的な改善策](#中長期的な改善策)
4. [実行手順](#実行手順)

---

## 🔍 問題の原因

### 現状の問題

- **テスト精度**: 100% （異常に高い）
- **到達エポック**: 5.6 （早すぎる）
- **信頼度スコア**: 99.96% （極端に高い）
- **結論**: モデルがデータを記憶している（過学習）

### 根本原因

#### 1. データセットサイズの問題

```
現在: 合計200サンプル（各クラス50）
推奨: 合計800+サンプル（各クラス200+）
理想: 合計4000+サンプル（各クラス1000+）
```

#### 2. データの多様性不足

```
撮影日: 1日のみ（2025-10-20）
時間帯: 15:14〜15:35の20分間のみ
場所: 1箇所のみ
背景: 同じ
照明: 同じ
人物: おそらく1人、同じ服装
```

#### 3. データリーク

```
同じ動画から切り出した連続クリップが
訓練・検証・テストに分散している
→ 似た映像が混在し、簡単に予測できる
```

#### 4. モデルが学習している可能性のある特徴

- ✅ ジェスチャーの動き（期待される）
- ❌ 撮影時刻による照明の違い
- ❌ 背景のパターン
- ❌ 人物の服装・髪型
- ❌ カメラのノイズパターン

---

## 🚀 すぐに試せる改善策

### 方法 1: 過学習対策設定で再学習（10 分）

より強力なデータ拡張と正則化を使用：

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2

# 既存モデルを削除
rm -rf models/videomae_gesture/

# 過学習対策設定で学習
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0

uv run python scripts/train_videomae.py \
  --config configs/videomae_config_antioverfitting.yaml \
  --output_dir models/videomae_gesture_v2
```

**期待される効果**:

- データ拡張強化により、視覚的多様性が増加
- 正則化強化により、過度な記憶を抑制
- ⚠️ 限界: 根本的な問題（データの多様性不足）は解決しない

---

### 方法 2: 動画単位での分割（30 分）

データリークを防ぐため、動画ファイル単位で分割：

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate

# 動画単位で分割
uv run python scripts/split_dataset_by_video.py \
  --train_videos 0 1 \
  --val_videos 2 \
  --test_videos 3

# 元のCSVをバックアップ
mv data/training_dataset/train.csv data/training_dataset/train_original.csv
mv data/training_dataset/val.csv data/training_dataset/val_original.csv
mv data/training_dataset/test.csv data/training_dataset/test_original.csv

# 新しいCSVを適用
cp data/training_dataset/train_by_video.csv data/training_dataset/train.csv
cp data/training_dataset/val_by_video.csv data/training_dataset/val.csv
cp data/training_dataset/test_by_video.csv data/training_dataset/test.csv

# 再学習
rm -rf models/videomae_gesture/
export CUDA_VISIBLE_DEVICES=0

uv run python scripts/train_videomae.py \
  --config configs/videomae_config.yaml \
  --output_dir models/videomae_gesture_v3
```

**期待される効果**:

- 連続フレームのリークを防止
- より現実的な評価
- ⚠️ 限界: 動画が 4 つしかないため、効果は限定的

---

### 方法 3: 新規環境でのテスト（推奨）

完全に異なる環境で撮影した動画でテスト：

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate

# 新しい動画で推論
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture \
  --video /path/to/new_video.mp4 \
  --output_dir results/reality_check
```

**条件**:

- ✅ 異なる日に撮影
- ✅ 異なる場所
- ✅ 異なる時間帯
- ✅ 異なる人物（または異なる服装）

**予測される結果**:

- 現在のモデル: 30-50%程度に低下
- これが真の性能

---

## 🎯 中長期的な改善策

### 最重要: 多様な環境でのデータ収集

#### 撮影計画

| 項目                  | 現在        | 目標（最低）     | 目標（推奨）    |
| --------------------- | ----------- | ---------------- | --------------- |
| **撮影日数**          | 1 日        | 3 日以上         | 1 週間          |
| **時間帯**            | 15 時台のみ | 午前・午後・夕方 | 朝・昼・夕・夜  |
| **場所**              | 1 箇所      | 屋内 2 + 屋外 1  | 屋内 3 + 屋外 2 |
| **人物**              | 1 人？      | 2-3 人           | 5 人以上        |
| **サンプル数/クラス** | 50          | 200              | 500-1000        |

#### A. 時間的多様性

```
目的: 照明条件の多様性

撮影スケジュール:
- 午前（9-11時）: 明るい自然光
- 午後（13-15時）: 強い光
- 夕方（17-19時）: 暗めの光
- ※可能なら異なる日に撮影
```

#### B. 空間的多様性

```
目的: 背景の多様性

撮影場所:
- 屋内1: 明るい部屋（白い壁）
- 屋内2: 暗い部屋（暗い壁）
- 屋外: 自然光、建物背景
```

#### C. 人物の多様性

```
目的: 人物への過学習を防ぐ

撮影者:
- 異なる人物: 最低2-3人
- 異なる服装: 同じ人でも服を変える
- 異なる体格・動作速度
```

#### D. カメラの多様性

```
目的: カメラ設定への依存を防ぐ

撮影条件:
- 角度: 正面、斜め30度、斜め60度、横
- 距離: 近接（1m）、中距離（2-3m）、遠距離（5m）
- 解像度: 可能なら異なる解像度
```

---

## 📝 実行手順

### ステップ 1: すぐに試す（今日）

```bash
# 1. 過学習対策設定で再学習
cd /home/ifl-admin/Desktop/repository/videoMaeV2
rm -rf models/videomae_gesture/
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0

uv run python scripts/train_videomae.py \
  --config configs/videomae_config_antioverfitting.yaml \
  --output_dir models/videomae_gesture_anti_overfit

# 2. 評価
uv run python scripts/evaluate_model.py \
  --model models/videomae_gesture_anti_overfit \
  --test_csv data/training_dataset/test.csv \
  --output_dir results/evaluation_anti_overfit

# 3. グラフ確認
xdg-open results/evaluation_anti_overfit/training_analysis.png
```

### ステップ 2: データ分割を改善（今日〜明日）

```bash
# 動画単位での分割を試す
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate

uv run python scripts/split_dataset_by_video.py

# 指示に従ってCSVを入れ替えて再学習
```

### ステップ 3: 新規データでテスト（できるだけ早く）

```bash
# 完全に異なる環境で短い動画を撮影して試す
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture \
  --video /path/to/new_video.mp4 \
  --output_dir results/new_environment_test
```

### ステップ 4: データ収集計画（1 週間〜1 ヶ月）

```
週1: 撮影計画を立てる
  - 撮影場所の選定
  - 協力者の確保
  - 撮影スケジュールの作成

週2-3: 追加撮影
  - 各クラス100サンプル追加を目標
  - 異なる条件で撮影

週4: 再学習と評価
  - データセットを統合
  - 再学習
  - 性能を比較
```

---

## 🎯 期待される結果

### 現在のモデル

```
テスト精度: 100%
新環境精度: 30-50%（予測）
→ 実用不可
```

### 改善後のモデル（設定調整のみ）

```
テスト精度: 95-100%
新環境精度: 40-60%（予測）
→ まだ不十分
```

### 改善後のモデル（データ収集後）

```
テスト精度: 85-95%
新環境精度: 70-85%（目標）
→ 実用レベル
```

---

## ❓ よくある質問

### Q1: なぜ 100%が悪いのですか？

A: 100%は通常、モデルがデータを「理解」ではなく「記憶」していることを示します。新しい環境では機能しません。

### Q2: 設定を変えるだけで改善しますか？

A: 部分的には改善しますが、根本的な解決にはなりません。最も効果的なのはデータ収集です。

### Q3: どのくらいデータが必要ですか？

A: 最低でも各クラス 200 サンプル、理想的には 500-1000 サンプルです。

### Q4: 同じ人物で撮影してもいいですか？

A: はい、ただし異なる服装、異なる場所、異なる時間で撮影してください。

### Q5: データ拡張だけで十分ですか？

A: いいえ。データ拡張は補助的な手段です。多様な実データが最も重要です。

---

## 📞 次のステップ

1. **今すぐ**: 過学習対策設定で再学習
2. **今日中**: 新規環境でのテストを実施
3. **1 週間以内**: 追加データの撮影計画を立てる
4. **1 ヶ月以内**: データ収集と再学習

質問がある場合は、遠慮なく聞いてください！
