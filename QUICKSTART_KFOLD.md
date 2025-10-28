# 🔄 k-fold Cross-Validation - クイックスタート

## 📊 k-fold 検証とは？

### 通常の学習 vs k-fold 検証

```
【通常の学習】
全データ(200) → 訓練(140) + 検証(30) + テスト(30)
                    ↓
                1回だけ学習
                    ↓
                テスト精度: 100%

問題: データが少ない場合、評価が不安定

【k-fold検証 (k=4)】
全データ(200) → 4つに分割
                    ↓
    Fold 1: [Test][Train][Train][Train] → 精度: X%
    Fold 2: [Train][Test][Train][Train] → 精度: Y%
    Fold 3: [Train][Train][Test][Train] → 精度: Z%
    Fold 4: [Train][Train][Train][Test] → 精度: W%
                    ↓
            平均精度: (X+Y+Z+W)/4
            標準偏差: σ

メリット: より信頼性の高い評価
```

---

## 🎯 なぜ k-fold 検証が必要なのか？

### あなたのデータセットの問題

```
✅ 合計200サンプル（極端に少なくはない）
❌ 全て同じ環境（同じ日・場所・時間）
❌ テスト精度100%（異常に高い）

→ 通常の分割では正しく評価できない
→ k-fold検証でより正確な評価が可能
```

### 期待される効果

| 評価方法         | テスト精度   | 信頼性             |
| ---------------- | ------------ | ------------------ |
| **通常の分割**   | 100%         | 低い（1 回のみ）   |
| **k-fold (k=4)** | 平均 85-100% | 高い（4 回の平均） |

**重要**: k-fold 検証は**評価を正確にする**ためのもので、**過学習を防ぐ**ものではありません。

---

## 🚀 実行方法

### ステップ 1: 仮想環境をアクティベート

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
```

### ステップ 2: k-fold 検証を実行

```bash
# デフォルト設定（4-fold）
uv run python scripts/train_kfold.py
```

#### オプション指定

```bash
# Fold数を変更（例: 3-fold）
uv run python scripts/train_kfold.py --n_splits 3

# Fine-Tuning設定で実行
uv run python scripts/train_kfold.py \
  --config configs/videomae_config_finetuning.yaml \
  --n_splits 4 \
  --output_dir models/kfold_cv_ft

# 完全版（全オプション指定）
uv run python scripts/train_kfold.py \
  --config configs/videomae_config_finetuning.yaml \
  --dataset_dir data/training_dataset \
  --n_splits 4 \
  --output_dir models/kfold_cv
```

---

## ⏱️ 実行時間

| Fold 数    | 推定時間    | 説明                  |
| ---------- | ----------- | --------------------- |
| **3-fold** | 約 8-12 分  | 3 回学習（各 2-4 分） |
| **4-fold** | 約 10-16 分 | 4 回学習（各 2-4 分） |
| **5-fold** | 約 12-20 分 | 5 回学習（各 2-4 分） |

**注意**: エポック数 8、バッチサイズ 8 の場合の推定

---

## 📊 結果の確認

### 実行中のログ

```
======================================================================
k-fold Cross-Validation Setup (k=4)
======================================================================

📊 データセット情報:
  合計サンプル数: 200

📹 動画グループごとのサンプル数:
  動画グループ0: 52 サンプル
  動画グループ1: 48 サンプル
  動画グループ2: 52 サンプル
  動画グループ3: 48 サンプル

✅ Fold 1:
  訓練: 100 サンプル (動画グループ: [1, 2, 3])
  検証: 48 サンプル (動画グループ: [1])
  テスト: 52 サンプル (動画グループ: [0])

... (各Foldで繰り返し)
```

### 最終結果

```
======================================================================
k-fold Cross-Validation Results Summary
======================================================================

📊 Fold別の結果:
   fold  accuracy  f1_macro  f1_micro  f1_weighted
      1    0.9615    0.9600    0.9615       0.9612
      2    0.9583    0.9570    0.9583       0.9580
      3    0.9808    0.9800    0.9808       0.9805
      4    0.9167    0.9150    0.9167       0.9160

📈 統計サマリー:
指標                  平均          標準偏差       最小          最大
----------------------------------------------------------------------
accuracy            0.9543      0.0245      0.9167      0.9808
f1_macro            0.9530      0.0250      0.9150      0.9800

🔍 結果の解釈:
  • 標準偏差が小さい (0.0245) → 安定した性能
  • 平均精度が高い (0.9543) → 過学習の可能性
```

### ファイル構造

```
models/kfold_cv/
├── fold_1/
│   ├── data/
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
│   ├── model/
│   │   ├── checkpoint-50/
│   │   ├── config.json
│   │   └── model.safetensors
│   └── evaluation/
│       ├── evaluation_report.txt
│       ├── confusion_matrix.png
│       └── evaluation_results.json
├── fold_2/
│   └── ...
├── fold_3/
│   └── ...
├── fold_4/
│   └── ...
└── kfold_summary.json  ← 重要！全体のサマリー
```

### サマリーファイルの確認

```bash
cat models/kfold_cv/kfold_summary.json
```

出力例：

```json
{
  "n_folds": 4,
  "fold_results": [
    { "fold": 1, "accuracy": 0.9615, "f1_macro": 0.96 },
    { "fold": 2, "accuracy": 0.9583, "f1_macro": 0.957 },
    { "fold": 3, "accuracy": 0.9808, "f1_macro": 0.98 },
    { "fold": 4, "accuracy": 0.9167, "f1_macro": 0.915 }
  ],
  "statistics": {
    "accuracy": {
      "mean": 0.9543,
      "std": 0.0245,
      "min": 0.9167,
      "max": 0.9808
    }
  }
}
```

---

## 🔍 結果の解釈

### ケース 1: 標準偏差が小さい（< 0.05）

```
平均精度: 95.4%
標準偏差: 2.5%

解釈: モデルは安定している
→ データ間の違いが小さい
→ 過学習している可能性が高い
```

### ケース 2: 標準偏差が大きい（> 0.10）

```
平均精度: 75.0%
標準偏差: 15.0%

解釈: Foldによって性能が大きく変動
→ データの多様性が不足
→ または特定のfoldが難しい
```

### ケース 3: 健全な結果

```
平均精度: 80-85%
標準偏差: 5-8%

解釈: 適度な性能と安定性
→ 健全な学習ができている
→ 実用的なモデル
```

---

## 📊 通常の学習との比較

### 実験: 同じデータで比較

```bash
# 1. 通常の学習
uv run python scripts/train_videomae.py \
  --config configs/videomae_config_finetuning.yaml \
  --output_dir models/normal_train

# 2. k-fold検証
uv run python scripts/train_kfold.py \
  --config configs/videomae_config_finetuning.yaml \
  --n_splits 4 \
  --output_dir models/kfold_cv
```

### 期待される結果

| 方法              | テスト精度 | 信頼性 | 過学習の検出 |
| ----------------- | ---------- | ------ | ------------ |
| **通常の学習**    | 100%       | 低     | 困難         |
| **k-fold (平均)** | 90-95%     | 高     | 容易         |

**重要**: k-fold の平均精度が通常より低い場合、それは**良いこと**です。より正確な評価ができている証拠です。

---

## 💡 k-fold 検証でわかること

### 1. モデルの安定性

```python
if 標準偏差 < 0.05:
    print("モデルは安定している")
    print("でも、データが簡単すぎる可能性")
elif 標準偏差 > 0.10:
    print("モデルが不安定")
    print("データの多様性が不足")
```

### 2. 過学習の程度

```python
if 全foldで95%以上:
    print("明らかに過学習")
    print("データが簡単すぎる")
elif 平均80-90%:
    print("健全な学習")
elif 平均 < 70%:
    print("学習不足またはデータが難しい")
```

### 3. データの問題点

```python
if 特定のfoldだけ精度が低い:
    print("そのfoldのデータに問題がある")
    print("例: 特定の動画が難しい")
```

---

## ⚠️ 重要な注意点

### k-fold 検証は万能ではない

```
✅ できること:
  • より正確な性能評価
  • モデルの安定性確認
  • 過学習の検出

❌ できないこと:
  • 過学習を防ぐ
  • データの多様性を増やす
  • 新環境での性能保証
```

### あなたのデータセットの場合

```
データ: 全て同じ環境（同じ日・場所・時間）

予測される結果:
  • 全foldで90-100%の精度
  • 標準偏差が小さい（< 0.05）
  • でも新環境では30-50%に低下

結論: k-fold検証でも根本的な問題は解決しない
```

---

## 🎯 次のステップ

### ステップ 1: k-fold 検証を実行

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0

uv run python scripts/train_kfold.py \
  --config configs/videomae_config_finetuning.yaml \
  --n_splits 4
```

### ステップ 2: 結果を確認

```bash
# サマリーを表示
cat models/kfold_cv/kfold_summary.json

# 各foldの詳細レポートを確認
cat models/kfold_cv/fold_1/evaluation/evaluation_report.txt
cat models/kfold_cv/fold_2/evaluation/evaluation_report.txt
cat models/kfold_cv/fold_3/evaluation/evaluation_report.txt
cat models/kfold_cv/fold_4/evaluation/evaluation_report.txt
```

### ステップ 3: 結果を解釈

```python
# 期待される結果（現在のデータセット）
平均精度: 90-100%  → 過学習の証拠
標準偏差: < 5%     → データが簡単すぎる

# 理想的な結果（多様なデータ）
平均精度: 80-85%   → 健全な学習
標準偏差: 5-8%     → 適度なばらつき
```

### ステップ 4: データ収集の計画

k-fold 検証の結果を踏まえて、データ収集の優先度を決定：

```
If 全fold > 95%:
    → 多様なデータ収集が最優先

If 標準偏差 > 10%:
    → 特定のfoldを分析し、難しいケースを特定

If 平均 < 70%:
    → モデル設定を見直す（エポック数など）
```

---

## 📝 トラブルシューティング

### Q1: エラー「CSV ファイルが見つかりません」

```bash
# 元のCSVファイルが存在するか確認
ls data/training_dataset/*.csv

# パスを指定
uv run python scripts/train_kfold.py \
  --dataset_dir data/training_dataset
```

### Q2: メモリ不足エラー

```bash
# バッチサイズを減らす
# configs/videomae_config_finetuning.yaml を編集
batch_size: 4  # 8 → 4 に変更
```

### Q3: 実行時間が長すぎる

```bash
# Fold数を減らす
uv run python scripts/train_kfold.py --n_splits 3

# またはエポック数を減らす
# configs/videomae_config_finetuning.yaml を編集
num_epochs: 5  # 8 → 5 に変更
```

---

## 🎯 まとめ

### k-fold 検証の目的

✅ **より正確な評価**  
✅ **過学習の検出**  
✅ **モデルの安定性確認**

### あなたのケースでの期待

- 全 fold で高精度（90-100%）が予想される
- これは過学習の証拠
- でも、より正確な評価ができる

### 最終的な解決策

k-fold 検証 + **多様なデータ収集** = 実用的なモデル

---

実行してみて、結果を教えてください！📊✨
