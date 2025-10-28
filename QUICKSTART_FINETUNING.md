# 🚀 Fine-Tuning 最適化版 - クイックスタート

## 📊 設定の比較結果

| パラメータ          | Fine-Tuning 推奨 | 通常版 | 過学習対策版 | **FT 最適化版** ✅ |
| ------------------- | ---------------- | ------ | ------------ | ------------------ |
| **Learning Rate**   | 1e-5 〜 1e-4     | 1e-4   | 5e-5         | **5e-5** ✅        |
| **Epochs**          | 2 〜 10          | 20     | 3 ⚠️         | **8** ✅           |
| **Batch Size**      | 8 〜 32          | 8      | 8            | **8** ✅           |
| **Weight Decay**    | 0.01 〜 0.1      | 0.01   | 0.05         | **0.05** ✅        |
| **Warmup Ratio**    | 0.05 〜 0.1      | 0.1    | 0.1          | **0.05** ✅        |
| **Early Stopping**  | 3 〜 5           | 3      | 5            | **3** ✅           |
| **Gradient Clip**   | 0.5 〜 1.0       | 1.0    | 0.5          | **0.5** ✅         |
| **Data Aug (強度)** | 積極的           | 普通   | 強           | **強** ✅          |

### 🎯 FT 最適化版の特徴

✅ **すべてのパラメータが Fine-Tuning のベストプラクティスに準拠**

1. **低学習率（5e-5）** → 事前学習済みの重みを慎重に調整
2. **短いエポック数（8）** → 過学習を防ぎつつ十分な学習
3. **積極的なデータ拡張** → 小規模データセットでの汎化性能向上
4. **強めの正則化** → 過学習を抑制
5. **厳しい Early Stopping** → 無駄な学習を避ける

---

## 🚀 実行コマンド（コピペ用）

### ステップ 1: 既存モデルを削除

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
rm -rf models/videomae_gesture/
```

### ステップ 2: Fine-Tuning 最適化版で学習

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0

uv run python scripts/train_videomae.py \
  --config configs/videomae_config_finetuning.yaml \
  --output_dir models/videomae_gesture_ft
```

### ステップ 3: 評価

```bash
uv run python scripts/evaluate_model.py \
  --model models/videomae_gesture_ft \
  --test_csv data/training_dataset/test.csv \
  --output_dir results/evaluation_ft
```

### ステップ 4: 学習グラフを確認

```bash
# 学習推移グラフを作成
python << 'EOF'
import json
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

with open('models/videomae_gesture_ft/trainer_state.json', 'r') as f:
    state = json.load(f)

log_history = state['log_history']

train_epochs = []
train_loss = []
learning_rate = []

eval_epochs = []
eval_loss = []
eval_accuracy = []

for entry in log_history:
    epoch = entry.get('epoch')

    if 'loss' in entry and 'eval_loss' not in entry:
        train_epochs.append(epoch)
        train_loss.append(entry['loss'])
        learning_rate.append(entry.get('learning_rate', None))

    if 'eval_loss' in entry:
        eval_epochs.append(epoch)
        eval_loss.append(entry['eval_loss'])
        eval_accuracy.append(entry.get('eval_accuracy', None))

fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.suptitle('Fine-Tuning Results', fontsize=18, fontweight='bold')

# Learning Rate
axes[0, 0].plot(train_epochs, learning_rate, 'b-', linewidth=2.5, marker='o', markersize=7)
axes[0, 0].set_xlabel('Epoch', fontsize=13, fontweight='bold')
axes[0, 0].set_ylabel('Learning Rate', fontsize=13, fontweight='bold')
axes[0, 0].set_title('Learning Rate Decay', fontsize=14, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3, linestyle='--')
axes[0, 0].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))

# Training Loss
axes[0, 1].plot(train_epochs, train_loss, 'r-', linewidth=2.5, marker='s', markersize=7)
axes[0, 1].set_xlabel('Epoch', fontsize=13, fontweight='bold')
axes[0, 1].set_ylabel('Loss', fontsize=13, fontweight='bold')
axes[0, 1].set_title('Training Loss', fontsize=14, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3, linestyle='--')
axes[0, 1].set_yscale('log')

# Overfitting Detection
axes[1, 0].plot(train_epochs, train_loss, 'b-o', linewidth=3, markersize=8,
                label='Training Loss', alpha=0.8)
axes[1, 0].plot(eval_epochs, eval_loss, 'r-^', linewidth=3, markersize=8,
                label='Validation Loss', alpha=0.8)
axes[1, 0].set_xlabel('Epoch', fontsize=13, fontweight='bold')
axes[1, 0].set_ylabel('Loss (log scale)', fontsize=13, fontweight='bold')
axes[1, 0].set_title('Overfitting Detection', fontsize=14, fontweight='bold')
axes[1, 0].legend(fontsize=11)
axes[1, 0].grid(True, alpha=0.3, linestyle='--')
axes[1, 0].set_yscale('log')

# Validation Accuracy
axes[1, 1].plot(eval_epochs, [acc * 100 for acc in eval_accuracy], 'purple',
                linewidth=2.5, marker='D', markersize=7)
for i, (epoch, acc) in enumerate(zip(eval_epochs, eval_accuracy)):
    axes[1, 1].annotate(f'{acc*100:.0f}%',
                        xy=(epoch, acc*100),
                        xytext=(0, 10),
                        textcoords='offset points',
                        ha='center',
                        fontsize=10,
                        fontweight='bold')
axes[1, 1].set_xlabel('Epoch', fontsize=13, fontweight='bold')
axes[1, 1].set_ylabel('Accuracy (%)', fontsize=13, fontweight='bold')
axes[1, 1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3, linestyle='--')
axes[1, 1].set_ylim([0, 105])
axes[1, 1].axhline(y=100, color='red', linestyle='--', alpha=0.5, linewidth=2)

plt.tight_layout()
plt.savefig('results/evaluation_ft/training_analysis.png', dpi=300, bbox_inches='tight')
print('✅ Saved: results/evaluation_ft/training_analysis.png')

print('\n📊 Training Summary:')
print(f'  First eval: {eval_accuracy[0]*100:.2f}% at epoch {eval_epochs[0]:.1f}')
print(f'  Final eval: {eval_accuracy[-1]*100:.2f}% at epoch {eval_epochs[-1]:.1f}')
print(f'  Improvement: {(eval_accuracy[-1] - eval_accuracy[0])*100:.2f}%')

EOF

# グラフを表示
xdg-open results/evaluation_ft/training_analysis.png
```

---

## 📝 一括実行（全部まとめて）

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2

# 1. 既存モデルを削除
rm -rf models/videomae_gesture_ft/

# 2. 仮想環境をアクティベート
source .venv/bin/activate

# 3. GPU設定
export CUDA_VISIBLE_DEVICES=0

# 4. 学習実行
uv run python scripts/train_videomae.py \
  --config configs/videomae_config_finetuning.yaml \
  --output_dir models/videomae_gesture_ft && \

# 5. 評価実行（学習が終わったら自動的に実行）
uv run python scripts/evaluate_model.py \
  --model models/videomae_gesture_ft \
  --test_csv data/training_dataset/test.csv \
  --output_dir results/evaluation_ft

echo "✅ 完了！結果を確認してください："
echo "   results/evaluation_ft/evaluation_report.txt"
echo "   results/evaluation_ft/training_analysis.png"
```

---

## 📊 期待される結果

### 🔮 予測

Fine-Tuning 最適化版での学習後：

| 指標             | 通常版  | 過学習対策版（3 エポック） | **FT 最適化版** |
| ---------------- | ------- | -------------------------- | --------------- |
| **テスト精度**   | 100%    | 100%                       | **95-100%**     |
| **到達エポック** | 5.6     | 5.6                        | **6-8**         |
| **信頼度スコア** | 99.96%  | 99.96%                     | **90-99%**      |
| **過学習度**     | 🔴 極大 | 🔴 極大                    | 🟡 中程度       |

### 📈 学習推移の期待パターン

```
理想的な推移（FT最適化版）:
エポック 5:  95%  ← まだ学習中
エポック 6:  98%  ← 順調に向上
エポック 7:  100% ← ピーク
エポック 8:  100% ← 維持または若干低下

現実（データが簡単すぎる場合）:
エポック 5:  100% ← やはり早い
エポック 6:  100% ← 変化なし
エポック 7:  100% ← 変化なし
エポック 8:  100% ← Early Stopping発動
```

⚠️ **重要な注意点**

Fine-Tuning 最適化版でも、データセットの根本的な問題は解決できません：

- データ量が少ない（200 サンプル）
- 環境が単一（同じ日・場所・時間）

→ **最善の設定でも、多様なデータ収集が最重要**

---

## 🔍 結果の確認方法

### 1. テキストレポート

```bash
cat results/evaluation_ft/evaluation_report.txt
```

### 2. 学習ログ

```bash
grep "eval_accuracy" models/videomae_gesture_ft/trainer_state.json
```

### 3. グラフ

```bash
xdg-open results/evaluation_ft/training_analysis.png
xdg-open results/evaluation_ft/confusion_matrix.png
```

### 4. 信頼度スコアの確認

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate

# ランダムなテストサンプルで確認
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture_ft \
  --video data/training_dataset/clips/advance_0001.mp4 \
  --output_dir results/confidence_check
```

---

## 💡 次のステップ

### A. 結果が良好な場合（テスト精度 90-100%）

✅ **新規環境でのテストを実施**（最重要）

```bash
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture_ft \
  --video /path/to/completely_new_video.mp4 \
  --output_dir results/reality_check
```

### B. 結果が改善した場合（前回より良い）

✅ Fine-Tuning の設定が効果的
→ データ収集を進めて、さらに性能向上を目指す

### C. 結果が変わらない場合（依然として 100%）

⚠️ データセットの問題が原因
→ 多様な環境でのデータ収集が必須

---

## 🎯 まとめ

### ✅ Fine-Tuning 最適化版の利点

1. **ベストプラクティスに準拠** - すべてのパラメータが推奨範囲内
2. **適切なエポック数（8）** - 短すぎず長すぎない
3. **バランスの取れた正則化** - 過学習を抑制しつつ十分な学習
4. **積極的なデータ拡張** - 小規模データでの汎化性能向上

### ⚠️ それでも残る課題

- データ量が少ない → 各クラス 200+サンプルが必要
- 環境が単一 → 多様な条件での撮影が必要

### 🚀 推奨アクション

1. **今すぐ**: FT 最適化版で学習を実行
2. **学習後**: 新規環境でテストして真の性能を確認
3. **1 週間以内**: データ収集計画を立てる
4. **1 ヶ月以内**: 多様なデータで再学習

---

質問があれば遠慮なく聞いてください！がんばりましょう！🚀
