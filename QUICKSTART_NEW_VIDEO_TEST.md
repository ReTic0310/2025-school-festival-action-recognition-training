# 🎬 新しい動画での検証 - クイックスタート

## 📊 k-fold 検証の結果

```json
全Fold: 100%の精度
標準偏差: 0.0

→ 完全な過学習を確認
→ 新環境での検証が最重要！
```

---

## 🎯 新しい動画での検証手順

### ステップ 1: 動画の配置確認

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2

# 動画ファイルを確認
ls -lh data/input_videos/
```

期待される出力：

```
-rw-rw-r-- 1 user user XXX MB ... 2025-10-21 16-20-30.mp4
```

---

### ステップ 2: 単一動画での推論（推奨）

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate

# 最良のモデルで推論
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture_ft \
  --video "data/input_videos/2025-10-21 16-20-30.mp4" \
  --output_dir results/new_video_test
```

---

### ステップ 3: 結果の確認

推論後、以下のような出力が表示されます：

```
============================================================
動画: data/input_videos/2025-10-21 16-20-30.mp4
予測: advance (85.3%)

確率分布（40%以上のみ表示）:
  1. advance             : 85.3%
  2. hold                : 8.7%
  3. release             : 4.2%
  4. reverse             : 1.8%

処理時間: 0.6234秒
タイムスタンプ: 2025-10-21T16:25:00.123456
============================================================
```

---

## 🔍 結果の解釈

### パターン 1: 高精度（90-100%）

```
予測: advance (99.5%)
  1. advance: 99.5%
  2. (他は40%以下で非表示)

解釈: モデルが非常に自信を持っている
  ✅ 新環境でも正しく認識できている
  ⚠️ または、偶然同じ環境の特徴がある
```

### パターン 2: 中程度（60-90%）

```
予測: hold (75.3%)
  1. hold: 75.3%
  2. release: 18.2%

解釈: 適度な自信レベル
  ✅ 健全な推論
  ✅ ジェスチャーを理解している可能性
```

### パターン 3: 低精度（< 60%）

```
予測: reverse (42.1%)
  1. reverse: 42.1%
  2. advance: 38.5%
  3. hold: 12.3%

解釈: 自信がない
  ⚠️ 新環境に適応できていない
  ⚠️ ジェスチャーが曖昧
```

### パターン 4: ほぼ均等（全て 20-30%程度）

```
予測: advance (28.5%)
  1. advance: 28.5%
  2. release: 26.3%
  3. hold: 24.1%
  4. reverse: 21.1%

解釈: ランダムに近い
  ❌ 完全に過学習
  ❌ 新環境では機能しない
```

---

## 📊 複数モデルでの比較

### すべてのモデルで検証

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate

VIDEO="data/input_videos/2025-10-21 16-20-30.mp4"

# 1. Fine-Tuning最適化版
echo "=== FT最適化版 ==="
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture_ft \
  --video "$VIDEO" \
  --output_dir results/test_ft

# 2. 通常版
echo "=== 通常版 ==="
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture \
  --video "$VIDEO" \
  --output_dir results/test_normal

# 3. k-fold の各モデル
for fold in 1 2 3 4; do
    echo "=== k-fold Fold $fold ==="
    uv run python scripts/inference_videomae.py \
      --model models/kfold_cv/fold_$fold/model \
      --video "$VIDEO" \
      --output_dir results/test_kfold_$fold
done
```

---

## 🎥 リアルタイム推論（カメラ使用）

### 新機能の確認

✅ **ターミナル上に推論結果を表示**  
✅ **40%以下の候補は非表示**  
✅ **予測が変わった時のみ表示**

### 実行方法

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate

# Webカメラでリアルタイム推論
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture_ft \
  --realtime \
  --camera_id 0
```

### 期待される出力（ターミナル）

```
======================================================================
リアルタイム推論結果:
======================================================================

[推論 #1] 🎯 advance (92.3%)
  他の候補（40%以上）:
    (なし - 他は全て40%以下)

[推論 #5] 🎯 hold (78.5%)
  他の候補（40%以上）:
    - release: 15.2%
    (reverseは40%以下のため非表示)

[推論 #12] 🎯 release (65.1%)
  他の候補（40%以上）:
    - hold: 22.3%

Press 'q' to quit
```

**画面上の表示**:

- 緑色のバー: 最高確率の予測
- 黄色のバー: 40%以上の他の候補
- 40%以下: 表示されない

---

## 📊 期待される結果の比較表

| 状況                     | 訓練データ | 新環境動画 | 評価              |
| ------------------------ | ---------- | ---------- | ----------------- |
| **理想的なモデル**       | 85-95%     | 75-85%     | ✅ 汎化性能が高い |
| **現在のモデル（予想）** | 100%       | 30-50%     | ❌ 過学習         |
| **部分的改善**           | 95-100%    | 60-75%     | 🟡 改善の余地あり |

---

## 🔧 トラブルシューティング

### Q1: 動画が見つからない

```bash
# パスを確認
ls -la "data/input_videos/2025-10-21 16-20-30.mp4"

# スペースがある場合はクォートで囲む
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture_ft \
  --video "data/input_videos/2025-10-21 16-20-30.mp4" \
  --output_dir results/test
```

### Q2: リアルタイム推論で何も表示されない

```bash
# カメラIDを確認
ls /dev/video*

# 別のカメラIDを試す
uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture_ft \
  --realtime \
  --camera_id 1  # 0 → 1 に変更
```

### Q3: 精度が低い（予想通り）

これは過学習の証拠です。解決策：

1. **データ収集** - 多様な環境で撮影
2. **データ拡張** - 強化（既に実装済み）
3. **正則化** - 強化（既に実装済み）

→ **データ収集が最も効果的**

---

## 📝 検証結果の記録

### テンプレート

```
動画: 2025-10-21 16-20-30.mp4
撮影環境:
  - 日時: 2025-10-21 16:20
  - 場所: [屋内/屋外]
  - 照明: [明るい/普通/暗い]
  - 人物: [同じ/異なる]

結果:
  - 予測: [クラス名] ([信頼度]%)
  - 正解: [実際のクラス]
  - 正誤: [○/×]

メモ:
  - 訓練データとの違い: [...]
  - 予測が合っていた/外れた理由: [...]
```

---

## 🎯 次のステップ

### ステップ 1: すぐに実行

```bash
cd /home/ifl-admin/Desktop/repository/videoMaeV2
source .venv/bin/activate

uv run python scripts/inference_videomae.py \
  --model models/videomae_gesture_ft \
  --video "data/input_videos/2025-10-21 16-20-30.mp4" \
  --output_dir results/new_video_test
```

### ステップ 2: 結果を分析

- 精度が高い（> 80%）→ 良好！
- 精度が中程度（50-80%）→ 部分的に機能
- 精度が低い（< 50%）→ 過学習を確認

### ステップ 3: 報告

結果を教えてください：

1. 予測されたクラス
2. 信頼度
3. 実際の正解（もし分かれば）
4. 撮影環境の違い

---

さあ、実行してみましょう！真の性能が明らかになります！🎬✨
