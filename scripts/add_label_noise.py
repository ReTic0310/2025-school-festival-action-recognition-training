#!/usr/bin/env python3
"""
トレーニングデータにラベルノイズを注入

意図的に一部のラベルを間違えることで、モデルが過学習しにくくします。
これは研究でよく使われる手法です。
"""

import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import shutil


def add_label_noise(
    csv_path: Path,
    output_path: Path,
    noise_ratio: float = 0.1,
    seed: int = 42,
):
    """
    ラベルにノイズを追加
    
    Args:
        csv_path: 元のCSVファイル
        output_path: 出力先CSVファイル
        noise_ratio: ノイズの割合（0.0-1.0）
        seed: 乱数シード
    """
    np.random.seed(seed)
    
    # CSVを読み込む
    df = pd.read_csv(csv_path)
    
    print(f"元のデータ: {len(df)} サンプル")
    print(f"ノイズ比率: {noise_ratio*100:.1f}%")
    
    # クラス名のリスト
    unique_labels = df['label'].unique()
    label_to_id = {label: i for i, label in enumerate(unique_labels)}
    id_to_label = {i: label for label, i in label_to_id.items()}
    
    num_classes = len(unique_labels)
    print(f"クラス数: {num_classes}")
    
    # ノイズを追加するサンプルを選択
    num_samples = len(df)
    num_noisy = int(num_samples * noise_ratio)
    noisy_indices = np.random.choice(num_samples, num_noisy, replace=False)
    
    print(f"\nノイズを追加: {num_noisy} サンプル")
    
    # ノイズを追加
    noisy_count = 0
    for idx in noisy_indices:
        original_label = df.loc[idx, 'label']
        original_id = label_to_id[original_label]
        
        # 異なるクラスをランダムに選択
        possible_ids = [i for i in range(num_classes) if i != original_id]
        new_id = np.random.choice(possible_ids)
        new_label = id_to_label[new_id]
        
        # ラベルを変更
        df.loc[idx, 'label'] = new_label
        df.loc[idx, 'label_id'] = new_id
        noisy_count += 1
    
    # 保存
    df.to_csv(output_path, index=False)
    
    print(f"\n✅ ノイズ追加完了: {output_path}")
    print(f"   変更されたサンプル数: {noisy_count}")
    
    # 統計を表示
    print(f"\nクラス別サンプル数（ノイズ追加後）:")
    for label in sorted(unique_labels):
        count = len(df[df['label'] == label])
        print(f"  {label:10s}: {count:4d} サンプル")


def main():
    parser = argparse.ArgumentParser(
        description='トレーニングデータにラベルノイズを追加'
    )
    parser.add_argument(
        '--input_csv',
        type=str,
        required=True,
        help='入力CSVファイル（train.csv）',
    )
    parser.add_argument(
        '--output_csv',
        type=str,
        required=True,
        help='出力CSVファイル',
    )
    parser.add_argument(
        '--noise_ratio',
        type=float,
        default=0.1,
        help='ノイズの割合（デフォルト: 0.1 = 10%%）',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='乱数シード（デフォルト: 42）',
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input_csv)
    output_path = Path(args.output_csv)
    
    if not input_path.exists():
        print(f"エラー: ファイルが見つかりません: {input_path}")
        return
    
    # 確認
    print(f"{'='*70}")
    print("ラベルノイズ追加")
    print(f"{'='*70}")
    print(f"入力: {input_path}")
    print(f"出力: {output_path}")
    print(f"ノイズ比率: {args.noise_ratio*100:.1f}%")
    print(f"{'='*70}\n")
    
    confirm = input("実行しますか？ (y/N): ")
    if confirm.lower() != 'y':
        print("キャンセルしました")
        return
    
    # バックアップ
    if output_path.exists():
        backup_path = output_path.with_suffix('.csv.bak')
        shutil.copy(output_path, backup_path)
        print(f"バックアップ作成: {backup_path}")
    
    # ノイズ追加
    add_label_noise(
        csv_path=input_path,
        output_path=output_path,
        noise_ratio=args.noise_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

