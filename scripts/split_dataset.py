"""
データセット分割スクリプト

学習用データセットをtrain/val/testに層化分割します。
クラスバランスを維持しながら分割します。
"""

import argparse
from pathlib import Path
import pandas as pd
import sys

# utilsモジュールをインポート
sys.path.append(str(Path(__file__).parent.parent))
from utils.dataset_utils import (
    load_csv_dataset,
    split_dataset_stratified,
    get_dataset_statistics,
    print_dataset_statistics,
)


def main():
    parser = argparse.ArgumentParser(
        description="データセットをtrain/val/testに分割"
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help="入力CSVファイルのパス",
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help="出力ディレクトリのパス",
    )
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=0.7,
        help="学習データの割合（デフォルト: 0.7）",
    )
    parser.add_argument(
        '--val_ratio',
        type=float,
        default=0.15,
        help="検証データの割合（デフォルト: 0.15）",
    )
    parser.add_argument(
        '--test_ratio',
        type=float,
        default=0.15,
        help="テストデータの割合（デフォルト: 0.15）",
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help="乱数シード（デフォルト: 42）",
    )
    
    args = parser.parse_args()
    
    # パスを変換
    input_path = Path(args.input)
    output_dir = Path(args.output)
    
    # 入力ファイルの確認
    if not input_path.exists():
        print(f"エラー: 入力CSVが見つかりません: {input_path}")
        return
    
    # 出力ディレクトリを作成
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("データセット分割")
    print(f"{'='*60}")
    print(f"入力: {input_path}")
    print(f"出力先: {output_dir}")
    print(f"分割比率: Train {args.train_ratio:.0%} / Val {args.val_ratio:.0%} / Test {args.test_ratio:.0%}")
    print(f"乱数シード: {args.seed}")
    print(f"{'='*60}\n")
    
    # データセットを読み込む
    print("データセットを読み込み中...")
    df = load_csv_dataset(input_path)
    print(f"総サンプル数: {len(df)}")
    
    # 元のデータセット統計を表示
    stats = get_dataset_statistics(df)
    print_dataset_statistics(stats, title="元のデータセット統計")
    
    # データセットを分割
    print("データセットを分割中...")
    train_df, val_df, test_df = split_dataset_stratified(
        df=df,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    
    print(f"分割完了:")
    print(f"  Train: {len(train_df)} サンプル")
    print(f"  Val:   {len(val_df)} サンプル")
    print(f"  Test:  {len(test_df)} サンプル")
    
    # 各分割のCSVを保存
    train_path = output_dir / "train.csv"
    val_path = output_dir / "val.csv"
    test_path = output_dir / "test.csv"
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"\nCSVファイルを保存しました:")
    print(f"  {train_path}")
    print(f"  {val_path}")
    print(f"  {test_path}")
    
    # 各分割の統計を表示
    train_stats = get_dataset_statistics(train_df)
    val_stats = get_dataset_statistics(val_df)
    test_stats = get_dataset_statistics(test_df)
    
    print_dataset_statistics(train_stats, title="学習データ統計")
    print_dataset_statistics(val_stats, title="検証データ統計")
    print_dataset_statistics(test_stats, title="テストデータ統計")
    
    # クラスバランスの確認
    print("クラスバランスの確認:")
    print(f"{'クラス':<20} {'Train':<10} {'Val':<10} {'Test':<10}")
    print("-"*60)
    
    all_labels = sorted(set(df['label'].unique()))
    for label in all_labels:
        train_count = train_stats['class_distribution'].get(label, 0)
        val_count = val_stats['class_distribution'].get(label, 0)
        test_count = test_stats['class_distribution'].get(label, 0)
        
        print(f"{label:<20} {train_count:<10} {val_count:<10} {test_count:<10}")
    
    print(f"{'='*60}\n")
    
    print("✅ データセット分割が完了しました！")
    print(f"\n次のステップ:")
    print(f"学習を開始:")
    print(f"  uv run python scripts/train_videomae.py \\")
    print(f"    --config configs/videomae_config.yaml \\")
    print(f"    --output_dir models/videomae_gesture")


if __name__ == "__main__":
    main()

