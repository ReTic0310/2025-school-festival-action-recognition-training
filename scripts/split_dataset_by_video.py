#!/usr/bin/env python3
"""
動画ファイル単位でデータセットを分割するスクリプト
データリークを防ぐため、同じ元動画から切り出したクリップを同じセット（訓練/検証/テスト）に配置
"""

import pandas as pd
import argparse
from pathlib import Path
import re
from collections import defaultdict

def extract_video_source(clip_path):
    """クリップのファイル名から元動画を推定"""
    # clips/advance_0000.mp4 のような形式を想定
    # 番号の範囲から元動画を推定
    match = re.search(r'_(\d+)\.mp4', clip_path)
    if match:
        num = int(match.group(1))
        # 仮定: 各動画から約50個のクリップが生成される
        # 0-12: 動画1, 13-24: 動画2, 25-36: 動画3, 37-49: 動画4
        if num <= 12:
            return 0
        elif num <= 24:
            return 1
        elif num <= 36:
            return 2
        else:
            return 3
    return 0

def main():
    parser = argparse.ArgumentParser(description='動画単位でデータセットを分割')
    parser.add_argument('--input_csv', type=str, 
                       default='data/training_dataset/train.csv',
                       help='元のCSVファイル（全データ）')
    parser.add_argument('--output_dir', type=str,
                       default='data/training_dataset',
                       help='出力ディレクトリ')
    parser.add_argument('--train_videos', type=int, nargs='+',
                       default=[0, 1],
                       help='訓練用動画のインデックス（例: 0 1）')
    parser.add_argument('--val_videos', type=int, nargs='+',
                       default=[2],
                       help='検証用動画のインデックス（例: 2）')
    parser.add_argument('--test_videos', type=int, nargs='+',
                       default=[3],
                       help='テスト用動画のインデックス（例: 3）')
    
    args = parser.parse_args()
    
    print('='*70)
    print('動画単位でのデータセット分割')
    print('='*70)
    
    # CSVを読み込み
    # 全データを含むCSVを作成する必要がある場合は、train.csv, val.csv, test.csvを結合
    output_dir = Path(args.output_dir)
    
    # 既存のCSVファイルを結合
    train_csv = output_dir / 'train.csv'
    val_csv = output_dir / 'val.csv'
    test_csv = output_dir / 'test.csv'
    
    dfs = []
    for csv_file in [train_csv, val_csv, test_csv]:
        if csv_file.exists():
            dfs.append(pd.read_csv(csv_file))
    
    if not dfs:
        print(f'エラー: CSVファイルが見つかりません')
        return
    
    # 全データを結合
    all_data = pd.concat(dfs, ignore_index=True)
    print(f'\n合計サンプル数: {len(all_data)}')
    
    # 動画ソースを推定
    all_data['video_source'] = all_data['video_path'].apply(extract_video_source)
    
    # 動画ごとのサンプル数を表示
    print('\n動画ごとのサンプル数:')
    for i in range(4):
        count = len(all_data[all_data['video_source'] == i])
        print(f'  動画{i}: {count} サンプル')
    
    # 分割
    train_data = all_data[all_data['video_source'].isin(args.train_videos)]
    val_data = all_data[all_data['video_source'].isin(args.val_videos)]
    test_data = all_data[all_data['video_source'].isin(args.test_videos)]
    
    print(f'\n分割結果:')
    print(f'  訓練: {len(train_data)} サンプル（動画{args.train_videos}）')
    print(f'  検証: {len(val_data)} サンプル（動画{args.val_videos}）')
    print(f'  テスト: {len(test_data)} サンプル（動画{args.test_videos}）')
    
    # 元の列のみを保存（video_source列は除外）
    columns = ['video_path', 'label', 'label_id']
    
    # 保存
    train_data[columns].to_csv(output_dir / 'train_by_video.csv', index=False)
    val_data[columns].to_csv(output_dir / 'val_by_video.csv', index=False)
    test_data[columns].to_csv(output_dir / 'test_by_video.csv', index=False)
    
    print(f'\n保存完了:')
    print(f'  {output_dir / "train_by_video.csv"}')
    print(f'  {output_dir / "val_by_video.csv"}')
    print(f'  {output_dir / "test_by_video.csv"}')
    
    print('\n使用方法:')
    print('  既存のCSVファイルをバックアップ:')
    print('    mv data/training_dataset/train.csv data/training_dataset/train_original.csv')
    print('    mv data/training_dataset/val.csv data/training_dataset/val_original.csv')
    print('    mv data/training_dataset/test.csv data/training_dataset/test_original.csv')
    print('')
    print('  新しいCSVファイルをコピー:')
    print('    cp data/training_dataset/train_by_video.csv data/training_dataset/train.csv')
    print('    cp data/training_dataset/val_by_video.csv data/training_dataset/val.csv')
    print('    cp data/training_dataset/test_by_video.csv data/training_dataset/test.csv')
    print('')
    print('  再学習:')
    print('    rm -rf models/videomae_gesture/ && \\')
    print('    source .venv/bin/activate && \\')
    print('    export CUDA_VISIBLE_DEVICES=0 && \\')
    print('    uv run python scripts/train_videomae.py \\')
    print('      --config configs/videomae_config.yaml \\')
    print('      --output_dir models/videomae_gesture')

if __name__ == '__main__':
    main()

