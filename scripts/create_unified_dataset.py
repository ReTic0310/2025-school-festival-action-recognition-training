#!/usr/bin/env python3
"""
統合データセット作成スクリプト

実撮影動画と生成動画を統合して、train/val/testに分割したデータセットを作成します。
データリークを防ぐため、同じ元動画から生成された動画は同じセットに配置します。
"""

import argparse
import sys
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# utilsモジュールをインポート
sys.path.append(str(Path(__file__).parent.parent))
from utils.data_source_manager import DataSourceManager, Clip
from utils.dataset_utils import save_class_names


def group_clips_by_source(clips: List[Clip]) -> Dict[str, List[Clip]]:
    """
    クリップを元動画IDでグループ化
    
    Args:
        clips: クリップのリスト
        
    Returns:
        groups: 元動画IDをキーとしたクリップのグループ
    """
    groups = defaultdict(list)
    
    for clip in clips:
        groups[clip.source_video_id].append(clip)
    
    return dict(groups)


def split_groups(
    groups: Dict[str, List[Clip]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Clip], List[Clip], List[Clip]]:
    """
    グループ単位で分割（データリーク防止）
    
    Args:
        groups: 元動画IDをキーとしたクリップのグループ
        train_ratio: 訓練データの割合
        val_ratio: 検証データの割合
        test_ratio: テストデータの割合
        seed: 乱数シード
        
    Returns:
        (train_clips, val_clips, test_clips): 分割されたクリップのタプル
    """
    np.random.seed(seed)
    
    # グループIDのリスト
    group_ids = list(groups.keys())
    np.random.shuffle(group_ids)
    
    # 分割点を計算
    n_groups = len(group_ids)
    train_end = int(n_groups * train_ratio)
    val_end = int(n_groups * (train_ratio + val_ratio))
    
    train_group_ids = group_ids[:train_end]
    val_group_ids = group_ids[train_end:val_end]
    test_group_ids = group_ids[val_end:]
    
    # グループ内の全クリップを収集
    train_clips = []
    for group_id in train_group_ids:
        train_clips.extend(groups[group_id])
    
    val_clips = []
    for group_id in val_group_ids:
        val_clips.extend(groups[group_id])
    
    test_clips = []
    for group_id in test_group_ids:
        test_clips.extend(groups[group_id])
    
    return train_clips, val_clips, test_clips


def clips_to_dataframe(clips: List[Clip], output_dir: Path) -> pd.DataFrame:
    """
    クリップリストをDataFrameに変換
    
    Args:
        clips: クリップのリスト
        output_dir: 出力ディレクトリ（CSVが保存される場所）
        
    Returns:
        df: DataFrame
    """
    import os
    
    data = []
    
    for clip in clips:
        # 出力ディレクトリからの相対パスに変換
        # 例: output_dir = data/training_dataset_generated
        #     clip.video_path = data/generated_videos/forward/forward_0001.mp4
        #     → 相対パス = ../generated_videos/forward/forward_0001.mp4
        
        video_path_abs = Path(clip.video_path).resolve()
        output_dir_abs = Path(output_dir).resolve()
        
        # os.path.relpath を使って相対パスを計算（../ を含む）
        try:
            rel_path = os.path.relpath(video_path_abs, output_dir_abs)
        except ValueError:
            # 異なるドライブの場合は絶対パスを使用（Windows用）
            rel_path = str(video_path_abs)
        
        entry = {
            'video_path': str(rel_path),
            'label': clip.label,
            'label_id': clip.label_id,
        }
        
        data.append(entry)
    
    return pd.DataFrame(data)


def create_unified_dataset(
    sources: List[str],
    dataset_path: Path,
    generated_videos_path: Path,
    output_dir: Path,
    class_names: List[str],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
):
    """
    統合データセットを作成
    
    Args:
        sources: データソースのリスト（'real', 'generated'）
        dataset_path: 実撮影データセットのパス
        generated_videos_path: 生成動画のパス
        output_dir: 出力ディレクトリ
        class_names: クラス名のリスト
        train_ratio: 訓練データの割合
        val_ratio: 検証データの割合
        test_ratio: テストデータの割合
        seed: 乱数シード
    """
    print(f"\n{'='*70}")
    print("統合データセット作成")
    print(f"{'='*70}")
    print(f"データソース: {', '.join(sources)}")
    print(f"クラス: {', '.join(class_names)}")
    print(f"分割比率: Train {train_ratio:.0%} / Val {val_ratio:.0%} / Test {test_ratio:.0%}")
    print(f"乱数シード: {seed}")
    print(f"出力先: {output_dir}")
    print(f"{'='*70}\n")
    
    # 出力ディレクトリを作成
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # データソースマネージャーを初期化
    manager = DataSourceManager(
        dataset_path=dataset_path if 'real' in sources else None,
        generated_videos_path=generated_videos_path if 'generated' in sources else None,
        class_names=class_names,
    )
    
    # 統計情報を表示
    print("データソースの統計:")
    manager.print_statistics(sources)
    
    # クリップを取得
    print("クリップを収集中...")
    all_clips = manager.get_clips(sources, class_names)
    
    if not all_clips:
        print("エラー: クリップが見つかりません")
        return
    
    print(f"総クリップ数: {len(all_clips)}")
    
    # 元動画IDでグループ化
    print("\n元動画IDでグループ化中...")
    groups = group_clips_by_source(all_clips)
    print(f"グループ数: {len(groups)}")
    
    # グループの統計を表示
    print(f"\nグループ別サンプル数（上位10）:")
    sorted_groups = sorted(groups.items(), key=lambda x: len(x[1]), reverse=True)
    for group_id, group_clips in sorted_groups[:10]:
        print(f"  {group_id:30s}: {len(group_clips):4d} クリップ")
        # ソース別の内訳
        real_count = sum(1 for c in group_clips if c.source_type == 'real')
        generated_count = sum(1 for c in group_clips if c.source_type == 'generated')
        print(f"    (実撮影: {real_count}, 生成: {generated_count})")
    
    # グループ単位で分割
    print("\nグループ単位で分割中...")
    train_clips, val_clips, test_clips = split_groups(
        groups,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    
    print(f"訓練: {len(train_clips)} クリップ")
    print(f"検証: {len(val_clips)} クリップ")
    print(f"テスト: {len(test_clips)} クリップ")
    
    # DataFrameに変換
    print("\nDataFrameに変換中...")
    
    train_df = clips_to_dataframe(train_clips, output_dir)
    val_df = clips_to_dataframe(val_clips, output_dir)
    test_df = clips_to_dataframe(test_clips, output_dir)
    
    # CSVとして保存
    train_path = output_dir / 'train.csv'
    val_path = output_dir / 'val.csv'
    test_path = output_dir / 'test.csv'
    
    train_df.to_csv(train_path, index=False, encoding='utf-8')
    val_df.to_csv(val_path, index=False, encoding='utf-8')
    test_df.to_csv(test_path, index=False, encoding='utf-8')
    
    print(f"\n✅ CSVファイルを保存しました:")
    print(f"  {train_path}")
    print(f"  {val_path}")
    print(f"  {test_path}")
    
    # クラス名リストを保存
    class_names_path = output_dir / 'class_names.txt'
    save_class_names(class_names, class_names_path)
    print(f"✅ クラス名リストを保存しました: {class_names_path}")
    
    # 統計情報を表示
    print(f"\n{'='*70}")
    print("データセット統計")
    print(f"{'='*70}")
    
    for split_name, split_df, split_clips in [
        ('訓練', train_df, train_clips),
        ('検証', val_df, val_clips),
        ('テスト', test_df, test_clips),
    ]:
        print(f"\n{split_name}データ: {len(split_df)} サンプル")
        
        # ソース別の内訳
        if 'real' in sources and 'generated' in sources:
            real_count = sum(1 for c in split_clips if c.source_type == 'real')
            generated_count = sum(1 for c in split_clips if c.source_type == 'generated')
            print(f"  - 実撮影: {real_count} ({real_count/len(split_clips)*100:.1f}%)")
            print(f"  - 生成: {generated_count} ({generated_count/len(split_clips)*100:.1f}%)")
        
        # クラス別の内訳
        print(f"  クラス別:")
        for class_name in class_names:
            count = len(split_df[split_df['label'] == class_name])
            print(f"    - {class_name:15s}: {count:4d} サンプル")
    
    print(f"\n{'='*70}")
    print("✅ 統合データセットの作成が完了しました！")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description='実撮影動画と生成動画を統合してデータセットを作成'
    )
    parser.add_argument(
        '--sources',
        type=str,
        nargs='+',
        choices=['real', 'generated'],
        required=True,
        help='使用するデータソース（real, generated）',
    )
    parser.add_argument(
        '--dataset_path',
        type=str,
        default='data/training_dataset',
        help='実撮影データセットのパス（デフォルト: data/training_dataset）',
    )
    parser.add_argument(
        '--generated_videos_path',
        type=str,
        default='data/generated_videos',
        help='生成動画のパス（デフォルト: data/generated_videos）',
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='出力ディレクトリ',
    )
    parser.add_argument(
        '--classes',
        type=str,
        nargs='+',
        default=None,
        help='使用するクラス（指定しない場合は全て）',
    )
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=0.7,
        help='訓練データの割合（デフォルト: 0.7）',
    )
    parser.add_argument(
        '--val_ratio',
        type=float,
        default=0.15,
        help='検証データの割合（デフォルト: 0.15）',
    )
    parser.add_argument(
        '--test_ratio',
        type=float,
        default=0.15,
        help='テストデータの割合（デフォルト: 0.15）',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='乱数シード（デフォルト: 42）',
    )
    
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset_path)
    generated_videos_path = Path(args.generated_videos_path)
    output_dir = Path(args.output_dir)
    
    # クラス名を取得
    if args.classes:
        class_names = args.classes
    else:
        # class_names.txt から読み込み
        class_names_file = dataset_path / 'class_names.txt'
        if class_names_file.exists():
            with open(class_names_file, 'r', encoding='utf-8') as f:
                class_names = [line.strip() for line in f if line.strip()]
        else:
            print("エラー: クラス名が指定されておらず、class_names.txt も見つかりません")
            return
    
    # 統合データセットを作成
    create_unified_dataset(
        sources=args.sources,
        dataset_path=dataset_path,
        generated_videos_path=generated_videos_path,
        output_dir=output_dir,
        class_names=class_names,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()

