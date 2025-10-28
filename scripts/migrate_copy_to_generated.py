#!/usr/bin/env python3
"""
data/copy/ → data/generated_videos/ データ移行スクリプト

既存の生成動画を新しいディレクトリ構造に移行します。
クラス名の正規化とメタデータの確認も行います。
"""

import argparse
import shutil
from pathlib import Path
from typing import Dict
import json


# クラス名のマッピング（必要に応じて調整）
# デフォルト：クラス名をそのまま維持
CLASS_NAME_MAPPING = {
    'backward': 'backward',
    'forward': 'forward',
    'down': 'down',
    'up': 'up',
    'left': 'left',
    'right': 'right',
    'grab': 'grab',
    'release': 'release',
    'hold': 'hold',
    'advance': 'advance',
    'reverse': 'reverse',
}


def migrate_videos(
    source_dir: Path,
    target_dir: Path,
    class_mapping: Dict[str, str],
    copy_files: bool = True,
    dry_run: bool = False,
):
    """
    動画ファイルを移行
    
    Args:
        source_dir: 移行元ディレクトリ（data/copy）
        target_dir: 移行先ディレクトリ（data/generated_videos）
        class_mapping: クラス名のマッピング
        copy_files: Trueの場合はコピー、Falseの場合は移動
        dry_run: Trueの場合は実際の操作を行わない
    """
    print(f"\n{'='*70}")
    print("データ移行")
    print(f"{'='*70}")
    print(f"移行元: {source_dir}")
    print(f"移行先: {target_dir}")
    print(f"モード: {'コピー' if copy_files else '移動'}")
    print(f"ドライラン: {'はい' if dry_run else 'いいえ'}")
    print(f"{'='*70}\n")
    
    if not source_dir.exists():
        print(f"エラー: 移行元ディレクトリが見つかりません: {source_dir}")
        return
    
    # 統計情報
    stats = {
        'total_videos': 0,
        'total_metadata': 0,
        'by_class': {},
        'missing_metadata': 0,
    }
    
    # クラス別フォルダをスキャン
    for class_dir in source_dir.iterdir():
        if not class_dir.is_dir():
            continue
        
        source_class = class_dir.name
        
        # クラス名をマッピング
        target_class = class_mapping.get(source_class, source_class)
        
        print(f"\nクラス: {source_class} → {target_class}")
        
        # 移行先クラスディレクトリを作成
        target_class_dir = target_dir / target_class
        
        if not dry_run:
            target_class_dir.mkdir(parents=True, exist_ok=True)
        
        # 動画ファイルを移行
        video_files = list(class_dir.glob('*.mp4'))
        print(f"  動画ファイル数: {len(video_files)}")
        
        stats['by_class'][target_class] = {
            'videos': 0,
            'metadata': 0,
        }
        
        for video_file in video_files:
            # ファイル名を更新（クラス名が変更された場合）
            new_filename = video_file.name
            if source_class != target_class:
                # ファイル名の最初の部分（クラス名）を置換
                parts = video_file.stem.split('_', 1)
                if len(parts) == 2 and parts[0] == source_class:
                    new_filename = f"{target_class}_{parts[1]}{video_file.suffix}"
            
            target_video_path = target_class_dir / new_filename
            
            # 動画ファイルを移行
            if not dry_run:
                if copy_files:
                    shutil.copy2(video_file, target_video_path)
                else:
                    shutil.move(str(video_file), str(target_video_path))
            
            stats['total_videos'] += 1
            stats['by_class'][target_class]['videos'] += 1
            
            # 対応するメタデータを探す
            metadata_file = video_file.with_suffix('.json')
            
            # メタデータが見つからない場合、_metadata.json も探す
            if not metadata_file.exists():
                # stem から _edited や _upscaled を除去
                stem = video_file.stem
                for suffix in ['_edited', '_upscaled']:
                    if stem.endswith(suffix):
                        stem = stem[:-len(suffix)]
                        break
                metadata_file = video_file.parent / f"{stem}_metadata.json"
            
            if metadata_file.exists():
                # メタデータファイル名も更新
                new_metadata_filename = new_filename.replace('.mp4', '').replace('_edited', '_metadata').replace('_upscaled', '_metadata') + '.json'
                target_metadata_path = target_class_dir / new_metadata_filename
                
                # メタデータを移行
                if not dry_run:
                    if copy_files:
                        shutil.copy2(metadata_file, target_metadata_path)
                    else:
                        shutil.move(str(metadata_file), str(target_metadata_path))
                    
                    # メタデータ内のクラス名も更新
                    if source_class != target_class:
                        try:
                            with open(target_metadata_path, 'r', encoding='utf-8') as f:
                                metadata = json.load(f)
                            
                            if 'class_name' in metadata:
                                metadata['class_name'] = target_class
                            
                            with open(target_metadata_path, 'w', encoding='utf-8') as f:
                                json.dump(metadata, f, ensure_ascii=False, indent=2)
                        except Exception as e:
                            print(f"    警告: メタデータの更新に失敗: {e}")
                
                stats['total_metadata'] += 1
                stats['by_class'][target_class]['metadata'] += 1
            else:
                stats['missing_metadata'] += 1
                if not dry_run:
                    print(f"    警告: メタデータが見つかりません: {video_file.name}")
    
    # 統計情報を表示
    print(f"\n{'='*70}")
    print("移行統計")
    print(f"{'='*70}")
    print(f"総動画ファイル数: {stats['total_videos']}")
    print(f"総メタデータファイル数: {stats['total_metadata']}")
    print(f"メタデータ欠損: {stats['missing_metadata']}")
    
    print(f"\nクラス別:")
    for class_name, class_stats in sorted(stats['by_class'].items()):
        print(f"  {class_name:15s}: {class_stats['videos']:4d} 動画, {class_stats['metadata']:4d} メタデータ")
    
    print(f"{'='*70}\n")
    
    if dry_run:
        print("⚠️  ドライランモードのため、実際のファイル操作は行われませんでした")
        print("実際に移行するには --dry-run オプションを外して実行してください")
    else:
        print(f"✅ 移行が完了しました: {target_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='data/copy/ から data/generated_videos/ へ動画を移行'
    )
    parser.add_argument(
        '--source',
        type=str,
        default='data/copy',
        help='移行元ディレクトリ（デフォルト: data/copy）',
    )
    parser.add_argument(
        '--target',
        type=str,
        default='data/generated_videos',
        help='移行先ディレクトリ（デフォルト: data/generated_videos）',
    )
    parser.add_argument(
        '--move',
        action='store_true',
        help='コピーではなく移動する',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='ドライランモード（実際のファイル操作を行わない）',
    )
    parser.add_argument(
        '--class-mapping',
        type=str,
        default=None,
        help='クラス名マッピングのJSONファイルパス',
    )
    
    args = parser.parse_args()
    
    source_dir = Path(args.source)
    target_dir = Path(args.target)
    
    # クラス名マッピングを読み込み
    class_mapping = CLASS_NAME_MAPPING.copy()
    
    if args.class_mapping:
        mapping_path = Path(args.class_mapping)
        if mapping_path.exists():
            with open(mapping_path, 'r', encoding='utf-8') as f:
                custom_mapping = json.load(f)
                class_mapping.update(custom_mapping)
            print(f"カスタムマッピングを読み込みました: {mapping_path}")
    
    # 移行を実行
    migrate_videos(
        source_dir=source_dir,
        target_dir=target_dir,
        class_mapping=class_mapping,
        copy_files=not args.move,
        dry_run=args.dry_run,
    )


if __name__ == '__main__':
    main()

