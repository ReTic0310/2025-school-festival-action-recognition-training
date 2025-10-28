#!/usr/bin/env python3
"""
生成動画処理スクリプト

クラス別フォルダから生成動画を読み込み、
メタデータを解析してデータセットCSVを生成します。
"""

import argparse
import sys
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# utilsモジュールをインポート
sys.path.append(str(Path(__file__).parent.parent))
from utils.metadata_utils import (
    load_metadata,
    validate_metadata,
    extract_source_video_id,
    create_metadata_report,
)
from utils.data_source_manager import GeneratedVideoSource


def process_generated_videos(
    input_dir: Path,
    output_dir: Path,
    class_names: list[str],
    create_report: bool = True,
):
    """
    生成動画を処理してデータセットを作成
    
    Args:
        input_dir: 生成動画のルートディレクトリ
        output_dir: 出力ディレクトリ
        class_names: クラス名のリスト
        create_report: レポートを生成するかどうか
    """
    print(f"\n{'='*70}")
    print("生成動画処理")
    print(f"{'='*70}")
    print(f"入力: {input_dir}")
    print(f"出力: {output_dir}")
    print(f"クラス: {', '.join(class_names)}")
    print(f"{'='*70}\n")
    
    if not input_dir.exists():
        print(f"エラー: 入力ディレクトリが見つかりません: {input_dir}")
        return
    
    # 出力ディレクトリを作成
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ラベルマッピングを作成
    label2id = {name: i for i, name in enumerate(class_names)}
    
    # データソースを作成
    source = GeneratedVideoSource(input_dir, label2id)
    
    # クリップを取得
    print("生成動画をスキャン中...")
    clips = source.get_clips()
    
    if not clips:
        print("警告: 生成動画が見つかりませんでした")
        return
    
    print(f"見つかった動画: {len(clips)}")
    
    # データセットエントリを作成
    dataset_entries = []
    metadata_list = []
    validation_errors = []
    
    print("\nメタデータを検証中...")
    for clip in tqdm(clips):
        entry = {
            'video_path': str(clip.video_path.relative_to(input_dir.parent)),
            'label': clip.label,
            'label_id': clip.label_id,
            'source_type': 'generated',
            'source_video_id': clip.source_video_id,
        }
        
        # メタデータを追加
        if clip.metadata:
            # メタデータを検証
            is_valid, errors = validate_metadata(clip.metadata)
            
            if not is_valid:
                validation_errors.append({
                    'video': clip.video_path.name,
                    'errors': errors,
                })
            
            # メタデータ情報を追加
            entry['prompt_id'] = clip.metadata.get('prompt_id', '')
            entry['prompt'] = clip.metadata.get('prompt', '')
            entry['original_width'] = clip.metadata.get('original_width', 0)
            entry['original_height'] = clip.metadata.get('original_height', 0)
            entry['timestamp'] = clip.metadata.get('timestamp', '')
            
            metadata_list.append(clip.metadata)
        else:
            entry['prompt_id'] = ''
            entry['prompt'] = ''
            entry['original_width'] = 0
            entry['original_height'] = 0
            entry['timestamp'] = ''
        
        dataset_entries.append(entry)
    
    # DataFrameに変換
    df = pd.DataFrame(dataset_entries)
    
    # CSVとして保存
    csv_path = output_dir / 'generated_videos_dataset.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"\n✅ データセットCSVを保存しました: {csv_path}")
    
    # クラス名リストを保存
    class_names_path = output_dir / 'class_names.txt'
    with open(class_names_path, 'w', encoding='utf-8') as f:
        for class_name in class_names:
            f.write(f"{class_name}\n")
    print(f"✅ クラス名リストを保存しました: {class_names_path}")
    
    # 統計情報を表示
    print(f"\n{'='*70}")
    print("データセット統計")
    print(f"{'='*70}")
    print(f"総サンプル数: {len(df)}")
    print(f"メタデータあり: {df['prompt_id'].notna().sum()}")
    print(f"メタデータなし: {df['prompt_id'].isna().sum()}")
    
    print(f"\nクラス別サンプル数:")
    for class_name in class_names:
        count = len(df[df['label'] == class_name])
        print(f"  {class_name:15s}: {count:4d} サンプル")
    
    if 'prompt_id' in df.columns:
        print(f"\nプロンプトID別サンプル数（上位10）:")
        prompt_counts = df['prompt_id'].value_counts().head(10)
        for prompt_id, count in prompt_counts.items():
            if prompt_id:  # 空文字列を除外
                print(f"  {prompt_id:40s}: {count:4d} サンプル")
    
    print(f"{'='*70}\n")
    
    # 検証エラーを表示
    if validation_errors:
        print(f"\n⚠️  メタデータ検証エラー ({len(validation_errors)}件):")
        for error_info in validation_errors[:10]:  # 最初の10件のみ表示
            print(f"  {error_info['video']}:")
            for error in error_info['errors']:
                print(f"    - {error}")
        
        if len(validation_errors) > 10:
            print(f"  ... 他 {len(validation_errors) - 10} 件")
    
    # レポートを作成
    if create_report and metadata_list:
        report_path = output_dir / 'metadata_report.txt'
        create_metadata_report(metadata_list, report_path)


def main():
    parser = argparse.ArgumentParser(
        description='生成動画を処理してデータセットを作成'
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='生成動画のルートディレクトリ',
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
        help='処理するクラス名（指定しない場合は自動検出）',
    )
    parser.add_argument(
        '--no-report',
        action='store_true',
        help='レポート生成をスキップ',
    )
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    # クラス名を取得
    if args.classes:
        class_names = args.classes
    else:
        # ディレクトリから自動検出
        class_names = []
        for class_dir in input_dir.iterdir():
            if class_dir.is_dir():
                class_names.append(class_dir.name)
        
        class_names.sort()
    
    if not class_names:
        print("エラー: クラスが見つかりません")
        return
    
    # 処理を実行
    process_generated_videos(
        input_dir=input_dir,
        output_dir=output_dir,
        class_names=class_names,
        create_report=not args.no_report,
    )


if __name__ == '__main__':
    main()

