#!/usr/bin/env python3
"""
生成動画セットアップ検証スクリプト

ディレクトリ構造、メタデータの整合性、命名規則などを検証します。
"""

import argparse
import sys
from pathlib import Path
from typing import List, Dict, Tuple
import json

# utilsモジュールをインポート
sys.path.append(str(Path(__file__).parent.parent))
from utils.metadata_utils import load_metadata, validate_metadata


def validate_directory_structure(generated_videos_path: Path) -> Tuple[bool, List[str]]:
    """
    ディレクトリ構造を検証
    
    Returns:
        (is_valid, issues): 妥当性と問題のリスト
    """
    issues = []
    
    if not generated_videos_path.exists():
        issues.append(f"生成動画ディレクトリが存在しません: {generated_videos_path}")
        return False, issues
    
    # クラス別フォルダの確認
    class_dirs = [d for d in generated_videos_path.iterdir() if d.is_dir()]
    
    if not class_dirs:
        issues.append("クラス別フォルダが見つかりません")
        return False, issues
    
    print(f"✅ クラス別フォルダが見つかりました: {len(class_dirs)}個")
    for class_dir in class_dirs:
        print(f"   - {class_dir.name}")
    
    return True, issues


def validate_video_files(generated_videos_path: Path) -> Tuple[bool, Dict]:
    """
    動画ファイルを検証
    
    Returns:
        (is_valid, stats): 妥当性と統計情報
    """
    stats = {
        'total_videos': 0,
        'videos_with_metadata': 0,
        'videos_without_metadata': 0,
        'by_class': {},
        'by_suffix': {},
        'issues': [],
    }
    
    for class_dir in generated_videos_path.iterdir():
        if not class_dir.is_dir():
            continue
        
        class_name = class_dir.name
        stats['by_class'][class_name] = {
            'total': 0,
            'with_metadata': 0,
            'without_metadata': 0,
        }
        
        # 動画ファイルを探す
        video_files = list(class_dir.glob('*.mp4'))
        
        for video_file in video_files:
            stats['total_videos'] += 1
            stats['by_class'][class_name]['total'] += 1
            
            # サフィックスを記録
            if '_edited.mp4' in video_file.name:
                suffix = 'edited'
            elif '_upscaled.mp4' in video_file.name:
                suffix = 'upscaled'
            else:
                suffix = 'other'
            
            stats['by_suffix'][suffix] = stats['by_suffix'].get(suffix, 0) + 1
            
            # メタデータの確認
            metadata = load_metadata(video_file)
            
            if metadata:
                stats['videos_with_metadata'] += 1
                stats['by_class'][class_name]['with_metadata'] += 1
                
                # メタデータを検証
                is_valid, errors = validate_metadata(metadata)
                if not is_valid:
                    stats['issues'].append({
                        'video': str(video_file.relative_to(generated_videos_path)),
                        'errors': errors,
                    })
            else:
                stats['videos_without_metadata'] += 1
                stats['by_class'][class_name]['without_metadata'] += 1
                stats['issues'].append({
                    'video': str(video_file.relative_to(generated_videos_path)),
                    'errors': ['メタデータファイルが見つかりません'],
                })
    
    return stats['total_videos'] > 0, stats


def validate_naming_convention(generated_videos_path: Path) -> Tuple[bool, List[str]]:
    """
    命名規則を検証
    
    Returns:
        (is_valid, issues): 妥当性と問題のリスト
    """
    issues = []
    
    # 期待される命名規則: {class}_{number}_{prompt_id}_{stage}.mp4
    # 例: advance_0000_background_office_edited.mp4
    
    for class_dir in generated_videos_path.iterdir():
        if not class_dir.is_dir():
            continue
        
        for video_file in class_dir.glob('*.mp4'):
            parts = video_file.stem.split('_')
            
            # 最低でも4つのパートが必要（class, number, prompt_id, stage）
            if len(parts) < 4:
                issues.append(
                    f"命名規則違反: {video_file.name} "
                    f"(期待: {{class}}_{{number}}_{{prompt_id}}_{{stage}}.mp4)"
                )
                continue
            
            # クラス名の確認
            if parts[0] != class_dir.name:
                issues.append(
                    f"クラス名不一致: {video_file.name} "
                    f"(フォルダ: {class_dir.name}, ファイル: {parts[0]})"
                )
            
            # 番号の確認
            if not parts[1].isdigit():
                issues.append(
                    f"番号形式エラー: {video_file.name} "
                    f"(2番目の要素は数字である必要があります: {parts[1]})"
                )
            
            # ステージの確認（最後の要素）
            valid_stages = ['edited', 'upscaled']
            if parts[-1] not in valid_stages:
                issues.append(
                    f"ステージ名エラー: {video_file.name} "
                    f"(最後の要素は {valid_stages} のいずれかである必要があります: {parts[-1]})"
                )
    
    return len(issues) == 0, issues


def print_validation_report(
    dir_valid: bool,
    dir_issues: List[str],
    file_valid: bool,
    file_stats: Dict,
    naming_valid: bool,
    naming_issues: List[str],
):
    """検証レポートを表示"""
    print(f"\n{'='*70}")
    print("生成動画セットアップ検証レポート")
    print(f"{'='*70}\n")
    
    # ディレクトリ構造
    print("📁 ディレクトリ構造:")
    if dir_valid:
        print("  ✅ 正常")
    else:
        print("  ❌ エラーあり")
        for issue in dir_issues:
            print(f"    - {issue}")
    
    # 動画ファイル
    print(f"\n🎬 動画ファイル:")
    if file_valid:
        print(f"  総動画数: {file_stats['total_videos']}")
        print(f"  メタデータあり: {file_stats['videos_with_metadata']} "
              f"({file_stats['videos_with_metadata']/file_stats['total_videos']*100:.1f}%)")
        print(f"  メタデータなし: {file_stats['videos_without_metadata']}")
        
        print(f"\n  クラス別:")
        for class_name, class_stats in sorted(file_stats['by_class'].items()):
            print(f"    {class_name:15s}: {class_stats['total']:4d} 動画 "
                  f"(メタデータあり: {class_stats['with_metadata']}, "
                  f"なし: {class_stats['without_metadata']})")
        
        print(f"\n  ファイルタイプ別:")
        for suffix, count in sorted(file_stats['by_suffix'].items()):
            print(f"    {suffix:15s}: {count:4d} 動画")
        
        if file_stats['issues']:
            print(f"\n  ⚠️  検証エラー ({len(file_stats['issues'])}件):")
            for issue in file_stats['issues'][:5]:  # 最初の5件のみ表示
                print(f"    {issue['video']}:")
                for error in issue['errors']:
                    print(f"      - {error}")
            if len(file_stats['issues']) > 5:
                print(f"    ... 他 {len(file_stats['issues']) - 5} 件")
    else:
        print("  ❌ 動画ファイルが見つかりません")
    
    # 命名規則
    print(f"\n📝 命名規則:")
    if naming_valid:
        print("  ✅ 正常")
    else:
        print(f"  ⚠️  警告あり ({len(naming_issues)}件)")
        for issue in naming_issues[:5]:  # 最初の5件のみ表示
            print(f"    - {issue}")
        if len(naming_issues) > 5:
            print(f"    ... 他 {len(naming_issues) - 5} 件")
    
    # 総合判定
    print(f"\n{'='*70}")
    all_valid = dir_valid and file_valid and naming_valid
    
    if all_valid and not file_stats.get('issues'):
        print("🎉 検証成功！セットアップは正常です。")
        print("\n次のステップ:")
        print("  uv run python scripts/create_unified_dataset.py \\")
        print("    --sources generated \\")
        print("    --output_dir data/training_dataset_generated")
    elif all_valid:
        print("⚠️  検証完了（一部警告あり）")
        print("メタデータの問題がありますが、データセット作成は可能です。")
    else:
        print("❌ 検証失敗")
        print("上記の問題を修正してください。")
    
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description='生成動画のセットアップを検証'
    )
    parser.add_argument(
        '--generated_videos_path',
        type=str,
        default='data/generated_videos',
        help='生成動画のパス（デフォルト: data/generated_videos）',
    )
    
    args = parser.parse_args()
    
    generated_videos_path = Path(args.generated_videos_path)
    
    print(f"検証対象: {generated_videos_path}\n")
    
    # 検証を実行
    dir_valid, dir_issues = validate_directory_structure(generated_videos_path)
    
    if not dir_valid:
        print_validation_report(dir_valid, dir_issues, False, {}, False, [])
        sys.exit(1)
    
    file_valid, file_stats = validate_video_files(generated_videos_path)
    naming_valid, naming_issues = validate_naming_convention(generated_videos_path)
    
    # レポートを表示
    print_validation_report(
        dir_valid,
        dir_issues,
        file_valid,
        file_stats,
        naming_valid,
        naming_issues,
    )
    
    # 終了コード
    if dir_valid and file_valid and naming_valid and not file_stats.get('issues'):
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == '__main__':
    main()

