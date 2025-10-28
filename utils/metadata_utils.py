"""
メタデータユーティリティ

生成動画のメタデータを読み込み・検証するための関数群
"""

import json
from pathlib import Path
from typing import Dict, Optional, List
from datetime import datetime


def load_metadata(video_path: Path) -> Optional[Dict]:
    """
    動画に対応するメタデータを読み込み
    
    Args:
        video_path: 動画ファイルのパス
        
    Returns:
        metadata: メタデータの辞書、見つからない場合はNone
    """
    # 命名規則: {base_name}_edited.mp4 → {base_name}_edited_metadata.json
    # または: {base_name}_upscaled.mp4 → {base_name}_upscaled_metadata.json
    
    stem = video_path.stem
    
    # パターン1: {base_name}_edited_metadata.json
    if stem.endswith('_edited'):
        metadata_path = video_path.parent / f"{stem}_metadata.json"
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except json.JSONDecodeError as e:
                print(f"警告: メタデータの解析エラー: {metadata_path}: {e}")
                return None
    
    # パターン2: {base_name}_upscaled_metadata.json
    if stem.endswith('_upscaled'):
        metadata_path = video_path.parent / f"{stem}_metadata.json"
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except json.JSONDecodeError as e:
                print(f"警告: メタデータの解析エラー: {metadata_path}: {e}")
                return None
    
    # パターン3: フォールバック - サフィックスを除去して探す（古い命名規則用）
    for suffix in ['_edited', '_upscaled']:
        if stem.endswith(suffix):
            fallback_stem = stem[:-len(suffix)]
            fallback_metadata_path = video_path.parent / f"{fallback_stem}_metadata.json"
            if fallback_metadata_path.exists():
                try:
                    with open(fallback_metadata_path, 'r', encoding='utf-8') as f:
                        return json.load(f)
                except json.JSONDecodeError as e:
                    print(f"警告: メタデータの解析エラー: {fallback_metadata_path}: {e}")
                    return None
    
    return None


def validate_metadata(metadata: Dict) -> tuple[bool, List[str]]:
    """
    メタデータの妥当性を検証
    
    Args:
        metadata: メタデータの辞書
        
    Returns:
        (is_valid, errors): 妥当性とエラーメッセージのリスト
    """
    required_fields = [
        'source_video',
        'prompt_id',
        'edited_video',
        'class_name',
    ]
    
    errors = []
    
    # 必須フィールドの確認
    for field in required_fields:
        if field not in metadata:
            errors.append(f"必須フィールド '{field}' が見つかりません")
    
    # データ型の確認
    if 'original_width' in metadata and not isinstance(metadata['original_width'], int):
        errors.append("'original_width' は整数である必要があります")
    
    if 'original_height' in metadata and not isinstance(metadata['original_height'], int):
        errors.append("'original_height' は整数である必要があります")
    
    # タイムスタンプの形式確認
    if 'timestamp' in metadata:
        try:
            datetime.fromisoformat(metadata['timestamp'])
        except ValueError:
            errors.append("'timestamp' の形式が不正です（ISO 8601形式が必要）")
    
    is_valid = len(errors) == 0
    return is_valid, errors


def extract_source_video_id(video_path: Path, metadata: Optional[Dict] = None) -> str:
    """
    元動画のIDを抽出
    
    Args:
        video_path: 動画ファイルのパス
        metadata: メタデータ（オプション）
        
    Returns:
        source_id: 元動画のID
    """
    # メタデータから取得を試みる
    if metadata and 'source_video' in metadata:
        source_path = Path(metadata['source_video'])
        return source_path.stem
    
    # ファイル名から推定
    # 例: forward_0038_background_plain_pale_blue_edited.mp4 → forward_0038
    stem = video_path.stem
    
    # ファイル名を分割
    parts = stem.split('_')
    
    # クラス名_番号 の形式を探す（例：forward_0038）
    if len(parts) >= 2:
        # 2番目の要素が数字の場合、最初の2要素を結合
        if parts[1].isdigit():
            return f"{parts[0]}_{parts[1]}"
    
    # それ以外の場合は最初の要素を返す
    return parts[0] if parts else stem


def extract_augmentation_info(metadata: Dict) -> Dict:
    """
    メタデータから拡張情報を抽出
    
    Args:
        metadata: メタデータの辞書
        
    Returns:
        augmentation_info: 拡張情報の辞書
    """
    return {
        'prompt_id': metadata.get('prompt_id', 'unknown'),
        'prompt': metadata.get('prompt', ''),
        'negative_prompt': metadata.get('negative_prompt', ''),
        'source_video': metadata.get('source_video', ''),
        'num_frames': metadata.get('num_frames', 0),
        'timestamp': metadata.get('timestamp', ''),
    }


def get_metadata_summary(metadata_list: List[Dict]) -> Dict:
    """
    メタデータリストの統計情報を取得
    
    Args:
        metadata_list: メタデータのリスト
        
    Returns:
        summary: 統計情報の辞書
    """
    if not metadata_list:
        return {
            'total': 0,
            'by_class': {},
            'by_prompt': {},
        }
    
    summary = {
        'total': len(metadata_list),
        'by_class': {},
        'by_prompt': {},
    }
    
    for metadata in metadata_list:
        # クラス別カウント
        class_name = metadata.get('class_name', 'unknown')
        summary['by_class'][class_name] = summary['by_class'].get(class_name, 0) + 1
        
        # プロンプト別カウント
        prompt_id = metadata.get('prompt_id', 'unknown')
        summary['by_prompt'][prompt_id] = summary['by_prompt'].get(prompt_id, 0) + 1
    
    return summary


def create_metadata_report(metadata_list: List[Dict], output_path: Path):
    """
    メタデータのレポートを生成
    
    Args:
        metadata_list: メタデータのリスト
        output_path: レポートの保存先
    """
    summary = get_metadata_summary(metadata_list)
    
    report_lines = [
        "=" * 70,
        "生成動画メタデータレポート",
        "=" * 70,
        f"\n総サンプル数: {summary['total']}",
        "\nクラス別サンプル数:",
    ]
    
    for class_name, count in sorted(summary['by_class'].items()):
        report_lines.append(f"  {class_name:20s}: {count:4d} サンプル")
    
    report_lines.append("\nプロンプト別サンプル数:")
    for prompt_id, count in sorted(summary['by_prompt'].items(), key=lambda x: x[1], reverse=True):
        report_lines.append(f"  {prompt_id:40s}: {count:4d} サンプル")
    
    report_lines.append("\n" + "=" * 70)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"レポートを保存しました: {output_path}")

