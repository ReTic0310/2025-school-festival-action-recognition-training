"""
Label Studio CSV → 動画クリップ変換スクリプト

Label StudioからエクスポートされたCSVファイルを解析し、
指定された時間範囲で動画をクリップに分割して、
学習用のデータセットを作成します。
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import List, Dict
import pandas as pd
from tqdm import tqdm
import sys

# utilsモジュールをインポート
sys.path.append(str(Path(__file__).parent.parent))
from utils.video_utils import extract_clip, get_video_info
from utils.dataset_utils import save_class_names


def parse_labelstudio_csv(csv_path: Path) -> List[Dict]:
    """
    Label Studio CSVを解析
    
    Args:
        csv_path: CSVファイルのパス
        
    Returns:
        annotations: アノテーションのリスト
    """
    annotations = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        for row_idx, row in enumerate(reader):
            # アノテーション列を探す
            annotation_col = None
            for col in row.keys():
                if 'label' in col.lower() or 'annotation' in col.lower():
                    annotation_col = col
                    break
            
            if not annotation_col:
                print(f"警告: 行 {row_idx} にアノテーション列が見つかりません")
                continue
            
            if not row[annotation_col]:
                continue
            
            try:
                # JSONとしてパース
                data = json.loads(row[annotation_col])
                
                if not isinstance(data, list):
                    data = [data]
                
                for item in data:
                    if 'value' in item:
                        value = item['value']
                        
                        annotation = {
                            'start_time': float(value.get('start', 0)),
                            'end_time': float(value.get('end', 0)),
                            'labels': value.get('labels', []),
                        }
                        
                        if annotation['labels']:
                            annotation['label'] = annotation['labels'][0]
                            annotations.append(annotation)
                
            except json.JSONDecodeError as e:
                print(f"警告: 行 {row_idx} のJSON解析エラー: {e}")
                continue
    
    return annotations


def extract_clips_from_annotations(
    video_path: Path,
    annotations: List[Dict],
    output_dir: Path,
    fps: int = 30,
) -> List[Dict]:
    """
    アノテーションに基づいて動画をクリップに分割
    
    Args:
        video_path: 元動画のパス
        annotations: アノテーションのリスト
        output_dir: 出力ディレクトリ
        fps: 出力フレームレート
        
    Returns:
        clips_data: クリップ情報のリスト
    """
    clips_dir = output_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    
    clips_data = []
    
    print(f"\n動画をクリップに分割中...")
    for idx, ann in enumerate(tqdm(annotations, desc="クリップ抽出")):
        clip_filename = f"clip_{idx:04d}.mp4"
        clip_path = clips_dir / clip_filename
        
        try:
            # クリップを抽出
            extract_clip(
                video_path=video_path,
                output_path=clip_path,
                start_time=ann['start_time'],
                end_time=ann['end_time'],
                fps=fps,
            )
            
            clips_data.append({
                'video_path': f"clips/{clip_filename}",
                'label': ann['label'],
                'start_time': ann['start_time'],
                'end_time': ann['end_time'],
                'duration': ann['end_time'] - ann['start_time'],
            })
            
        except Exception as e:
            print(f"\n警告: クリップ {idx} の抽出に失敗: {e}")
            continue
    
    return clips_data


def create_dataset_csv(
    clips_data: List[Dict],
    output_path: Path,
    label2id: Dict[str, int],
) -> None:
    """
    データセットCSVを作成
    
    Args:
        clips_data: クリップ情報のリスト
        output_path: 出力CSVのパス
        label2id: ラベル名→IDのマッピング
    """
    df = pd.DataFrame(clips_data)
    df['label_id'] = df['label'].map(label2id)
    
    # 必要な列のみ保存
    df[['video_path', 'label', 'label_id']].to_csv(output_path, index=False)
    
    print(f"\nデータセットCSVを保存しました: {output_path}")


def print_statistics(clips_data: List[Dict]) -> None:
    """
    データセット統計を表示
    
    Args:
        clips_data: クリップ情報のリスト
    """
    df = pd.DataFrame(clips_data)
    
    print("\n" + "="*60)
    print("データセット統計")
    print("="*60)
    print(f"総サンプル数: {len(clips_data)}")
    
    label_counts = df['label'].value_counts()
    print(f"\nクラス分布:")
    for label, count in label_counts.items():
        percentage = count / len(clips_data) * 100
        print(f"  {label:20s}: {count:4d} ({percentage:5.1f}%)")
    
    print(f"\n動画時間統計:")
    print(f"  平均: {df['duration'].mean():.2f}秒")
    print(f"  最小: {df['duration'].min():.2f}秒")
    print(f"  最大: {df['duration'].max():.2f}秒")
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Label Studio CSVを動画クリップに変換"
    )
    parser.add_argument(
        '--video',
        type=str,
        required=True,
        help="元動画ファイルのパス",
    )
    parser.add_argument(
        '--csv',
        type=str,
        required=True,
        help="Label Studio CSVファイルのパス",
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help="出力ディレクトリのパス",
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=30,
        help="出力フレームレート（デフォルト: 30）",
    )
    
    args = parser.parse_args()
    
    # パスを変換
    video_path = Path(args.video)
    csv_path = Path(args.csv)
    output_dir = Path(args.output)
    
    # 入力ファイルの確認
    if not video_path.exists():
        print(f"エラー: 動画ファイルが見つかりません: {video_path}")
        return
    
    if not csv_path.exists():
        print(f"エラー: CSVファイルが見つかりません: {csv_path}")
        return
    
    # 出力ディレクトリを作成
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("Label Studio データ変換")
    print(f"{'='*60}")
    print(f"動画: {video_path}")
    print(f"CSV: {csv_path}")
    print(f"出力先: {output_dir}")
    print(f"{'='*60}\n")
    
    # 動画情報を取得
    print("動画情報を取得中...")
    video_info = get_video_info(video_path)
    print(f"動画時間: {video_info['duration']:.2f}秒")
    print(f"フレーム数: {video_info['frame_count']}")
    print(f"FPS: {video_info['fps']:.2f}")
    print(f"解像度: {video_info['width']}x{video_info['height']}")
    
    # Label Studio CSVを解析
    print("\nLabel Studio CSVを解析中...")
    annotations = parse_labelstudio_csv(csv_path)
    print(f"アノテーション数: {len(annotations)}")
    
    if len(annotations) == 0:
        print("エラー: アノテーションが見つかりませんでした")
        return
    
    # クリップを抽出
    clips_data = extract_clips_from_annotations(
        video_path=video_path,
        annotations=annotations,
        output_dir=output_dir,
        fps=args.fps,
    )
    
    if len(clips_data) == 0:
        print("エラー: クリップを抽出できませんでした")
        return
    
    # クラスマッピングを作成
    unique_labels = sorted(set(item['label'] for item in clips_data))
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    
    # class_names.txtを保存
    class_names_path = output_dir / "class_names.txt"
    save_class_names(unique_labels, class_names_path)
    
    # データセットCSVを作成
    csv_output_path = output_dir / "train.csv"
    create_dataset_csv(clips_data, csv_output_path, label2id)
    
    # 統計を表示
    print_statistics(clips_data)
    
    print("✅ 処理が完了しました！")
    print(f"\n次のステップ:")
    print(f"1. データセットを分割:")
    print(f"   uv run python scripts/split_dataset.py \\")
    print(f"     --input {csv_output_path} \\")
    print(f"     --output {output_dir}")
    print(f"\n2. 学習を開始:")
    print(f"   uv run python scripts/train_videomae.py \\")
    print(f"     --config configs/videomae_config.yaml \\")
    print(f"     --output_dir models/videomae_gesture")


if __name__ == "__main__":
    main()

