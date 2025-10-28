"""
Label Studio CSV → 動画クリップ変換スクリプト（複数動画対応版）

Label StudioからエクスポートされたCSVファイルを解析し、
複数の動画ファイルから指定された時間範囲でクリップを分割して、
学習用のデータセットを作成します。
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import List, Dict
import pandas as pd
from tqdm import tqdm
import sys

# utilsモジュールをインポート
sys.path.append(str(Path(__file__).parent.parent))
from utils.video_utils import extract_clip, get_video_info
from utils.dataset_utils import save_class_names


def find_matching_video(video_filename_from_csv: str, video_dir: Path) -> Path:
    """
    CSVに記載された動画ファイル名から、実際の動画ファイルを探す
    
    Args:
        video_filename_from_csv: CSVに記載されたファイル名
        video_dir: 動画ファイルが格納されているディレクトリ
        
    Returns:
        実際の動画ファイルのパス
    """
    # CSVのファイル名から日時部分を抽出
    # 例: "/data/upload/2/9d1c318b-2025-10-20_15-14-04.mp4" -> "2025-10-20_15-14-04"
    match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', video_filename_from_csv)
    if not match:
        raise ValueError(f"動画ファイル名から日時を抽出できませんでした: {video_filename_from_csv}")
    
    datetime_part = match.group(1)
    # アンダースコアをスペースに変換
    datetime_with_space = datetime_part.replace('_', ' ')
    
    # ディレクトリ内で一致するファイルを探す
    for video_file in video_dir.glob('*.mp4'):
        if datetime_with_space in video_file.name:
            return video_file
    
    raise FileNotFoundError(f"一致する動画ファイルが見つかりませんでした: {datetime_part}")


def parse_labelstudio_csv(csv_path: Path, video_dir: Path) -> Dict[str, List[Dict]]:
    """
    Label Studio CSVを解析して、動画ごとにアノテーションを整理
    
    Args:
        csv_path: CSVファイルのパス
        video_dir: 動画ファイルが格納されているディレクトリ
        
    Returns:
        動画パスをキーとしたアノテーション辞書
    """
    df = pd.read_csv(csv_path)
    
    annotations_by_video = {}
    
    for _, row in df.iterrows():
        video_path_from_csv = row['video']
        gestures_json = row['gestures']
        
        # 実際の動画ファイルを探す
        try:
            actual_video_path = find_matching_video(video_path_from_csv, video_dir)
        except (FileNotFoundError, ValueError) as e:
            print(f"警告: {e}")
            continue
        
        # JSONをパース
        try:
            gestures = json.loads(gestures_json)
        except json.JSONDecodeError as e:
            print(f"警告: JSON解析エラー: {e}")
            continue
        
        # アノテーションを抽出
        if str(actual_video_path) not in annotations_by_video:
            annotations_by_video[str(actual_video_path)] = []
        
        for gesture in gestures:
            if 'ranges' in gesture and 'timelinelabels' in gesture:
                for range_item in gesture['ranges']:
                    annotation = {
                        'start_time': float(range_item['start']),
                        'end_time': float(range_item['end']),
                        'label': gesture['timelinelabels'][0] if gesture['timelinelabels'] else 'unknown',
                    }
                    annotations_by_video[str(actual_video_path)].append(annotation)
    
    return annotations_by_video


def extract_clips_from_annotations(
    video_path: Path,
    annotations: List[Dict],
    output_dir: Path,
    class_counters: Dict[str, int],
    video_fps: float,
    output_fps: int = 30,
) -> List[Dict]:
    """
    アノテーションに基づいて動画をクリップに分割
    
    Args:
        video_path: 元動画のパス
        annotations: アノテーションのリスト
        output_dir: 出力ディレクトリ
        class_counters: クラスごとのカウンター辞書
        video_fps: 元動画のFPS（フレーム番号を秒に変換するため）
        output_fps: 出力フレームレート
        
    Returns:
        clips_data: クリップ情報のリスト
    """
    clips_dir = output_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    
    clips_data = []
    
    for idx, ann in enumerate(tqdm(annotations, desc=f"クリップ抽出: {video_path.name}")):
        # クラス名をキーにしてカウンターを取得
        label = ann['label']
        current_count = class_counters.get(label, 0)
        clip_filename = f"{label}_{current_count:04d}.mp4"
        clip_path = clips_dir / clip_filename
        # カウンターをインクリメント
        class_counters[label] = current_count + 1
        
        try:
            # 時間をフレーム番号から秒に変換（Label Studioはフレーム番号で保存している）
            start_time = ann['start_time'] / video_fps
            end_time = ann['end_time'] / video_fps
            
            # クリップを抽出
            extract_clip(
                video_path=video_path,
                output_path=clip_path,
                start_time=start_time,
                end_time=end_time,
                fps=output_fps,
            )
            
            clips_data.append({
                'video_path': f"clips/{clip_filename}",
                'label': ann['label'],
                'start_time': start_time,
                'end_time': end_time,
                'duration': end_time - start_time,
                'source_video': video_path.name,
            })
            
        except Exception as e:
            print(f"\n警告: クリップ {clip_offset + idx} の抽出に失敗: {e}")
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
    
    print(f"\n元動画別のサンプル数:")
    source_counts = df['source_video'].value_counts()
    for source, count in source_counts.items():
        print(f"  {source}: {count}サンプル")
    
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Label Studio CSV（複数動画）を動画クリップに変換"
    )
    parser.add_argument(
        '--csv',
        type=str,
        required=True,
        help="Label Studio CSVファイルのパス",
    )
    parser.add_argument(
        '--video_dir',
        type=str,
        required=True,
        help="動画ファイルが格納されているディレクトリ",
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
    parser.add_argument(
        '--label-studio-fps',
        type=float,
        default=None,
        help="Label Studioで使用されているFPS（デフォルト: 動画のFPS）",
    )
    
    args = parser.parse_args()
    
    # パスを変換
    csv_path = Path(args.csv)
    video_dir = Path(args.video_dir)
    output_dir = Path(args.output)
    
    # 入力ファイルの確認
    if not csv_path.exists():
        print(f"エラー: CSVファイルが見つかりません: {csv_path}")
        return
    
    if not video_dir.exists():
        print(f"エラー: 動画ディレクトリが見つかりません: {video_dir}")
        return
    
    # 出力ディレクトリを作成
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("Label Studio データ変換（複数動画対応）")
    print(f"{'='*60}")
    print(f"CSV: {csv_path}")
    print(f"動画ディレクトリ: {video_dir}")
    print(f"出力先: {output_dir}")
    print(f"{'='*60}\n")
    
    # Label Studio CSVを解析
    print("Label Studio CSVを解析中...")
    annotations_by_video = parse_labelstudio_csv(csv_path, video_dir)
    
    if len(annotations_by_video) == 0:
        print("エラー: アノテーションが見つかりませんでした")
        return
    
    print(f"動画数: {len(annotations_by_video)}")
    for video_path, annotations in annotations_by_video.items():
        print(f"  {Path(video_path).name}: {len(annotations)}アノテーション")
    
    # 各動画からクリップを抽出
    all_clips_data = []
    # クラスごとのカウンターを初期化
    class_counters = {}
    
    for video_path_str, annotations in annotations_by_video.items():
        video_path = Path(video_path_str)
        
        # 動画情報を取得
        print(f"\n動画情報を取得中: {video_path.name}")
        video_info = get_video_info(video_path)
        print(f"  動画時間: {video_info['duration']:.2f}秒")
        print(f"  FPS: {video_info['fps']:.2f}")
        print(f"  解像度: {video_info['width']}x{video_info['height']}")
        
        # クリップを抽出
        # Label StudioのFPSが指定されていればそれを使用、なければ動画のFPSを使用
        labelstudio_fps = args.label_studio_fps if args.label_studio_fps else video_info['fps']
        clips_data = extract_clips_from_annotations(
            video_path=video_path,
            annotations=annotations,
            output_dir=output_dir,
            class_counters=class_counters,
            video_fps=labelstudio_fps,
            output_fps=args.fps,
        )
        
        all_clips_data.extend(clips_data)
    
    if len(all_clips_data) == 0:
        print("エラー: クリップを抽出できませんでした")
        return
    
    # クラスマッピングを作成
    unique_labels = sorted(set(item['label'] for item in all_clips_data))
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    
    # class_names.txtを保存
    class_names_path = output_dir / "class_names.txt"
    save_class_names(unique_labels, class_names_path)
    
    # データセットCSVを作成
    csv_output_path = output_dir / "train.csv"
    create_dataset_csv(all_clips_data, csv_output_path, label2id)
    
    # 統計を表示
    print_statistics(all_clips_data)
    
    print("✅ 処理が完了しました！")
    print(f"\n次のステップ:")
    print(f"1. データセットを分割:")
    print(f"   source .venv/bin/activate")
    print(f"   uv run python scripts/split_dataset.py \\")
    print(f"     --input {csv_output_path} \\")
    print(f"     --output {output_dir}")
    print(f"\n2. 学習を開始:")
    print(f"   source .venv/bin/activate")
    print(f"   uv run python scripts/train_videomae.py \\")
    print(f"     --config configs/videomae_config.yaml \\")
    print(f"     --output_dir models/videomae_gesture")


if __name__ == "__main__":
    main()

