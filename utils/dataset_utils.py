"""
データセット処理ユーティリティ

このモジュールはCSVの読み込み、Label Studioデータの解析、
データセット統計の計算などの機能を提供します。
"""

import json
import csv
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from collections import Counter
import torch
from torch.utils.data import Dataset
from sklearn.utils.class_weight import compute_class_weight


def load_csv_dataset(
    csv_path: Union[str, Path],
    dataset_root: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """
    CSVファイルからデータセットを読み込む
    
    Args:
        csv_path: CSVファイルのパス
        dataset_root: データセットのルートパス（動画パスの解決用）
        
    Returns:
        df: データフレーム
    """
    csv_path = Path(csv_path)
    
    if not csv_path.exists():
        raise FileNotFoundError(f"CSVファイルが見つかりません: {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    # 必須カラムのチェック
    required_columns = ['video_path', 'label']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"必須カラム '{col}' がCSVに含まれていません")
    
    # 動画パスを絶対パスに変換
    if dataset_root is not None:
        dataset_root = Path(dataset_root)
        df['video_path'] = df['video_path'].apply(
            lambda x: str(dataset_root / x) if not Path(x).is_absolute() else x
        )
    
    return df


def parse_labelstudio_json(json_str: str) -> List[Dict]:
    """
    Label StudioのJSONアノテーションを解析
    
    Args:
        json_str: JSON文字列
        
    Returns:
        annotations: アノテーションのリスト
    """
    try:
        data = json.loads(json_str)
        
        if not isinstance(data, list):
            data = [data]
        
        annotations = []
        for item in data:
            if 'value' in item:
                annotation = {
                    'start': item['value'].get('start', 0),
                    'end': item['value'].get('end', 0),
                    'labels': item['value'].get('labels', []),
                }
                annotations.append(annotation)
        
        return annotations
    
    except json.JSONDecodeError as e:
        print(f"JSON解析エラー: {e}")
        return []


def parse_labelstudio_csv(
    csv_path: Union[str, Path],
) -> List[Dict]:
    """
    Label StudioのCSVエクスポートを解析
    
    Args:
        csv_path: Label Studio CSVファイルのパス
        
    Returns:
        data: 解析されたデータのリスト
    """
    csv_path = Path(csv_path)
    
    if not csv_path.exists():
        raise FileNotFoundError(f"CSVファイルが見つかりません: {csv_path}")
    
    data = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        for row in reader:
            # アノテーションカラムを探す
            annotation_col = None
            for col in row.keys():
                if 'label' in col.lower() or 'annotation' in col.lower():
                    annotation_col = col
                    break
            
            if annotation_col and row[annotation_col]:
                annotations = parse_labelstudio_json(row[annotation_col])
                
                for ann in annotations:
                    data.append({
                        'video': row.get('video', row.get('file', '')),
                        'start_time': ann['start'],
                        'end_time': ann['end'],
                        'label': ann['labels'][0] if ann['labels'] else 'unknown',
                    })
    
    return data


def create_class_mapping(
    labels: List[str],
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    クラスラベルとIDのマッピングを作成
    
    Args:
        labels: クラスラベルのリスト
        
    Returns:
        label2id: ラベル名 -> ID のマッピング
        id2label: ID -> ラベル名 のマッピング
    """
    unique_labels = sorted(set(labels))
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    
    return label2id, id2label


def compute_class_weights(
    labels: List[Union[str, int]],
    method: str = "balanced",
) -> np.ndarray:
    """
    クラスの重みを計算（不均衡データ対策）
    
    Args:
        labels: クラスラベルのリスト
        method: 計算方法（'balanced' or 'sqrt'）
        
    Returns:
        weights: クラスごとの重み
    """
    if method == "balanced":
        # scikit-learnの計算方法
        unique_labels = np.unique(labels)
        weights = compute_class_weight('balanced', classes=unique_labels, y=labels)
    
    elif method == "sqrt":
        # 平方根を使った方法（より緩やか）
        counter = Counter(labels)
        total = sum(counter.values())
        weights = []
        
        for label in sorted(counter.keys()):
            count = counter[label]
            weight = np.sqrt(total / (len(counter) * count))
            weights.append(weight)
        
        weights = np.array(weights)
    
    else:
        raise ValueError(f"不明な方法: {method}")
    
    return weights


def get_dataset_statistics(
    df: pd.DataFrame,
) -> Dict:
    """
    データセットの統計情報を取得
    
    Args:
        df: データフレーム
        
    Returns:
        stats: 統計情報の辞書
    """
    stats = {
        'total_samples': len(df),
        'num_classes': df['label'].nunique(),
        'class_distribution': df['label'].value_counts().to_dict(),
        'class_percentages': (df['label'].value_counts() / len(df) * 100).to_dict(),
    }
    
    # label_idカラムがあれば追加情報を取得
    if 'label_id' in df.columns:
        stats['label_ids'] = df.groupby('label')['label_id'].first().to_dict()
    
    return stats


def print_dataset_statistics(
    stats: Dict,
    title: str = "データセット統計",
) -> None:
    """
    データセット統計を見やすく表示
    
    Args:
        stats: 統計情報の辞書
        title: タイトル
    """
    print(f"\n{'='*50}")
    print(f"{title}")
    print(f"{'='*50}")
    print(f"総サンプル数: {stats['total_samples']}")
    print(f"クラス数: {stats['num_classes']}")
    print(f"\nクラス分布:")
    
    for label, count in sorted(stats['class_distribution'].items()):
        percentage = stats['class_percentages'][label]
        print(f"  {label:20s}: {count:4d} ({percentage:5.1f}%)")
    
    print(f"{'='*50}\n")


def split_dataset_stratified(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    データセットを層化分割（クラスバランスを維持）
    
    Args:
        df: データフレーム
        train_ratio: 学習データの割合
        val_ratio: 検証データの割合
        test_ratio: テストデータの割合
        seed: 乱数シード
        
    Returns:
        train_df: 学習データ
        val_df: 検証データ
        test_df: テストデータ
    """
    from sklearn.model_selection import train_test_split
    
    # 割合の合計が1.0であることを確認
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(f"割合の合計が1.0ではありません: {total}")
    
    # まず学習データとそれ以外に分割
    train_df, temp_df = train_test_split(
        df,
        train_size=train_ratio,
        stratify=df['label'],
        random_state=seed,
    )
    
    # 残りを検証データとテストデータに分割
    val_size = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_size,
        stratify=temp_df['label'],
        random_state=seed,
    )
    
    return train_df, val_df, test_df


def save_class_names(
    labels: List[str],
    output_path: Union[str, Path],
) -> None:
    """
    クラス名をファイルに保存
    
    Args:
        labels: クラスラベルのリスト（順序を保持）
        output_path: 出力先のパス
    """
    output_path = Path(output_path)
    
    # 順序を保ったまま重複を排除
    seen = set()
    unique_labels = []
    for label in labels:
        if label not in seen:
            seen.add(label)
            unique_labels.append(label)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for label in unique_labels:
            f.write(f"{label}\n")
    
    print(f"クラス名を保存しました: {output_path}")


def load_class_names(
    class_names_path: Union[str, Path],
) -> List[str]:
    """
    クラス名をファイルから読み込む
    
    Args:
        class_names_path: クラス名ファイルのパス
        
    Returns:
        class_names: クラス名のリスト
    """
    class_names_path = Path(class_names_path)
    
    if not class_names_path.exists():
        raise FileNotFoundError(f"クラス名ファイルが見つかりません: {class_names_path}")
    
    with open(class_names_path, 'r', encoding='utf-8') as f:
        class_names = [line.strip() for line in f if line.strip()]
    
    return class_names


class VideoDataset(Dataset):
    """
    動画データセット用のカスタムDatasetクラス
    """
    
    def __init__(
        self,
        csv_path: Union[str, Path],
        dataset_root: Optional[Union[str, Path]] = None,
        transform=None,
        num_frames: int = 16,
    ):
        """
        Args:
            csv_path: CSVファイルのパス
            dataset_root: データセットのルートパス
            transform: 変換処理
            num_frames: フレーム数
        """
        self.df = load_csv_dataset(csv_path, dataset_root)
        self.transform = transform
        self.num_frames = num_frames
        
        # クラスマッピングを作成
        self.label2id, self.id2label = create_class_mapping(self.df['label'].tolist())
        
        # label_idカラムを追加（なければ）
        if 'label_id' not in self.df.columns:
            self.df['label_id'] = self.df['label'].map(self.label2id)
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        
        video_path = row['video_path']
        label = row['label']
        label_id = row['label_id']
        
        # 動画を読み込む（video_utils.pyを使用）
        from utils.video_utils import preprocess_video
        
        try:
            frames = preprocess_video(
                video_path,
                num_frames=self.num_frames,
                sampling_method="uniform",
            )
            
            # 変換を適用
            if self.transform:
                frames = self.transform(frames)
            
            return {
                'video': frames,
                'label': label_id,
                'label_name': label,
                'video_path': video_path,
            }
        
        except Exception as e:
            print(f"動画の読み込みに失敗: {video_path}, エラー: {e}")
            # ダミーデータを返す
            return {
                'video': np.zeros((self.num_frames, 224, 224, 3), dtype=np.float32),
                'label': 0,
                'label_name': 'error',
                'video_path': video_path,
            }


if __name__ == "__main__":
    # テスト用コード
    import sys
    
    if len(sys.argv) < 2:
        print("使用方法: python dataset_utils.py <CSVファイル>")
        sys.exit(1)
    
    csv_path = sys.argv[1]
    
    # データセットを読み込む
    df = load_csv_dataset(csv_path)
    print(f"データセットを読み込みました: {len(df)}サンプル")
    
    # 統計情報を表示
    stats = get_dataset_statistics(df)
    print_dataset_statistics(stats)

