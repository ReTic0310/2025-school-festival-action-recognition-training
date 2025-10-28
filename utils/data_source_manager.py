"""
データソース管理クラス

実撮影動画と生成動画を統合管理するためのクラス群
"""

from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
import pandas as pd
from abc import ABC, abstractmethod

from .metadata_utils import load_metadata, extract_source_video_id


@dataclass
class Clip:
    """クリップ情報を保持するデータクラス"""
    video_path: Path
    label: str
    label_id: int
    source_type: str  # 'real' or 'generated'
    source_video_id: str  # 元動画のID
    metadata: Optional[Dict] = None


class VideoSource(ABC):
    """動画ソースの抽象基底クラス"""
    
    @abstractmethod
    def get_clips(self, class_names: Optional[List[str]] = None) -> List[Clip]:
        """クリップのリストを取得"""
        pass
    
    @abstractmethod
    def get_statistics(self) -> Dict:
        """統計情報を取得"""
        pass


class RealVideoSource(VideoSource):
    """実撮影動画ソース"""
    
    def __init__(self, dataset_path: Path, label2id: Dict[str, int]):
        """
        Args:
            dataset_path: データセットのルートパス
            label2id: ラベル名からIDへのマッピング
        """
        self.dataset_path = dataset_path
        self.label2id = label2id
        self.clips_dir = dataset_path / 'clips'
    
    def get_clips(self, class_names: Optional[List[str]] = None) -> List[Clip]:
        """
        実撮影動画のクリップを取得
        
        Args:
            class_names: 取得するクラス名のリスト（Noneの場合は全て）
            
        Returns:
            clips: クリップのリスト
        """
        clips = []
        
        if not self.clips_dir.exists():
            return clips
        
        # クリップディレクトリから動画ファイルを収集
        for video_file in self.clips_dir.glob('*.mp4'):
            # ファイル名からラベルを抽出（例：advance_0000.mp4 → advance）
            label = video_file.stem.split('_')[0]
            
            # クラスフィルタリング
            if class_names and label not in class_names:
                continue
            
            # ラベルIDを取得
            label_id = self.label2id.get(label, -1)
            if label_id == -1:
                print(f"警告: 未知のラベル '{label}' ({video_file})")
                continue
            
            # 元動画IDを抽出
            source_video_id = video_file.stem
            
            clip = Clip(
                video_path=video_file,
                label=label,
                label_id=label_id,
                source_type='real',
                source_video_id=source_video_id,
                metadata=None,
            )
            clips.append(clip)
        
        return clips
    
    def get_statistics(self) -> Dict:
        """統計情報を取得"""
        clips = self.get_clips()
        
        stats = {
            'total': len(clips),
            'by_class': {},
        }
        
        for clip in clips:
            stats['by_class'][clip.label] = stats['by_class'].get(clip.label, 0) + 1
        
        return stats


class GeneratedVideoSource(VideoSource):
    """生成動画ソース"""
    
    def __init__(self, generated_videos_path: Path, label2id: Dict[str, int]):
        """
        Args:
            generated_videos_path: 生成動画のルートパス
            label2id: ラベル名からIDへのマッピング
        """
        self.generated_videos_path = generated_videos_path
        self.label2id = label2id
    
    def get_clips(self, class_names: Optional[List[str]] = None) -> List[Clip]:
        """
        生成動画のクリップを取得
        
        Args:
            class_names: 取得するクラス名のリスト（Noneの場合は全て）
            
        Returns:
            clips: クリップのリスト
        """
        clips = []
        
        if not self.generated_videos_path.exists():
            return clips
        
        # クラス別フォルダをスキャン
        for class_dir in self.generated_videos_path.iterdir():
            if not class_dir.is_dir():
                continue
            
            label = class_dir.name
            
            # クラスフィルタリング
            if class_names and label not in class_names:
                continue
            
            # ラベルIDを取得
            label_id = self.label2id.get(label, -1)
            if label_id == -1:
                print(f"警告: 未知のラベル '{label}' ({class_dir})")
                continue
            
            # _edited.mp4 または _upscaled.mp4 を探す
            for pattern in ['*_edited.mp4', '*_upscaled.mp4']:
                for video_file in class_dir.glob(pattern):
                    # メタデータを読み込み
                    metadata = load_metadata(video_file)
                    
                    # 元動画IDを抽出
                    source_video_id = extract_source_video_id(video_file, metadata)
                    
                    clip = Clip(
                        video_path=video_file,
                        label=label,
                        label_id=label_id,
                        source_type='generated',
                        source_video_id=source_video_id,
                        metadata=metadata,
                    )
                    clips.append(clip)
        
        return clips
    
    def get_statistics(self) -> Dict:
        """統計情報を取得"""
        clips = self.get_clips()
        
        stats = {
            'total': len(clips),
            'by_class': {},
            'by_prompt': {},
            'with_metadata': 0,
            'without_metadata': 0,
        }
        
        for clip in clips:
            stats['by_class'][clip.label] = stats['by_class'].get(clip.label, 0) + 1
            
            if clip.metadata:
                stats['with_metadata'] += 1
                prompt_id = clip.metadata.get('prompt_id', 'unknown')
                stats['by_prompt'][prompt_id] = stats['by_prompt'].get(prompt_id, 0) + 1
            else:
                stats['without_metadata'] += 1
        
        return stats


class DataSourceManager:
    """データソースを統合管理するクラス"""
    
    def __init__(self, 
                 dataset_path: Optional[Path] = None,
                 generated_videos_path: Optional[Path] = None,
                 class_names: Optional[List[str]] = None):
        """
        Args:
            dataset_path: 実撮影データセットのパス
            generated_videos_path: 生成動画のパス
            class_names: クラス名のリスト
        """
        # クラス名からラベルIDへのマッピング
        if class_names:
            self.label2id = {name: i for i, name in enumerate(class_names)}
            self.id2label = {i: name for i, name in enumerate(class_names)}
        else:
            self.label2id = {}
            self.id2label = {}
        
        # データソースの登録
        self.sources: Dict[str, VideoSource] = {}
        
        if dataset_path:
            self.sources['real'] = RealVideoSource(dataset_path, self.label2id)
        
        if generated_videos_path:
            self.sources['generated'] = GeneratedVideoSource(generated_videos_path, self.label2id)
    
    def get_clips(self, 
                   source_names: List[str], 
                   class_names: Optional[List[str]] = None) -> List[Clip]:
        """
        指定されたソースからクリップを取得
        
        Args:
            source_names: ソース名のリスト（'real', 'generated'）
            class_names: 取得するクラス名のリスト（Noneの場合は全て）
            
        Returns:
            clips: クリップのリスト
        """
        all_clips = []
        
        for source_name in source_names:
            if source_name not in self.sources:
                print(f"警告: 未知のソース '{source_name}'")
                continue
            
            source = self.sources[source_name]
            clips = source.get_clips(class_names)
            all_clips.extend(clips)
        
        return all_clips
    
    def get_statistics(self, source_names: Optional[List[str]] = None) -> Dict:
        """
        データソース別の統計情報を取得
        
        Args:
            source_names: 統計を取得するソース名のリスト（Noneの場合は全て）
            
        Returns:
            statistics: 統計情報の辞書
        """
        if source_names is None:
            source_names = list(self.sources.keys())
        
        statistics = {
            'total': 0,
            'by_source': {},
            'by_class': {},
        }
        
        for source_name in source_names:
            if source_name not in self.sources:
                continue
            
            source = self.sources[source_name]
            stats = source.get_statistics()
            
            statistics['by_source'][source_name] = stats
            statistics['total'] += stats['total']
            
            # クラス別の統計を集計
            for class_name, count in stats.get('by_class', {}).items():
                if class_name not in statistics['by_class']:
                    statistics['by_class'][class_name] = {}
                statistics['by_class'][class_name][source_name] = count
        
        return statistics
    
    def print_statistics(self, source_names: Optional[List[str]] = None):
        """統計情報を表示"""
        stats = self.get_statistics(source_names)
        
        print(f"\n{'='*70}")
        print("データソース統計")
        print(f"{'='*70}")
        print(f"\n総サンプル数: {stats['total']}")
        
        print(f"\nソース別サンプル数:")
        for source_name, source_stats in stats['by_source'].items():
            print(f"  {source_name:15s}: {source_stats['total']:4d} サンプル")
            
            # 生成動画の場合は追加情報を表示
            if 'with_metadata' in source_stats:
                print(f"    - メタデータあり: {source_stats['with_metadata']}")
                print(f"    - メタデータなし: {source_stats['without_metadata']}")
        
        print(f"\nクラス別サンプル数:")
        for class_name, class_stats in sorted(stats['by_class'].items()):
            total = sum(class_stats.values())
            print(f"  {class_name:15s}: {total:4d} サンプル", end='')
            
            # ソース別の内訳を表示
            breakdown = []
            for source_name in sorted(class_stats.keys()):
                count = class_stats[source_name]
                breakdown.append(f"{source_name}:{count}")
            
            if breakdown:
                print(f" ({', '.join(breakdown)})")
            else:
                print()
        
        print(f"{'='*70}\n")

