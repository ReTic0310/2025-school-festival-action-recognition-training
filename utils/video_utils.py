"""
動画処理ユーティリティ

このモジュールは動画の読み込み、前処理、フレームサンプリングなどの
動画処理関連の機能を提供します。
"""

import av
import cv2
import numpy as np
from typing import List, Tuple, Optional, Union
from pathlib import Path


def read_video_av(
    video_path: Union[str, Path],
    start_time: float = 0.0,
    end_time: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """
    PyAVを使用して動画を読み込む
    
    Args:
        video_path: 動画ファイルのパス
        start_time: 開始時刻（秒）
        end_time: 終了時刻（秒）、Noneの場合は動画の最後まで
        
    Returns:
        frames: フレームの配列 (T, H, W, C)
        fps: フレームレート
    """
    video_path = str(video_path)
    frames = []
    
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        
        # 開始位置にシーク
        if start_time > 0:
            start_pts = int(start_time * stream.time_base.denominator / stream.time_base.numerator)
            container.seek(start_pts, stream=stream)
        
        for frame in container.decode(video=0):
            timestamp = float(frame.pts * stream.time_base)
            
            # 開始時刻より前の場合はスキップ
            if timestamp < start_time:
                continue
            
            # 終了時刻を超えたら終了
            if end_time is not None and timestamp > end_time:
                break
            
            # フレームをnumpy配列に変換
            img = frame.to_ndarray(format='rgb24')
            frames.append(img)
    
    if len(frames) == 0:
        raise ValueError(f"動画からフレームを読み込めませんでした: {video_path}")
    
    return np.array(frames), fps


def read_video_opencv(
    video_path: Union[str, Path],
    start_frame: int = 0,
    end_frame: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    """
    OpenCVを使用して動画を読み込む
    
    Args:
        video_path: 動画ファイルのパス
        start_frame: 開始フレーム番号
        end_frame: 終了フレーム番号、Noneの場合は動画の最後まで
        
    Returns:
        frames: フレームの配列 (T, H, W, C)
        fps: フレームレート
    """
    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"動画を開けませんでした: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if end_frame is None:
        end_frame = total_frames
    
    frames = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    for frame_idx in range(start_frame, min(end_frame, total_frames)):
        ret, frame = cap.read()
        if not ret:
            break
        
        # BGRからRGBに変換
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
    
    cap.release()
    
    if len(frames) == 0:
        raise ValueError(f"動画からフレームを読み込めませんでした: {video_path}")
    
    return np.array(frames), fps


def sample_frames_uniform(
    frames: np.ndarray,
    num_frames: int,
) -> np.ndarray:
    """
    フレームを均等にサンプリング
    
    Args:
        frames: フレームの配列 (T, H, W, C)
        num_frames: サンプリングするフレーム数
        
    Returns:
        sampled_frames: サンプリングされたフレーム (num_frames, H, W, C)
    """
    total_frames = len(frames)
    
    if total_frames <= num_frames:
        # フレーム数が足りない場合は最後のフレームを繰り返す
        indices = list(range(total_frames))
        while len(indices) < num_frames:
            indices.append(total_frames - 1)
    else:
        # 均等にサンプリング
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    return frames[indices]


def sample_frames_random(
    frames: np.ndarray,
    num_frames: int,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    フレームをランダムにサンプリング（学習時のデータ拡張用）
    
    Args:
        frames: フレームの配列 (T, H, W, C)
        num_frames: サンプリングするフレーム数
        seed: 乱数シード
        
    Returns:
        sampled_frames: サンプリングされたフレーム (num_frames, H, W, C)
    """
    if seed is not None:
        np.random.seed(seed)
    
    total_frames = len(frames)
    
    if total_frames <= num_frames:
        # フレーム数が足りない場合は繰り返す
        indices = list(range(total_frames))
        while len(indices) < num_frames:
            indices.append(np.random.randint(0, total_frames))
        indices = sorted(indices)
    else:
        # ランダムにサンプリング（ソートして時間順を保持）
        indices = sorted(np.random.choice(total_frames, num_frames, replace=False))
    
    return frames[indices]


def sample_frames_random_window(
    frames: np.ndarray,
    num_frames: int,
    window_shift_ratio: float = 0.3,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    ランダムな開始位置からウィンドウをサンプリング（時間的データ拡張）
    
    同じ動画から異なる時間的パターンを生成することで、
    モデルがフレームの絶対位置ではなく、動きのパターンを学習するようにする。
    
    Args:
        frames: フレームの配列 (T, H, W, C)
        num_frames: サンプリングするフレーム数
        window_shift_ratio: ウィンドウシフトの割合（0.0-1.0）
                           0.3 = 動画の前後30%の範囲でランダムに開始位置を選択
        seed: 乱数シード
        
    Returns:
        sampled_frames: サンプリングされたフレーム (num_frames, H, W, C)
        
    Example:
        動画長: 100フレーム, num_frames: 16, shift_ratio: 0.3
        → 開始位置: 0-30の範囲でランダム
        → ウィンドウ: [start : start+window_size]
        → 均等サンプリング: 16フレーム
    """
    if seed is not None:
        np.random.seed(seed)
    
    total_frames = len(frames)
    
    if total_frames <= num_frames:
        # フレーム数が足りない場合は均等サンプリングにフォールバック
        return sample_frames_uniform(frames, num_frames)
    
    # ウィンドウサイズを計算（少し余裕を持たせる）
    window_size = min(int(num_frames * 1.5), total_frames)
    
    # シフト可能な範囲を計算
    max_shift = int((total_frames - window_size) * window_shift_ratio)
    
    if max_shift > 0:
        # ランダムな開始位置を選択
        start_pos = np.random.randint(0, max_shift + 1)
    else:
        start_pos = 0
    
    end_pos = min(start_pos + window_size, total_frames)
    
    # ウィンドウ内のフレームを取得
    window_frames = frames[start_pos:end_pos]
    
    # ウィンドウ内から均等にサンプリング
    return sample_frames_uniform(window_frames, num_frames)


def resize_frames(
    frames: np.ndarray,
    size: Tuple[int, int],
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """
    フレームをリサイズ
    
    Args:
        frames: フレームの配列 (T, H, W, C)
        size: リサイズ後のサイズ (height, width)
        interpolation: 補間方法
        
    Returns:
        resized_frames: リサイズされたフレーム (T, size[0], size[1], C)
    """
    resized = []
    for frame in frames:
        resized_frame = cv2.resize(frame, (size[1], size[0]), interpolation=interpolation)
        resized.append(resized_frame)
    
    return np.array(resized)


def normalize_frames(
    frames: np.ndarray,
    mean: List[float] = [0.485, 0.456, 0.406],
    std: List[float] = [0.229, 0.224, 0.225],
) -> np.ndarray:
    """
    フレームを正規化（ImageNet統計）
    
    Args:
        frames: フレームの配列 (T, H, W, C)、値の範囲は[0, 255]
        mean: 平均値（RGB）
        std: 標準偏差（RGB）
        
    Returns:
        normalized_frames: 正規化されたフレーム (T, H, W, C)
    """
    # [0, 255] -> [0, 1]
    frames = frames.astype(np.float32) / 255.0
    
    # 正規化
    mean = np.array(mean, dtype=np.float32).reshape(1, 1, 1, 3)
    std = np.array(std, dtype=np.float32).reshape(1, 1, 1, 3)
    
    normalized = (frames - mean) / std
    
    return normalized


def preprocess_video(
    video_path: Union[str, Path],
    num_frames: int = 16,
    image_size: int = 224,
    sampling_method: str = "uniform",
    normalize: bool = True,
    temporal_shift_ratio: float = 0.3,
) -> np.ndarray:
    """
    動画を前処理（読み込み、サンプリング、リサイズ、正規化）
    
    Args:
        video_path: 動画ファイルのパス
        num_frames: サンプリングするフレーム数
        image_size: リサイズ後の画像サイズ
        sampling_method: サンプリング方法（'uniform', 'random', 'random_window'）
        normalize: 正規化するかどうか
        temporal_shift_ratio: random_window使用時のシフト割合
        
    Returns:
        processed_frames: 前処理されたフレーム (num_frames, image_size, image_size, 3)
    """
    # 動画を読み込む
    frames, fps = read_video_av(video_path)
    
    # フレームをサンプリング
    if sampling_method == "uniform":
        frames = sample_frames_uniform(frames, num_frames)
    elif sampling_method == "random":
        frames = sample_frames_random(frames, num_frames)
    elif sampling_method == "random_window":
        frames = sample_frames_random_window(frames, num_frames, temporal_shift_ratio)
    else:
        raise ValueError(f"不明なサンプリング方法: {sampling_method}")
    
    # リサイズ
    frames = resize_frames(frames, (image_size, image_size))
    
    # 正規化
    if normalize:
        frames = normalize_frames(frames)
    
    return frames


def get_video_info(video_path: Union[str, Path]) -> dict:
    """
    動画のメタデータを取得
    
    Args:
        video_path: 動画ファイルのパス
        
    Returns:
        info: メタデータの辞書
    """
    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"動画を開けませんでした: {video_path}")
    
    info = {
        'path': video_path,
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS),
    }
    
    cap.release()
    
    return info


def extract_clip(
    video_path: Union[str, Path],
    output_path: Union[str, Path],
    start_time: float,
    end_time: float,
    fps: Optional[float] = None,
) -> None:
    """
    動画から指定範囲のクリップを抽出
    
    Args:
        video_path: 元動画のパス
        output_path: 出力先のパス
        start_time: 開始時刻（秒）
        end_time: 終了時刻（秒）
        fps: 出力フレームレート（Noneの場合は元動画と同じ）
    """
    video_path = str(video_path)
    output_path = str(output_path)
    
    # 動画を読み込む
    frames, original_fps = read_video_av(video_path, start_time, end_time)
    
    if fps is None:
        fps = original_fps
    
    # 出力動画を作成
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame in frames:
        # RGBからBGRに変換
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
    
    out.release()


def save_frames_as_video(
    frames: np.ndarray,
    output_path: Union[str, Path],
    fps: float = 30.0,
) -> None:
    """
    フレーム配列を動画として保存
    
    Args:
        frames: フレームの配列 (T, H, W, C)、値の範囲は[0, 255]
        output_path: 出力先のパス
        fps: フレームレート
    """
    output_path = str(output_path)
    
    if frames.dtype != np.uint8:
        frames = frames.astype(np.uint8)
    
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame in frames:
        # RGBの場合はBGRに変換
        if frame.shape[2] == 3:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            frame_bgr = frame
        
        out.write(frame_bgr)
    
    out.release()


if __name__ == "__main__":
    # テスト用コード
    import sys
    
    if len(sys.argv) < 2:
        print("使用方法: python video_utils.py <動画ファイル>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    # 動画情報を表示
    info = get_video_info(video_path)
    print("動画情報:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # 動画を前処理
    print("\n動画を前処理中...")
    frames = preprocess_video(video_path, num_frames=16, image_size=224)
    print(f"前処理完了: {frames.shape}")

